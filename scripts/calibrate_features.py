#!/usr/bin/env python3
"""N3 Stage A width calibration and review map (Phase 3, V5 + V6), on stitched windows.

Plan reference: ``docs/phase3_feature_extraction_plan.md`` §5 (F2), §8 (V5,
V6) and §11 step 3.

Stage A runs on **windows**, not single tiles: a native tile is ~15 m of
ground, too small to hold a wide road or an intersection whole, while the
camera sees ~200 m. A window is a held-out spatial block plus a ring of
``causal_model.calibration.window_margin_cells`` canonical cells (about
150 m with the default split), stitched from the tiles that cover it, with
no trained-on pixel in it (`csnav.segmentation.windows`). Per window:

1. **GT pass**: the window's label is re-rasterized from the vintage's CSJ
   street file with the ``ground_truth`` settings (one instance per road
   across the window) and Stage A runs on it. Its measured width should
   match the width it was rasterized from; a bias here is an extractor
   problem.
2. **Prediction pass** (when ``--checkpoint`` is given): Mask2Former runs
   per tile, as it was trained, and the tile outputs are stitched onto the
   window with instances split by a seam joined, or on overlapping crops of
   that size put to a vote (``causal_model.calibration.tile_overlap``). Stage A
   runs on the result, each predicted road matched to its GT instance (IoU >=
   ``segmentation.eval.iou_thresh``), or marked as a piece of the road it lies
   on (``piece_min_inside``).

Writes under ``--out-dir``:

* ``width_records.csv`` - one row per measured road (written as it goes);
* ``width_summary.json`` - relative-error bias/RMSE per (source, vintage,
  GSD band, statistic), plus the recommended width statistic for Stage B and
  window counts;
* ``road_errors.csv``, ``intersection_errors.csv`` - every road and whole
  intersection of both passes against the reference (the CSJ geometry):
  centerline offset, heading, coverage, width, position, legs. Summarised per
  source and vintage under ``features`` in ``width_summary.json``, next to
  ``tile_seams``: how often a road breaks at a tile seam vs. inside a tile;
* ``width_calibration.html`` - V6;
* ``feature_map.html`` - V5, a folium review map like the Phase 2
  ground-truth map: each reviewed window's imagery, the true features from
  the CSJ geometry (`csnav.segmentation.reference`), label and predicted
  masks, and Stage A's centerlines (coloured by width error, grey with the
  reason when not compared), width ticks and intersection legs, with tooltips.

Memory: windows are selected in two streaming passes over the manifest and
processed one at a time (one window's tiles resident); the summary is
fixed-size and the map is capped at ``map_windows_per_vintage``.

Example::

    uv run python scripts/calibrate_features.py --params params.yaml \\
        --manifest data/segmentation/splits.jsonl \\
        --checkpoint models/mask2former/best.pt --out-dir out/phase3/features
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.data.ground_truth.labels import PanopticClass  # noqa: E402
from csnav.data.ground_truth.rasterize import GroundTruthBuilder  # noqa: E402
from csnav.data.street_topology import StreetRules  # noqa: E402
from csnav.segmentation.config import load_params  # noqa: E402
from csnav.segmentation.feature_calibration import (  # noqa: E402
    CalibrationConfig,
    TileMeta,
    WidthRecordWriter,
    drop_cut_intersections,
    label_width_records,
    prediction_width_records,
)
from csnav.segmentation.feature_errors import (  # noqa: E402
    ErrorWriter,
    FeatureErrorSummary,
    IntersectionError,
    RoadError,
    compare_to_reference,
)
from csnav.segmentation.features import (  # noqa: E402
    FeatureConfig,
    containing_instances,
    match_instances,
)
from csnav.segmentation.windows import (  # noqa: E402
    OverlapPrediction,
    StitchedPrediction,
    WindowGroundTruth,
    blank_uncovered,
    count_seam_breaks,
    crop_origins,
    fill_seam_gaps,
    iter_window_tiles,
    paste_nearest,
    select_windows,
    window_grid,
)
from csnav.viz.feature_map import (  # noqa: E402
    FeatureMapBuilder,
    PredictionInput,
    save_feature_map,
)
from csnav.viz.feature_view import write_calibration_report  # noqa: E402

logger = logging.getLogger("calibrate_features")


def _ground_truth(raw: dict, seg, params_path: Path) -> WindowGroundTruth:
    """Window label source from ``params.yaml``'s ``ground_truth`` section (same settings as the per-tile labels)."""
    builder_kwargs = StreetRules.from_params(raw["ground_truth"]).builder_kwargs()
    root = params_path.resolve().parent
    streets = {}
    for key, spec in seg.vintages.items():
        path = Path(spec.streets_source)
        streets[key] = path if path.is_absolute() else root / path
    return WindowGroundTruth(streets, GroundTruthBuilder(**builder_kwargs))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--manifest", required=True, help="split manifest (JSONL) from make_splits")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint", default=None, help="Mask2Former checkpoint; omit for the GT pass only")
    parser.add_argument(
        "--max-windows", type=int, default=None, help="override causal_model.calibration.max_windows_per_vintage"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    params_path = Path(args.params)
    raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    seg = load_params(args.params)
    cm = raw.get("causal_model", {}) or {}
    feat_cfg = FeatureConfig.from_dict(cm.get("features"))
    cal_cfg = CalibrationConfig.from_dict(cm.get("calibration"))
    per_vintage = args.max_windows if args.max_windows is not None else cal_cfg.max_windows_per_vintage
    level = seg.split.canonical_level

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = cal_cfg.summary()
    feature_map = FeatureMapBuilder(
        max_windows=max(cal_cfg.map_windows_per_vintage, 1),
        iou_thresh=seg.eval.iou_thresh,
        imagery_px=cal_cfg.map_imagery_px,
        min_width_samples=cal_cfg.min_width_samples,
    )
    ground_truth = _ground_truth(raw, seg, params_path)

    model = None
    if args.checkpoint:
        from csnav.segmentation.model import (
            Mask2FormerModel,  # torch: imported only when predicting
        )

        model, _ = Mask2FormerModel.load(args.checkpoint)

    windows = select_windows(
        args.manifest, seg.split, cal_cfg.roles, per_vintage, cal_cfg.window_margin_cells, cal_cfg.seed
    )
    logger.info("%d calibration windows selected over %d vintages", len(windows), len({w.vintage for w in windows}))
    counts: Counter = Counter()
    errors = FeatureErrorSummary()
    with (
        (out_dir / "width_records.csv").open("w", encoding="utf-8", newline="") as fh,
        (out_dir / "road_errors.csv").open("w", encoding="utf-8", newline="") as road_fh,
        (out_dir / "intersection_errors.csv").open("w", encoding="utf-8", newline="") as junction_fh,
    ):
        writer = WidthRecordWriter(fh, summary)
        road_writer, junction_writer = ErrorWriter(road_fh, RoadError), ErrorWriter(junction_fh, IntersectionError)
        for window in windows:
            if window.has_training_tiles():
                counts["skipped_training_tiles"] += 1
                logger.warning("skipping %s: it holds a training tile", window.key)
                continue
            result = _process_window(window, seg, level, model, ground_truth, feat_cfg, cal_cfg)
            if result is None:
                counts["skipped_incomplete"] += 1
                continue
            meta, label, image, gt_frame, gt_records, prediction, reference, n_cut, scored, seams = result
            counts.update(seams)
            for road_errors, junction_errors in scored:
                road_writer.write(road_errors)
                junction_writer.write(junction_errors)
                errors.add(road_errors + junction_errors)
            counts["cut_intersections"] += n_cut
            counts["whole_intersections"] += len(gt_frame.intersections)
            counts["windows"] += 1
            counts[f"windows:{window.vintage}"] += 1
            counts["tiles"] += len(window.tiles)
            writer.write(gt_records)
            if prediction is not None:
                writer.write(prediction.records)
            if cal_cfg.map_windows_per_vintage and not feature_map.full(window.vintage):
                feature_map.add_window(meta, label, gt_frame, gt_records, image, prediction, reference,
                                       [e for pair in scored for errs in pair for e in errs])  # fmt: skip
            logger.info("%s: %d tiles, %d GT roads, %d records so far",
                        window.key, len(window.tiles), len(gt_frame.roads), writer.rows)  # fmt: skip

    info = summary.to_dict()
    info["windows"] = counts["windows"]
    info["windows_per_vintage"] = {k.split(":", 1)[1]: v for k, v in sorted(counts.items()) if k.startswith("windows:")}
    info["windows_skipped"] = {k: counts[k] for k in ("skipped_incomplete", "skipped_training_tiles") if counts[k]}
    info["tiles"] = counts["tiles"]
    info["gt_intersections"] = {"whole": counts["whole_intersections"], "cut_by_window_edge": counts["cut_intersections"]}
    info["features"] = errors.to_dict()
    info["window_margin_cells"] = cal_cfg.window_margin_cells
    info["predictions"] = model is not None
    if model is not None:
        info["tile_seams"] = {
            "tile_overlap": cal_cfg.tile_overlap,
            **{f"{kind}_break_rate": counts[f"{kind}_breaks"] / max(counts[f"{kind}_crossings"], 1)
               for kind in ("seam", "inside")},
            **{key: counts[key] for key in ("seam_crossings", "inside_crossings")},
        }  # fmt: skip
    info["map_windows"] = feature_map.windows
    (out_dir / "width_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    write_calibration_report(summary, out_dir / "width_calibration.html")
    if not counts["windows"]:
        raise SystemExit(
            "no usable calibration window: check that the manifest has spatial-test blocks with imagery for "
            f"roles {list(cal_cfg.roles)} (skipped: {info['windows_skipped'] or 'none'})"
        )
    if feature_map.windows:
        save_feature_map(feature_map.build(), out_dir / "feature_map.html")
    else:  # map_windows_per_vintage: 0 - keep the declared output present
        (out_dir / "feature_map.html").write_text("<p>V5 map disabled (map_windows_per_vintage: 0)</p>\n")
    logger.info(
        "done: %d windows (%d tiles), %d records, recommended width statistic: %s",
        counts["windows"], counts["tiles"], writer.rows, info["recommended_statistic"],
    )  # fmt: skip
    return 0


def _process_window(window, seg, level, model, ground_truth, feat_cfg, cal_cfg):
    """Stitch one window, run Stage A on its GT (and prediction); ``None`` when its imagery is incomplete."""
    spec = seg.vintages[window.vintage]
    tiles = list(iter_window_tiles(window, spec.imagery_dir))  # this window's tiles only (~100 at 6 cm/px)
    if not tiles:
        return None
    grid = window_grid(window.bounds, [(t.a, t.e) for _, _, t in tiles])
    image = np.zeros((grid.height, grid.width, 3), dtype=np.uint8)
    covered = np.zeros(grid.shape, dtype=bool)
    for _, rgb, transform in tiles:
        written = paste_nearest(image, grid.transform, rgb, transform)
        if written is not None:
            covered[written] = True
    covered = fill_seam_gaps(covered, image)  # 1 px rounding gaps between tiles; missing tiles stay uncovered
    coverage = float(covered.mean())
    if coverage < cal_cfg.min_window_coverage:
        logger.warning("skipping %s: imagery covers %.1f%% < min_window_coverage %.1f%%",
                       window.key, 100 * coverage, 100 * cal_cfg.min_window_coverage)  # fmt: skip
        return None

    label = blank_uncovered(ground_truth.label(window, grid, level), covered)
    reference = ground_truth.reference(window)
    meta = TileMeta(key=window.key, vintage=window.vintage, role=window.role, spatial="test")
    gt_frame, gt_records = label_width_records(meta, label, feat_cfg)
    gt_frame, n_cut = drop_cut_intersections(gt_frame, label.transform, reference)

    scored = [compare_to_reference(meta.key, meta.vintage, "gt", gt_frame, reference, label.transform)]

    prediction, seams = None, {}
    if model is not None:
        _, rgb, transform = tiles[0]  # a native tile's size on the window grid: what the model was trained on
        tile_shape = (round(rgb.shape[0] * transform.e / grid.transform.e),
                      round(rgb.shape[1] * transform.a / grid.transform.a))  # fmt: skip
        if cal_cfg.tile_overlap > 0:
            stitched = OverlapPrediction(grid.shape, cal_cfg.min_vote)
            rows, cols = (crop_origins(n, size, cal_cfg.tile_overlap) for n, size in zip(grid.shape, tile_shape))
            crops = [((r, c), image[r : r + tile_shape[0], c : c + tile_shape[1]]) for r in rows for c in cols]
        else:
            stitched = StitchedPrediction(grid)
            crops = [((transform,), rgb) for _, rgb, transform in tiles]
        batch = max(1, seg.eval.batch_size)
        for i in range(0, len(crops), batch):
            chunk = crops[i : i + batch]
            preds = model.infer([rgb for _, rgb in chunk], seg.eval.score_thresh, seg.eval.mask_thresh,
                                seg.eval.overlap_thresh)  # fmt: skip
            for (where, _), pred in zip(chunk, preds):
                stitched.add(*where, pred.semantic, pred.instance, dict(pred.scores or {}))
        semantic, instance, scores = stitched.finish()
        semantic = np.where(covered, semantic, 0).astype(semantic.dtype)
        instance = np.where(covered, instance, 0).astype(instance.dtype)
        pred_frame, pred_records = prediction_width_records(
            meta, label, semantic, instance, scores, feat_cfg, seg.eval.iou_thresh
        )
        pred_frame, _ = drop_cut_intersections(pred_frame, label.transform, reference)
        matches = {pid: gid for pid, (gid, _) in match_instances(label.instance, instance, seg.eval.iou_thresh).items()}
        pieces = {}
        if cal_cfg.piece_min_inside is not None:
            roads = {r.instance_id for r in reference.roads}
            inside = containing_instances(label.instance, instance, cal_cfg.piece_min_inside)
            pieces = {r.instance_id: inside[r.instance_id][0] for r in pred_frame.roads
                      if r.instance_id not in matches and inside.get(r.instance_id, (0,))[0] in roads}  # fmt: skip
        scored.append(compare_to_reference(meta.key, meta.vintage, "pred", pred_frame, reference, label.transform, matches,
                                           pieces))  # fmt: skip
        prediction = PredictionInput(semantic, instance, pred_frame, pred_records, scores, pieces)
        road = int(PanopticClass.ROAD)
        spacing = tuple(n / max(round(n / size), 1) for n, size in zip(grid.shape, tile_shape))  # exact, not whole pixels
        seams = count_seam_breaks(label.semantic == road, semantic == road, spacing)
    return meta, label, image, gt_frame, gt_records, prediction, reference, n_cut, scored, seams


if __name__ == "__main__":
    raise SystemExit(main())
