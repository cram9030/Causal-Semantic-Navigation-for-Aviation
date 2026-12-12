#!/usr/bin/env python3
"""N3 Stage A width calibration and QA gallery (Phase 3, V5 + V6), streaming.

Plan reference: ``docs/phase3_feature_extraction_plan.md`` §5 (F2), §8 (V5,
V6) and §11 step 3. Reads the split manifest's evaluation tiles
(``causal_model.calibration.roles``, never ``train``), one tile at a time:

1. **GT pass**: Stage A on each tile's ground-truth label. Its measured width
   should match the width the label was rasterized from (near-exact); a bias
   here is an extractor problem.
2. **Prediction pass** (when ``--checkpoint`` is given): Stage A on the
   Mask2Former prediction for the same tiles, each predicted road matched to
   its GT instance (IoU >= ``segmentation.eval.iou_thresh``).

Writes under ``--out-dir``:

* ``width_records.csv`` - one row per measured road (written as it goes);
* ``width_summary.json`` - relative-error bias/RMSE per (source, vintage,
  GSD band, statistic), plus the recommended width statistic for Stage B;
* ``width_calibration.html`` - V6;
* ``gallery/index.html`` + PNGs - V5, at most
  ``causal_model.calibration.gallery_tiles`` tiles picked by a stable hash.

Memory: tiles stream through (batches of ``segmentation.eval.batch_size``
for inference); the summary is fixed-size and the gallery is capped.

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
from collections.abc import Iterator
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.data.ground_truth.labels import PanopticLabel  # noqa: E402
from csnav.segmentation.config import load_params  # noqa: E402
from csnav.segmentation.feature_calibration import (  # noqa: E402
    CalibrationConfig,
    TileMeta,
    WidthRecordWriter,
    label_width_records,
    prediction_width_records,
)
from csnav.segmentation.features import FeatureConfig  # noqa: E402
from csnav.segmentation.splits import TileRecord, read_split_manifest, stable_fraction  # noqa: E402
from csnav.viz.feature_view import (  # noqa: E402
    record_captions,
    render_comparison_panels,
    render_feature_panel,
    save_panel,
    write_calibration_report,
    write_feature_gallery,
)
from csnav.viz.ground_truth_gallery import read_imagery_rgb  # noqa: E402
from csnav.viz.segmentation_view import GalleryEntry  # noqa: E402

logger = logging.getLogger("calibrate_features")


def _bounded(records: Iterator[TileRecord], limit: int | None) -> Iterator[TileRecord]:
    for i, rec in enumerate(records):
        if limit is not None and i >= limit:
            return
        yield rec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--manifest", required=True, help="split manifest (JSONL) from make_splits")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint", default=None, help="Mask2Former checkpoint; omit for the GT pass only")
    parser.add_argument("--max-tiles", type=int, default=None, help="override causal_model.calibration.max_tiles")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    raw = yaml.safe_load(Path(args.params).read_text(encoding="utf-8"))
    seg = load_params(args.params)
    cm = raw.get("causal_model", {}) or {}
    feat_cfg = FeatureConfig.from_dict(cm.get("features"))
    cal_cfg = CalibrationConfig.from_dict(cm.get("calibration"))
    limit = args.max_tiles if args.max_tiles is not None else cal_cfg.max_tiles

    out_dir = Path(args.out_dir)
    gallery_dir = out_dir / "gallery"
    (gallery_dir / "images").mkdir(parents=True, exist_ok=True)
    summary = cal_cfg.summary()
    entries: list[GalleryEntry] = []

    model = None
    if args.checkpoint:
        from csnav.segmentation.model import Mask2FormerModel  # torch: imported only when predicting

        model, _ = Mask2FormerModel.load(args.checkpoint)

    records = _bounded(read_split_manifest(args.manifest, roles=cal_cfg.roles), limit)
    tiles = 0
    with (out_dir / "width_records.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = WidthRecordWriter(fh, summary)
        for batch in _batches(records, seg.eval.batch_size if model is not None else 1):
            images, labels = [], []
            for rec in batch:
                spec = seg.vintages[rec.vintage]
                labels.append(PanopticLabel.load(spec.labels_dir / f"{rec.stem}.tif"))
                images.append(read_imagery_rgb(spec.imagery_dir / f"{rec.stem}.tif") if model is not None else None)
            preds = (
                model.infer(images, seg.eval.score_thresh, seg.eval.mask_thresh, seg.eval.overlap_thresh)
                if model is not None
                else [None] * len(batch)
            )
            for rec, label, image, pred in zip(batch, labels, images, preds):
                tiles += 1
                meta = TileMeta(key=rec.key, vintage=rec.vintage, role=rec.role, spatial=rec.spatial)
                gt_frame, gt_records = label_width_records(meta, label, feat_cfg)
                writer.write(gt_records)
                pred_frame, pred_records = None, []
                if pred is not None:
                    pred_frame, pred_records = prediction_width_records(
                        meta, label, pred.semantic, pred.instance, pred.scores, feat_cfg, seg.eval.iou_thresh
                    )
                    writer.write(pred_records)
                if (
                    len(entries) < cal_cfg.gallery_tiles
                    and gt_frame.roads
                    and stable_fraction(rec.key, cal_cfg.seed) < cal_cfg.gallery_fraction
                ):
                    if image is None:
                        image = read_imagery_rgb(seg.vintages[rec.vintage].imagery_dir / f"{rec.stem}.tif")
                    panels = [("ground truth", render_feature_panel(label.semantic, gt_frame, image))]
                    if pred_frame is not None:
                        panels.append(("prediction", render_feature_panel(pred.semantic, pred_frame, image)))
                    name = f"images/{rec.key.replace('/', '__')}.png"
                    save_panel(render_comparison_panels(panels), gallery_dir / name)
                    entries.append(GalleryEntry(rec.key, name, record_captions([*gt_records, *pred_records])))
            if tiles % 500 < len(batch):
                logger.info("%d tiles, %d records", tiles, writer.rows)

    info = summary.to_dict()
    info["tiles"] = tiles
    info["predictions"] = model is not None
    (out_dir / "width_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    write_calibration_report(summary, out_dir / "width_calibration.html")
    write_feature_gallery(entries, gallery_dir, "V5 - Stage A feature extraction")
    logger.info(
        "done: %d tiles, %d records, recommended width statistic: %s",
        tiles, writer.rows, info["recommended_statistic"],
    )  # fmt: skip
    return 0


def _batches(items: Iterator[TileRecord], size: int) -> Iterator[list[TileRecord]]:
    batch: list[TileRecord] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


if __name__ == "__main__":
    raise SystemExit(main())
