#!/usr/bin/env python3
"""Spot-check views for a segmentation run: split map, block IoU map, prediction gallery, report.

Phase 2, step 2 (``docs/phase2_segmentation.md`` "Visualization"). Writes
under ``--out-dir``:

* ``split_map.html`` - spatial blocks coloured train/val/test, buffer tiles
  in gray (one vintage drawn; all vintages share the geometry). The first
  thing to look at: are the spatial blocks really separated?
* ``block_iou_map.html`` - mean per-tile foreground IoU per block for
  ``--stratum``: where does the model fail geographically?
* ``gallery/index.html`` - imagery | ground truth | prediction | error
  panels for a **bounded** selection from ``--stratum``: the ``--worst`` K
  lowest-IoU tiles, the ``--intersections`` K most intersection-rich, and a
  ``--sample`` of N random ones. Flags persist in the browser and export as
  a text list. Re-runs inference on just those tiles.
* ``report.html`` - params, split stats, training curves, evaluation tables,
  instance/pixel confusion heatmaps, calibration plots, and the noise priors
  with their intervals - one page per run.

Every input is optional except ``--params``/``--manifest``; a section whose
input is missing is skipped, so this also works right after ``make_splits``.

Example::

    uv run python scripts/visualize_segmentation.py --params params.yaml \\
        --manifest data/segmentation/splits.jsonl \\
        --split-stats data/segmentation/split_stats.json \\
        --train-dir out/segmentation/train --eval-dir out/segmentation/eval \\
        --checkpoint models/mask2former/best.pt \\
        --priors data/segmentation/noise_priors.json --out-dir out/segmentation/viz
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.segmentation.config import load_params  # noqa: E402
from csnav.segmentation.splits import read_split_manifest  # noqa: E402
from csnav.viz import segmentation_view as sv  # noqa: E402

logger = logging.getLogger("visualize_segmentation")


def _gallery(args, params) -> None:
    from PIL import Image

    from csnav.segmentation.dataset import load_tile
    from csnav.segmentation.model import Mask2FormerModel

    rows = sv.select_tiles(
        args.eval_dir / "per_tile.csv", args.stratum, worst=args.worst, intersections=args.intersections,
        sample=args.sample, seed=params.train.seed,
    )
    if not rows:
        logger.warning("no tiles selected for the gallery (stratum %r)", args.stratum)
        return
    wanted = {r["key"]: r for r in rows}
    model, _ = Mask2FormerModel.load(args.checkpoint, args.device)
    gallery_dir = args.out_dir / "gallery"
    (gallery_dir / "images").mkdir(parents=True, exist_ok=True)
    entries = []
    for record in read_split_manifest(args.manifest):
        if record.key not in wanted:
            continue
        image, label = load_tile(record, params.vintages)
        pred = model.infer(image, params.eval.score_thresh, params.eval.mask_thresh, params.eval.overlap_thresh)[0]
        panel = sv.render_comparison(image, label.semantic, pred.semantic)
        name = f"images/{record.key.replace('/', '__')}.png"
        Image.fromarray(panel).save(gallery_dir / name)
        row = wanted[record.key]
        entries.append(sv.GalleryEntry(record.key, name, {
            "why": row["reason"], "vintage": record.vintage, "role": record.role, "spatial": record.spatial,
            "thing IoU": row["thing_iou"], "missed": row["missed"], "false pos.": row["false_positives"],
            "swaps": row["class_swaps"], "gt roads/int.": f"{row['gt_roads']}/{row['gt_intersections']}",
        }))
    sv.write_prediction_gallery(entries, gallery_dir, f"Predictions - {args.stratum or 'all strata'}")
    logger.info("wrote gallery with %d tile(s) to %s", len(entries), gallery_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split-stats", type=Path, default=None)
    parser.add_argument("--train-dir", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--priors", type=Path, default=None)
    parser.add_argument("--stratum", default="holdout_strict/pooled", help="evaluation stratum for the gallery / IoU map")
    parser.add_argument("--map-vintage", default=None, help="vintage drawn on the split map (default: first train vintage)")
    parser.add_argument("--worst", type=int, default=24)
    parser.add_argument("--intersections", type=int, default=12)
    parser.add_argument("--sample", type=int, default=24)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    params = load_params(args.params)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fmap = sv.split_map(read_split_manifest(args.manifest), params.split.block_tiles, params.split.canonical_level,
                        vintage=args.map_vintage or params.plan.train[0])
    fmap.save(str(args.out_dir / "split_map.html"))

    per_tile = args.eval_dir / "per_tile.csv" if args.eval_dir else None
    if per_tile is not None and per_tile.exists():
        try:
            sv.block_iou_map(per_tile, args.stratum, params.split.block_tiles, params.split.canonical_level).save(
                str(args.out_dir / "block_iou_map.html"))
        except ValueError as exc:
            logger.warning("block IoU map skipped: %s", exc)
        if args.checkpoint is not None and args.checkpoint.exists():
            _gallery(args, params)

    confusion = {}
    eval_metrics = None
    if args.eval_dir is not None and (args.eval_dir / "eval_metrics.json").exists():
        from csnav.segmentation.confusion_matrix import ConfusionMatrix

        eval_metrics = json.loads((args.eval_dir / "eval_metrics.json").read_text(encoding="utf-8"))
        prefix = params.priors_from
        for stratum in [f"{prefix}/pooled", "test_id", "val"] + [f"{prefix}/{v}" for v in params.plan.holdout]:
            path = args.eval_dir / "confusion" / f"strict__{stratum.replace('/', '__')}.json"
            if path.exists():
                confusion[stratum] = ConfusionMatrix.load(path).total()
    priors = None
    if args.priors is not None and args.priors.exists():
        from csnav.segmentation.noise_priors import NoisePriors

        priors = NoisePriors.load(args.priors)
    split_stats = json.loads(args.split_stats.read_text(encoding="utf-8")) if args.split_stats and args.split_stats.exists() else None
    train_log = args.train_dir / "train_log.csv" if args.train_dir else None

    sv.build_report(
        args.out_dir / "report.html",
        params_summary={
            "train_vintages": list(params.plan.train),
            "holdout_vintages": list(params.plan.holdout),
            "split": asdict(params.split),
            "model": asdict(params.model),
            "train": asdict(params.train),
            "eval": asdict(params.eval),
            "scale_stratum": params.stratum,
        },
        split_stats=split_stats,
        train_log_csv=train_log,
        eval_metrics=eval_metrics,
        confusion=confusion or None,
        priors=priors,
    )
    logger.info("wrote %s", args.out_dir / "report.html")


if __name__ == "__main__":
    main()
