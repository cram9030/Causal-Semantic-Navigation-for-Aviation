#!/usr/bin/env python3
"""Build the spatial x vintage split manifest for Mask2Former fine-tuning.

Phase 2, step 2 (``docs/phase2_segmentation.md`` "Train / val / test"):
streams every labelled tile of every train and hold-out vintage named in
``params.yaml``'s ``segmentation:`` block, assigns each one a spatial split
(train/val/test/buffer, by canonical level-21 block) and a role
(train/val/test/holdout/excluded), and writes:

* ``--manifest``: one JSON line per tile (`csnav.segmentation.splits.TileRecord`).
* ``--stats``: per-vintage and per-evaluation-stratum counts (tiles,
  intersection instances, default-width fraction, class pixel fractions)
  and the gate results.
* ``--metrics``: the flat numbers for ``dvc metrics show``.

Exits non-zero if a gate fails - e.g. a hold-out vintage's spatial-test
blocks contain fewer than ``split.min_intersections`` intersections - unless
``--allow-gate-failures`` is passed. Fix a failure by editing
``segmentation.split`` in ``params.yaml`` (block size, seed, fractions) and
re-running ``uv run dvc repro``.

Memory: tiles stream through one at a time; nothing per-tile is kept.

Example::

    uv run python scripts/make_splits.py --params params.yaml \\
        --manifest data/segmentation/splits.jsonl \\
        --stats data/segmentation/split_stats.json \\
        --metrics out/segmentation/split_metrics.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.segmentation.config import load_params  # noqa: E402
from csnav.segmentation.splits import SplitStats, iter_tile_records, write_split_manifest  # noqa: E402

logger = logging.getLogger("make_splits")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--no-pixel-stats", action="store_true", help="skip reading label rasters for class pixel fractions")
    parser.add_argument("--allow-gate-failures", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    params = load_params(args.params)
    stats = SplitStats(params.split, params.plan)
    count = write_split_manifest(iter_tile_records(params, pixel_stats=not args.no_pixel_stats), args.manifest, stats)
    report = stats.to_dict()
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.metrics is not None:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(stats.metrics(), indent=2), encoding="utf-8")

    logger.info("wrote %d tile record(s) to %s", count, args.manifest)
    for stratum, tally in report["by_stratum"].items():
        logger.info("  %-28s %6d tiles  %5d intersections", stratum, tally["tiles"], tally["intersection_instances"])
    for failure in report["gate_failures"]:
        logger.error("gate: %s", failure)
    if report["gate_failures"] and not args.allow_gate_failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
