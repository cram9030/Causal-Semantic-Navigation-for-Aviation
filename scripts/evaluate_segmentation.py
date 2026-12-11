#!/usr/bin/env python3
"""Evaluate a fine-tuned Mask2Former checkpoint per evaluation stratum, streaming.

Phase 2, step 2 (``docs/phase2_segmentation.md`` "Evaluation"). Scores every
val / test / hold-out tile in the split manifest once, and writes under
``--out-dir``:

* ``eval_metrics.json`` - ``{variant: {stratum: metrics}}`` where variant is
  ``strict`` or ``edge`` (edge-tolerant: a band of ``eval.edge_ignore_px``
  pixels around label boundaries ignored) and strata are ``val``,
  ``test_id``, ``holdout/<vintage>``, ``holdout_strict/<vintage>`` and their
  ``pooled`` forms. Metrics: PQ/SQ/RQ per class, pixel IoU, instance
  detection rate, correct-class rate and false positives per km^2.
* ``eval_summary.json`` - the headline numbers, flat, for ``dvc metrics``.
* ``per_tile.csv`` - one row per tile (written as it goes), driving the
  prediction gallery's worst-tile selection and the block IoU map.
* ``confusion/<variant>__<stratum>.json`` - per-block `ConfusionMatrix`
  counts, the input to ``scripts/build_noise_priors.py``.

Memory: tiles stream through in batches of ``eval.batch_size``; every
cross-tile accumulator is a fixed-size count.

Example::

    uv run python scripts/evaluate_segmentation.py --params params.yaml \\
        --manifest data/segmentation/splits.jsonl \\
        --checkpoint models/mask2former/best.pt --out-dir out/segmentation/eval
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.segmentation.config import load_params  # noqa: E402
from csnav.segmentation.evaluate import evaluate  # noqa: E402
from csnav.segmentation.model import Mask2FormerModel  # noqa: E402
from csnav.segmentation.splits import read_split_manifest  # noqa: E402

logger = logging.getLogger("evaluate_segmentation")

SUMMARY_KEYS = ("pq/things", "pq/road", "pq/intersection", "miou", "p_detect/road", "p_detect/intersection",
                "fp_per_km2/road", "fp_per_km2/intersection")  # fmt: skip


def _clean(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    return value


def confusion_filename(variant: str, stratum: str) -> str:
    return f"{variant}__{stratum.replace('/', '__')}.json"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    params = load_params(args.params)
    model, ckpt = Mask2FormerModel.load(args.checkpoint, args.device)
    logger.info("loaded %s (epoch %s) on %s", args.checkpoint, ckpt.get("epoch"), model.device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    evaluator = evaluate(
        model,
        read_split_manifest(args.manifest, roles=["val", "test", "holdout"]),
        params.vintages,
        params.eval,
        per_tile_csv=args.out_dir / "per_tile.csv",
    )
    metrics = evaluator.metrics()
    (args.out_dir / "eval_metrics.json").write_text(json.dumps(_clean(metrics), indent=2), encoding="utf-8")

    summary = {}
    for variant, strata in metrics.items():
        for stratum, values in strata.items():
            if stratum.endswith("/pooled") or stratum in ("val", "test_id") or stratum.startswith("holdout_strict/"):
                for key in SUMMARY_KEYS:
                    summary[f"{variant}/{stratum}/{key}"] = _clean(values.get(key))
    (args.out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    confusion_dir = args.out_dir / "confusion"
    for (variant, stratum), cm in evaluator.confusion.items():
        cm.save(confusion_dir / confusion_filename(variant, stratum))

    for stratum, values in metrics.get("strict", {}).items():
        logger.info("%-28s tiles %5d  PQ(things) %.3f  mIoU %.3f", stratum, values["tiles"], values["pq/things"], values["miou"])


if __name__ == "__main__":
    main()
