#!/usr/bin/env python3
"""Fine-tune Mask2Former on the split manifest's training tiles.

Phase 2, step 2 (``docs/phase2_segmentation.md`` "Training"). Reads every
hyperparameter from ``params.yaml``'s ``segmentation:`` block. Starts from
the pinned Hugging Face checkpoint (``segmentation.model.hf_id`` @
``revision`` - the only step that needs network access), trains on
``role=train`` tiles with vintage-balanced sampling, validates on
``role=val`` tiles each epoch, and writes:

* ``<--checkpoint-dir>/best.pt`` (best val PQ over road + intersection) and
  ``last.pt`` (resumable - re-running after an interruption continues).
* ``<--out-dir>/train_log.csv`` (per-epoch, a DVC plot) and
  ``train_metrics.json`` (a DVC metric).
* ``<--preview>`` - a PNG grid of augmented training samples with their
  target masks, written *before* training, to catch a label/augmentation
  misalignment before spending GPU time.
* TensorBoard logs under ``--tensorboard-dir`` (loss/PQ curves, canary-tile
  overlays): ``uv run tensorboard --logdir out/segmentation/tb``.

``--overfit N`` is the sanity gate to run first: train and validate on the
same N training tiles with no augmentation. Loss should approach zero and
val PQ approach its maximum; if it does not, the bug is in label conversion
or loss wiring, not generalisation. Point it at scratch output directories.

``--tiny`` swaps in a tiny random-init model (no download) - for CPU smoke
tests of the pipeline only.

Example::

    uv run python scripts/train_mask2former.py --params params.yaml \\
        --manifest data/segmentation/splits.jsonl \\
        --checkpoint-dir models/mask2former --out-dir out/segmentation/train \\
        --tensorboard-dir out/segmentation/tb --preview out/segmentation/train/dataset_preview.png
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.segmentation.config import load_params  # noqa: E402
from csnav.segmentation.dataset import TileDataset  # noqa: E402
from csnav.segmentation.model import Mask2FormerModel, tiny_config  # noqa: E402
from csnav.segmentation.splits import read_split_manifest  # noqa: E402
from csnav.segmentation.train import bounded_subset, run_fingerprint, select_canaries, train  # noqa: E402
from csnav.viz.segmentation_view import render_comparison, write_dataset_preview  # noqa: E402

logger = logging.getLogger("train_mask2former")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tensorboard-dir", type=Path, default=None)
    parser.add_argument("--preview", type=Path, default=None, help="write a dataset-preview PNG here before training")
    parser.add_argument("--preview-count", type=int, default=12)
    parser.add_argument("--overfit", type=int, default=0, metavar="N", help="sanity check: train+validate on N train tiles")
    parser.add_argument("--tiny", action="store_true", help="tiny random-init model (tests / CPU smoke runs)")
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="override segmentation.train.epochs (smoke runs only)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    params = load_params(args.params)
    train_cfg = params.train
    if args.epochs is not None:
        train_cfg = dataclasses.replace(train_cfg, epochs=args.epochs)

    train_records = list(read_split_manifest(args.manifest, roles=["train"]))  # records only - no pixels
    val_records = list(read_split_manifest(args.manifest, roles=["val"]))
    if args.overfit:
        train_records = select_canaries(train_records, args.overfit, train_cfg.seed)
        val_records = list(train_records)
        train_cfg = dataclasses.replace(
            train_cfg, augment=False, vintage_balanced=False, patience=0, val_max_tiles=args.overfit,
            batch_size=min(train_cfg.batch_size, args.overfit),
        )
        logger.info("overfit check on %d tile(s): %s", len(train_records), [r.key for r in train_records])
    logger.info("%d train / %d val tile(s)", len(train_records), len(val_records))

    if args.tiny:
        input_size = 64
        model = Mask2FormerModel.from_config(tiny_config(input_size), input_size, args.device)
    else:
        model = Mask2FormerModel.from_pretrained(
            params.model.hf_id, params.model.revision, params.model.input_size, args.device
        )
    logger.info("model on %s", model.device)

    if args.preview is not None:
        preview_ds = TileDataset(train_records, params.vintages, model.input_size, augment=train_cfg.augment)
        picks = bounded_subset(train_records, args.preview_count, train_cfg.seed)
        index = {r.key: i for i, r in enumerate(train_records)}
        write_dataset_preview(preview_ds, [index[r.key] for r in picks], args.preview)
        logger.info("wrote dataset preview to %s", args.preview)

    result = train(
        model,
        train_records,
        val_records,
        params.vintages,
        train_cfg,
        params.eval,
        checkpoint_dir=args.checkpoint_dir,
        out_dir=args.out_dir,
        tensorboard_dir=args.tensorboard_dir,
        max_steps_per_epoch=args.max_steps_per_epoch,
        render_canary=render_comparison,
        fingerprint=run_fingerprint(
            {**dataclasses.asdict(params.model), "tiny": args.tiny, "overfit": args.overfit}, train_cfg, args.manifest
        ),
        run_info={
            "hf_id": params.model.hf_id,
            "revision": params.model.revision,
            "train_vintages": list(params.plan.train),
            "holdout_vintages": list(params.plan.holdout),
            "tiny": args.tiny,
            "overfit": args.overfit,
        },
    )
    logger.info("best val PQ(things) %.4f at epoch %d", result["best_val_pq_things"], result["best_epoch"])


if __name__ == "__main__":
    main()
