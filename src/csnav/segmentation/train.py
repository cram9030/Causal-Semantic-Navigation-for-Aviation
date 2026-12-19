"""Mask2Former fine-tuning loop: AdamW, poly LR decay, bf16 autocast on GPU, resumable, early-stopped.

Progress is recorded three ways (``docs/phase2_segmentation.md`` "Tracking"):

* ``train_log.csv`` - one row per epoch (loss, val PQ/mIoU, LR); a DVC plot.
* ``train_metrics.json`` - best epoch and its val metrics; a DVC metric.
* TensorBoard (when installed) - live scalars plus *canary* overlays: a fixed,
  deterministic set of val tiles (intersection-rich first) whose prediction
  is logged every ``canary_every`` epochs, so learning is visible on the same
  tiles across the run.

Resuming: ``last.pt`` carries weights, optimizer, scheduler, epoch, the
epoch history and the early-stopping state. Re-running after an interruption
continues from it (the DVC stage marks the checkpoint directory
``persist: true`` for exactly this reason).

Validation runs `csnav.segmentation.evaluate.evaluate` on at most
``val_max_tiles`` val tiles, chosen deterministically, so per-epoch cost is
bounded however large the AOI gets.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import random
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from csnav.segmentation.config import EvalConfig, TrainConfig, VintageSpec
from csnav.segmentation.dataset import TileDataset, collate
from csnav.segmentation.evaluate import ScoredTile, evaluate
from csnav.segmentation.model import Mask2FormerModel
from csnav.segmentation.splits import TileRecord, stable_fraction

log = logging.getLogger(__name__)

#: DataLoader workers each keep this many batches in flight (PyTorch's default ``prefetch_factor``).
PREFETCH_FACTOR = 2
SHM_PATH = "/dev/shm"


def effective_num_workers(requested: int, batch_bytes: int, shm_path: str = SHM_PATH) -> int:
    """DataLoader worker count that the shared-memory filesystem can actually carry.

    Worker processes hand every batch to the main process through ``/dev/shm``.
    Docker gives a container only 64 MB there by default, which a handful of
    512 px batches overflow - the run then dies mid-epoch with "unable to
    allocate shared memory ... No space left on device". If ``shm_path`` is
    smaller than ``requested x PREFETCH_FACTOR x batch_bytes x 2`` (2x safety),
    this logs a warning and returns 0 (load in the main process: slower, but
    it runs). ``batch_bytes`` is an estimate of one collated batch in bytes.
    Where ``shm_path`` does not exist (non-Linux) the request is returned as is.
    """
    if requested <= 0:
        return 0
    try:
        available = shutil.disk_usage(shm_path).total
    except OSError:
        return requested
    needed = requested * PREFETCH_FACTOR * batch_bytes * 2
    if available >= needed:
        return requested
    log.warning(
        "%s is only %d MB but %d DataLoader workers need ~%d MB; falling back to num_workers=0. "
        "Enlarge it (devcontainer runArgs --shm-size=8g) - see docs/phase2_segmentation.md 'Troubleshooting'.",
        shm_path, available // 2**20, requested, needed // 2**20,
    )
    return 0


LOG_FIELDS = ("epoch", "train_loss", "val_pq_things", "val_pq_road", "val_pq_intersection", "val_miou", "lr", "steps")


def run_fingerprint(model_cfg: Mapping[str, Any], train_cfg: TrainConfig, manifest_path: str | Path | None) -> str:
    """Stable id of a training run: model config, run-defining train config, and the split manifest's bytes."""
    digest = hashlib.sha256()
    digest.update(json.dumps({"model": dict(model_cfg), "train": train_cfg.fingerprint_fields()}, sort_keys=True).encode())
    if manifest_path is not None:
        with Path(manifest_path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def bounded_subset(records: Sequence[TileRecord], max_tiles: int, seed: int = 0) -> list[TileRecord]:
    """Deterministic subset of at most ``max_tiles`` records (stable across runs and machines)."""
    if max_tiles <= 0 or len(records) <= max_tiles:
        return list(records)
    return sorted(records, key=lambda r: stable_fraction(r.key, seed))[:max_tiles]


def select_canaries(records: Sequence[TileRecord], n: int, seed: int = 0) -> list[TileRecord]:
    """``n`` val tiles for visual tracking: intersection-rich first, one per block where possible, stable order."""
    ranked = sorted(records, key=lambda r: (-r.intersection_instances, -r.road_instances, stable_fraction(r.key, seed)))
    chosen: list[TileRecord] = []
    blocks: set[tuple[str, tuple[int, int]]] = set()
    for r in ranked:
        if len(chosen) >= n:
            break
        if (r.vintage, r.block) in blocks:
            continue
        blocks.add((r.vintage, r.block))
        chosen.append(r)
    for r in ranked:  # top up if there were too few distinct blocks
        if len(chosen) >= n:
            break
        if r not in chosen:
            chosen.append(r)
    return chosen


def _param_groups(model: Mask2FormerModel, cfg: TrainConfig) -> list[dict[str, Any]]:
    backbone, rest = [], []
    for name, param in model.network.named_parameters():
        if not param.requires_grad:
            continue
        (backbone if ".pixel_level_module.encoder." in f".{name}" else rest).append(param)
    return [
        {"params": backbone, "lr": cfg.lr * cfg.backbone_lr_mult},
        {"params": rest, "lr": cfg.lr},
    ]


def _tensorboard(log_dir: Path | None):
    if log_dir is None:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:  # tensorboard is in the `ml` extra; degrade gracefully without it
        log.warning("tensorboard not installed - skipping TensorBoard logging")
        return None
    return SummaryWriter(log_dir=str(log_dir))


def _write_log(path: Path, history: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        writer.writeheader()
        for row in history:
            writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def _score(metrics: Mapping[str, float]) -> float:
    value = metrics.get("pq/things", float("nan"))
    return -1.0 if value is None or math.isnan(value) else float(value)


def train(
    model: Mask2FormerModel,
    train_records: Sequence[TileRecord],
    val_records: Sequence[TileRecord],
    vintages: Mapping[str, VintageSpec],
    cfg: TrainConfig,
    eval_cfg: EvalConfig,
    checkpoint_dir: str | Path,
    out_dir: str | Path,
    tensorboard_dir: str | Path | None = None,
    max_steps_per_epoch: int | None = None,
    run_info: Mapping[str, Any] | None = None,
    fingerprint: str | None = None,
    render_canary: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Fine-tune ``model``; returns (and writes) the ``train_metrics.json`` payload.

    ``checkpoint_dir`` receives ``last.pt`` (resumable) and ``best.pt`` (best
    val PQ over road + intersection). ``out_dir`` receives ``train_log.csv``
    and ``train_metrics.json``. ``max_steps_per_epoch`` caps an epoch (smoke
    tests / the overfit check). ``render_canary(image, true_semantic,
    predicted_semantic)`` draws the uint8 RGB panel logged to TensorBoard for
    each canary tile; without it no panels are logged.

    ``fingerprint`` identifies the run (see `run_fingerprint`). An existing
    ``last.pt`` is resumed only if its fingerprint matches; otherwise - the
    learning rate, split or model changed since it was written - the stale
    checkpoints and TensorBoard logs are discarded and training starts fresh,
    so a persisted checkpoint directory can never silently continue a
    different experiment.
    """
    checkpoint_dir, out_dir = Path(checkpoint_dir), Path(out_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed)

    dataset = TileDataset(train_records, vintages, model.input_size, augment=cfg.augment)
    if len(dataset) == 0:
        raise ValueError("no training tiles")
    generator = torch.Generator().manual_seed(cfg.seed)
    # float32 pixels + one byte-ish mask per class per pixel, per tile; generous on purpose.
    batch_bytes = cfg.batch_size * model.input_size**2 * (3 * 4 + 8)
    num_workers = effective_num_workers(cfg.num_workers, batch_bytes)
    if cfg.vintage_balanced:
        sampler = WeightedRandomSampler(dataset.balanced_weights(cfg.vintage_weights), num_samples=len(dataset), replacement=True, generator=generator)
        loader = DataLoader(dataset, batch_size=cfg.batch_size, sampler=sampler, num_workers=num_workers, collate_fn=collate)
    else:
        loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, generator=generator, num_workers=num_workers, collate_fn=collate)

    steps_per_epoch = len(loader) if max_steps_per_epoch is None else min(len(loader), max_steps_per_epoch)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    optimizer = torch.optim.AdamW(_param_groups(model, cfg), weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1 - step / total_steps) ** 0.9)

    val_subset = bounded_subset(val_records, cfg.val_max_tiles, cfg.seed)
    canaries = {r.key for r in select_canaries(val_subset, cfg.canary_tiles, cfg.seed)}

    start_epoch, best, best_epoch, bad_epochs = 0, -1.0, -1, 0
    history: list[dict[str, Any]] = []
    best_metrics: dict[str, float] = {}
    last_path = checkpoint_dir / "last.pt"
    if last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        if ckpt.get("fingerprint") != fingerprint:
            log.warning("%s belongs to a different run configuration - starting fresh", last_path)
            for stale in (last_path, checkpoint_dir / "best.pt"):
                stale.unlink(missing_ok=True)
            if tensorboard_dir is not None and Path(tensorboard_dir).is_dir():
                for event_file in Path(tensorboard_dir).rglob("events.out.tfevents.*"):
                    event_file.unlink()
            ckpt = None
    else:
        ckpt = None
    if ckpt is not None:
        model.network.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best, best_epoch, bad_epochs = float(ckpt["best"]), int(ckpt["best_epoch"]), int(ckpt["bad_epochs"])
        history = list(ckpt["history"])
        best_metrics = dict(ckpt.get("best_metrics", {}))
        log.info("resuming from %s at epoch %d (best val PQ %.4f @ %d)", last_path, start_epoch, best, best_epoch)

    use_amp = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
    writer = _tensorboard(Path(tensorboard_dir) if tensorboard_dir else None)
    stopped_early = False
    try:
        for epoch in range(start_epoch, cfg.epochs):
            model.network.train()
            losses = []
            for step, batch in enumerate(loader):
                if step >= steps_per_epoch:
                    break
                with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    loss = model.loss(batch["pixel_values"], batch["mask_labels"], batch["class_labels"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.network.parameters(), cfg.grad_clip)
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.detach()))
                if writer is not None:
                    writer.add_scalar("train/loss_step", losses[-1], epoch * steps_per_epoch + step)

            log_canaries = writer is not None and render_canary is not None and (epoch % max(1, cfg.canary_every) == 0 or epoch == cfg.epochs - 1)

            def on_tile(scored: ScoredTile, log_canaries: bool = log_canaries, epoch: int = epoch) -> None:
                if log_canaries and scored.sample.record.key in canaries:
                    panel = render_canary(scored.sample.image, scored.sample.label.semantic, scored.prediction.semantic)
                    writer.add_image(f"canary/{scored.sample.record.key}", panel, epoch, dataformats="HWC")

            evaluator = evaluate(
                model, val_subset, vintages, eval_cfg, strata_fn=lambda r: ("val",), edge=False, on_tile=on_tile
            )
            val = evaluator.metrics().get("strict", {}).get("val", {})
            row = {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                "val_pq_things": val.get("pq/things", float("nan")),
                "val_pq_road": val.get("pq/road", float("nan")),
                "val_pq_intersection": val.get("pq/intersection", float("nan")),
                "val_miou": val.get("miou", float("nan")),
                "lr": optimizer.param_groups[-1]["lr"],
                "steps": len(losses),
            }
            history.append(row)
            _write_log(out_dir / "train_log.csv", history)
            if writer is not None:
                for k in ("train_loss", "val_pq_things", "val_pq_road", "val_pq_intersection", "val_miou", "lr"):
                    writer.add_scalar(f"epoch/{k}", row[k], epoch)
                writer.flush()
            log.info("epoch %d: loss %.4f val PQ %.4f mIoU %.4f", epoch, row["train_loss"], row["val_pq_things"], row["val_miou"])

            score = _score(val)
            if score > best:
                best, best_epoch, bad_epochs, best_metrics = score, epoch, 0, dict(val)
                model.save(checkpoint_dir / "best.pt", epoch=epoch, val_metrics=best_metrics, run_info=dict(run_info or {}))
            else:
                bad_epochs += 1
            model.save(
                last_path,
                epoch=epoch,
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                best=best,
                best_epoch=best_epoch,
                bad_epochs=bad_epochs,
                history=history,
                best_metrics=best_metrics,
                fingerprint=fingerprint,
            )
            if cfg.patience > 0 and bad_epochs >= cfg.patience:
                stopped_early = True
                log.info("early stopping at epoch %d (no val improvement for %d epochs)", epoch, bad_epochs)
                break
    finally:
        if writer is not None:
            writer.close()

    if not (checkpoint_dir / "best.pt").exists():  # e.g. zero epochs requested
        model.save(checkpoint_dir / "best.pt", epoch=-1, val_metrics={}, run_info=dict(run_info or {}))
    payload = {
        "best_epoch": best_epoch,
        "best_val_pq_things": best,
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "train_tiles": len(dataset),
        "val_tiles": len(val_subset),
        "best_val": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in best_metrics.items()},
        "train_config": asdict(cfg),
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
