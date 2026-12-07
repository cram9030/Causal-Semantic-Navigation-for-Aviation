"""Single-pass, stratified evaluation shared by in-training validation and the evaluation stage.

Memory: tiles stream through in batches of ``EvalConfig.batch_size`` (only
that many tiles resident at once); everything accumulated across tiles is a
fixed-size count (`PanopticQualityAccumulator`, per-block `ConfusionMatrix`),
and per-tile rows are written straight to a CSV file, never collected in a
list. This is what lets the same code run on the dev AOI and the full pilot
AOI (CLAUDE.md testing priority 5).

Every tile is scored twice when ``edge_ignore_px > 0``: *strict* (every
pixel counts) and *edge-tolerant* (a band of ``edge_ignore_px`` native
pixels around every label boundary is ignored), because CSJ-derived road
edges are approximate. Both are reported, labelled.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from csnav.segmentation.config import EvalConfig, VintageSpec
from csnav.segmentation.confusion_matrix import ConfusionMatrix, tile_area_m2
from csnav.segmentation.dataset import EvalSample, iter_eval_samples
from csnav.segmentation.metrics import (
    CLASS_NAMES,
    PanopticQualityAccumulator,
    TileMatch,
    edge_ignore_mask,
    match_tile,
)
from csnav.segmentation.model import Mask2FormerModel, PanopticResult
from csnav.segmentation.splits import TileRecord, eval_strata

VARIANTS = ("strict", "edge")

PER_TILE_FIELDS = (
    "key", "vintage", "year", "role", "spatial", "block", "strata",
    "gt_roads", "gt_intersections", "pred_roads", "pred_intersections",
    "matched", "class_swaps", "missed", "false_positives",
    "thing_iou", "thing_iou_edge",
)  # fmt: skip


@dataclass(frozen=True)
class ScoredTile:
    """One tile's prediction and its strict (and optional edge-tolerant) `TileMatch`."""

    sample: EvalSample
    prediction: PanopticResult
    strict: TileMatch
    edge: TileMatch | None


def _batched(items: Iterable[EvalSample], size: int) -> Iterator[list[EvalSample]]:
    batch: list[EvalSample] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def iter_scored_tiles(
    model: Mask2FormerModel,
    samples: Iterable[EvalSample],
    cfg: EvalConfig,
    edge: bool = True,
) -> Iterator[ScoredTile]:
    """Infer and score tiles one batch at a time (single pass over ``samples``)."""
    for batch in _batched(samples, max(1, cfg.batch_size)):
        predictions = model.infer(
            [s.image for s in batch],
            score_thresh=cfg.score_thresh,
            mask_thresh=cfg.mask_thresh,
            overlap_thresh=cfg.overlap_thresh,
        )
        for sample, pred in zip(batch, predictions):
            gt_sem, gt_inst = sample.label.semantic, sample.label.instance
            strict = match_tile(gt_sem, gt_inst, pred.semantic, pred.instance, pred.scores, cfg.iou_thresh)
            edge_match = None
            if edge and cfg.edge_ignore_px > 0:
                ignore = edge_ignore_mask(gt_sem, gt_inst, cfg.edge_ignore_px)
                edge_match = match_tile(
                    gt_sem, gt_inst, pred.semantic, pred.instance, pred.scores, cfg.iou_thresh, ignore=ignore
                )
            yield ScoredTile(sample, pred, strict, edge_match)


class StratifiedEvaluator:
    """PQ accumulators and confusion matrices per (variant, stratum)."""

    def __init__(self) -> None:
        self.pq: dict[tuple[str, str], PanopticQualityAccumulator] = defaultdict(PanopticQualityAccumulator)
        self.confusion: dict[tuple[str, str], ConfusionMatrix] = {}

    def update(self, record: TileRecord, strata: Iterable[str], strict: TileMatch, edge: TileMatch | None) -> None:
        area = tile_area_m2(record.bounds)
        for stratum in strata:
            for variant, match in (("strict", strict), ("edge", edge)):
                if match is None:
                    continue
                self.pq[(variant, stratum)].update(match)
                cm = self.confusion.get((variant, stratum))
                if cm is None:
                    cm = self.confusion[(variant, stratum)] = ConfusionMatrix(f"{variant}:{stratum}")
                cm.update(match, record.block, area)

    def strata(self) -> list[str]:
        return sorted({s for (_, s) in self.pq})

    def metrics(self) -> dict[str, Any]:
        """Nested ``{variant: {stratum: {metric: value}}}`` - PQ/SQ/RQ/IoU plus instance detection rates."""
        out: dict[str, Any] = {}
        for (variant, stratum), acc in sorted(self.pq.items()):
            values = acc.compute()
            total = self.confusion[(variant, stratum)].total()
            for c in (1, 2):
                name = CLASS_NAMES[c]
                values[f"p_detect/{name}"] = total.p_detect(c)
                values[f"p_correct_class/{name}"] = total.p_correct_class(c)
                values[f"fp_per_km2/{name}"] = total.fp_rate_per_km2(c)
            out.setdefault(variant, {})[stratum] = values
        return out


def _per_tile_row(scored: ScoredTile, strata: tuple[str, ...]) -> dict[str, Any]:
    r = scored.sample.record
    m = scored.strict
    pred = scored.prediction
    return {
        "key": r.key,
        "vintage": r.vintage,
        "year": r.year,
        "role": r.role,
        "spatial": r.spatial,
        "block": f"{r.block[0]}_{r.block[1]}",
        "strata": ";".join(strata),
        "gt_roads": r.road_instances,
        "gt_intersections": r.intersection_instances,
        "pred_roads": sum(1 for i in pred.instances if i.class_id == 1),
        "pred_intersections": sum(1 for i in pred.instances if i.class_id == 2),
        "matched": sum(1 for p in m.pairs if p.gt_class == p.pred_class),
        "class_swaps": sum(1 for p in m.pairs if p.gt_class != p.pred_class),
        "missed": len(m.missed),
        "false_positives": len(m.false_positives),
        "thing_iou": f"{m.thing_iou():.4f}",
        "thing_iou_edge": f"{scored.edge.thing_iou():.4f}" if scored.edge is not None else "",
    }


def evaluate(
    model: Mask2FormerModel,
    records: Iterable[TileRecord],
    vintages: Mapping[str, VintageSpec],
    cfg: EvalConfig,
    strata_fn: Callable[[TileRecord], tuple[str, ...]] = eval_strata,
    per_tile_csv: str | Path | None = None,
    edge: bool = True,
    on_tile: Callable[[ScoredTile], None] | None = None,
) -> StratifiedEvaluator:
    """Evaluate ``model`` over ``records`` in one streaming pass.

    Tiles with no strata (train/excluded roles under the default
    ``strata_fn``) are skipped before any imagery is read. ``on_tile`` sees
    each `ScoredTile` as it streams past (e.g. canary logging) and must not
    retain it.
    """
    evaluator = StratifiedEvaluator()
    wanted = ((r, strata_fn(r)) for r in records)
    wanted = ((r, s) for r, s in wanted if s)
    strata_by_key: dict[str, tuple[str, ...]] = {}

    def samples() -> Iterator[EvalSample]:
        for record, strata in wanted:
            strata_by_key[record.key] = strata
            yield from iter_eval_samples([record], vintages)

    writer = None
    fh = None
    if per_tile_csv is not None:
        Path(per_tile_csv).parent.mkdir(parents=True, exist_ok=True)
        fh = Path(per_tile_csv).open("w", newline="", encoding="utf-8")
        writer = csv.DictWriter(fh, fieldnames=PER_TILE_FIELDS)
        writer.writeheader()
    try:
        for scored in iter_scored_tiles(model, samples(), cfg, edge=edge):
            record = scored.sample.record
            strata = strata_by_key.pop(record.key)
            evaluator.update(record, strata, scored.strict, scored.edge)
            if writer is not None:
                writer.writerow(_per_tile_row(scored, strata))
            if on_tile is not None:
                on_tile(scored)
    finally:
        if fh is not None:
            fh.close()
    return evaluator
