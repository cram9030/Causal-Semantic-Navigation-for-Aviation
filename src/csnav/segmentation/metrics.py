"""Per-tile segment matching, Panoptic Quality, and pixel confusion - pure numpy.

A tile's ground truth and prediction are both given as a pair of native-
resolution bands, ``semantic`` (class id per pixel, `PanopticClass`) and
``instance`` (segment id per pixel; 0 = background "stuff"). `match_tile`
computes everything downstream consumers need from one tile, in one pass over
its pixels:

* **Panoptic Quality** counts (Kirillov et al. 2019, https://arxiv.org/abs/1801.00868):
  a prediction and a ground-truth segment of the *same class* match iff
  IoU > 0.5 (which makes matches unique). Background is scored as one stuff
  segment per tile.
* **Instance outcomes** for the noise model (the slice DAG matches *instances*
  to manifest landmarks): thing segments are matched *class-agnostically* at
  ``IoU >= iou_thresh`` so a road predicted as an intersection is a recorded
  class swap, not a miss plus a false positive. ``iou_thresh`` must be >= 0.5
  so matches stay unique.
* **Pixel confusion** (3x3 true x predicted counts).

``ignore`` (optional bool mask) removes pixels from every count - used for the
edge-tolerant variant that ignores a band around label boundaries (CSJ-derived
road edges are approximate; see ``docs/phase2_segmentation.md``). Following
the PQ convention, an unmatched prediction that is mostly (> 50 %) ignored
pixels is not counted as a false positive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from csnav.data.ground_truth.labels import PanopticClass

NUM_CLASSES = len(PanopticClass)
CLASS_NAMES = tuple(c.name.lower() for c in PanopticClass)
THING_CLASSES = (int(PanopticClass.ROAD), int(PanopticClass.INTERSECTION))


@dataclass(frozen=True)
class InstancePair:
    """A class-agnostic instance match: true class, predicted class, IoU, predicted score."""

    gt_class: int
    pred_class: int
    iou: float
    score: float


@dataclass
class TileMatch:
    """Everything `match_tile` derives from one tile. Counts are plain ints / small arrays."""

    pq_tp: np.ndarray = field(default_factory=lambda: np.zeros(NUM_CLASSES, dtype=np.int64))
    pq_fp: np.ndarray = field(default_factory=lambda: np.zeros(NUM_CLASSES, dtype=np.int64))
    pq_fn: np.ndarray = field(default_factory=lambda: np.zeros(NUM_CLASSES, dtype=np.int64))
    pq_iou_sum: np.ndarray = field(default_factory=lambda: np.zeros(NUM_CLASSES, dtype=np.float64))
    pairs: list[InstancePair] = field(default_factory=list)
    missed: list[int] = field(default_factory=list)  # gt classes of unmatched true instances
    false_positives: list[tuple[int, float]] = field(default_factory=list)  # (pred class, score)
    pixel: np.ndarray = field(default_factory=lambda: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64))

    def thing_iou(self) -> float:
        """Foreground (road + intersection, merged) pixel IoU for this tile; NaN if neither side has any."""
        fg = list(THING_CLASSES)
        tp = self.pixel[np.ix_(fg, fg)].sum()
        gt = self.pixel[fg, :].sum()
        pr = self.pixel[:, fg].sum()
        union = gt + pr - tp
        return float(tp / union) if union else float("nan")


def _segments(semantic: np.ndarray, instance: np.ndarray, valid: np.ndarray) -> dict[int, tuple[int, int]]:
    """``{segment_id: (class, area)}`` over valid pixels. Segment 0 is background stuff."""
    seg = np.where(semantic == int(PanopticClass.BACKGROUND), 0, instance.astype(np.int64))
    ids = seg[valid]
    classes = semantic[valid].astype(np.int64)
    out: dict[int, tuple[int, int]] = {}
    if ids.size == 0:
        return out
    uniq, first, counts = np.unique(ids, return_index=True, return_counts=True)
    for sid, idx, cnt in zip(uniq.tolist(), first.tolist(), counts.tolist()):
        out[int(sid)] = (int(classes[idx]), int(cnt))
    return out


def _segment_map(semantic: np.ndarray, instance: np.ndarray) -> np.ndarray:
    return np.where(semantic == int(PanopticClass.BACKGROUND), 0, instance.astype(np.int64))


def match_tile(
    gt_semantic: np.ndarray,
    gt_instance: np.ndarray,
    pred_semantic: np.ndarray,
    pred_instance: np.ndarray,
    pred_scores: Mapping[int, float] | None = None,
    iou_thresh: float = 0.5,
    ignore: np.ndarray | None = None,
) -> TileMatch:
    """Match one tile's predicted segments against its ground truth (see module docstring).

    All arrays are the same ``(H, W)`` native grid. ``pred_scores`` maps a
    predicted instance id to its confidence in [0, 1] (missing -> 1.0).
    """
    if iou_thresh < 0.5:
        raise ValueError("iou_thresh must be >= 0.5 so instance matches are unique")
    shapes = {gt_semantic.shape, gt_instance.shape, pred_semantic.shape, pred_instance.shape}
    if len(shapes) != 1:
        raise ValueError(f"tile arrays differ in shape: {shapes}")
    pred_scores = pred_scores or {}
    valid = np.ones(gt_semantic.shape, dtype=bool) if ignore is None else ~ignore

    result = TileMatch()
    gt_cls = gt_semantic[valid].astype(np.int64)
    pr_cls = pred_semantic[valid].astype(np.int64)
    np.add.at(result.pixel, (np.clip(gt_cls, 0, NUM_CLASSES - 1), np.clip(pr_cls, 0, NUM_CLASSES - 1)), 1)

    gt_map = _segment_map(gt_semantic, gt_instance)
    pr_map = _segment_map(pred_semantic, pred_instance)
    gt_segs = _segments(gt_semantic, gt_instance, valid)
    pr_segs = _segments(pred_semantic, pred_instance, valid)

    # Joint (gt segment, pred segment) pixel counts over valid pixels.
    g = gt_map[valid]
    p = pr_map[valid]
    inter: dict[tuple[int, int], int] = {}
    if g.size:
        stride = int(p.max()) + 1
        joint, counts = np.unique(g * stride + p, return_counts=True)
        for key, cnt in zip(joint.tolist(), counts.tolist()):
            inter[(key // stride, key % stride)] = cnt

    def iou(gid: int, pid: int) -> float:
        i = inter.get((gid, pid), 0)
        if not i:
            return 0.0
        return i / (gt_segs[gid][1] + pr_segs[pid][1] - i)

    # Ignored-pixel fraction per predicted segment (PQ void rule).
    ignored_frac: dict[int, float] = {}
    if ignore is not None and ignore.any():
        ig_ids, ig_counts = np.unique(pr_map[ignore], return_counts=True)
        for pid, cnt in zip(ig_ids.tolist(), ig_counts.tolist()):
            total = cnt + pr_segs.get(pid, (0, 0))[1]
            ignored_frac[pid] = cnt / total if total else 0.0

    # --- Panoptic Quality: same-class matches at IoU > 0.5 -------------------------
    pq_gt_matched: set[int] = set()
    pq_pr_matched: set[int] = set()
    for (gid, pid), _ in inter.items():
        if gid not in gt_segs or pid not in pr_segs:
            continue
        cls = gt_segs[gid][0]
        if pr_segs[pid][0] != cls:
            continue
        value = iou(gid, pid)
        if value > 0.5:
            result.pq_tp[cls] += 1
            result.pq_iou_sum[cls] += value
            pq_gt_matched.add(gid)
            pq_pr_matched.add(pid)
    for gid, (cls, _) in gt_segs.items():
        if gid not in pq_gt_matched:
            result.pq_fn[cls] += 1
    for pid, (cls, _) in pr_segs.items():
        if pid not in pq_pr_matched and ignored_frac.get(pid, 0.0) <= 0.5:
            result.pq_fp[cls] += 1

    # --- Instance outcomes: class-agnostic thing matching at IoU >= iou_thresh -----
    gt_things = {gid: c for gid, (c, _) in gt_segs.items() if gid != 0 and c in THING_CLASSES}
    pr_things = {pid: c for pid, (c, _) in pr_segs.items() if pid != 0 and c in THING_CLASSES}
    candidates = sorted(
        ((iou(gid, pid), gid, pid) for (gid, pid) in inter if gid in gt_things and pid in pr_things),
        reverse=True,
    )
    gt_done: set[int] = set()
    pr_done: set[int] = set()
    for value, gid, pid in candidates:
        if value < iou_thresh or gid in gt_done or pid in pr_done:
            continue
        gt_done.add(gid)
        pr_done.add(pid)
        result.pairs.append(
            InstancePair(gt_things[gid], pr_things[pid], float(value), float(pred_scores.get(pid, 1.0)))
        )
    result.missed = [c for gid, c in gt_things.items() if gid not in gt_done]
    result.false_positives = [
        (c, float(pred_scores.get(pid, 1.0)))
        for pid, c in pr_things.items()
        if pid not in pr_done and ignored_frac.get(pid, 0.0) <= 0.5
    ]
    return result


def edge_ignore_mask(semantic: np.ndarray, instance: np.ndarray, width_px: int) -> np.ndarray:
    """Bool mask of pixels within ``width_px`` (Chebyshev, native pixels) of any segment boundary."""
    if width_px <= 0:
        return np.zeros(semantic.shape, dtype=bool)
    seg = _segment_map(semantic, instance)
    boundary = np.zeros(seg.shape, dtype=bool)
    boundary[:, 1:] |= seg[:, 1:] != seg[:, :-1]
    boundary[:, :-1] |= seg[:, 1:] != seg[:, :-1]
    boundary[1:, :] |= seg[1:, :] != seg[:-1, :]
    boundary[:-1, :] |= seg[1:, :] != seg[:-1, :]
    out = boundary.copy()
    for _ in range(width_px - 1):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        grown[1:, 1:] |= out[:-1, :-1]
        grown[:-1, :-1] |= out[1:, 1:]
        grown[1:, :-1] |= out[:-1, 1:]
        grown[:-1, 1:] |= out[1:, :-1]
        out = grown
    return out


class PanopticQualityAccumulator:
    """Streaming PQ/SQ/RQ per class over many tiles (O(1) memory)."""

    def __init__(self) -> None:
        self.tp = np.zeros(NUM_CLASSES, dtype=np.int64)
        self.fp = np.zeros(NUM_CLASSES, dtype=np.int64)
        self.fn = np.zeros(NUM_CLASSES, dtype=np.int64)
        self.iou_sum = np.zeros(NUM_CLASSES, dtype=np.float64)
        self.pixel = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        self.tiles = 0

    def update(self, match: TileMatch) -> None:
        self.tp += match.pq_tp
        self.fp += match.pq_fp
        self.fn += match.pq_fn
        self.iou_sum += match.pq_iou_sum
        self.pixel += match.pixel
        self.tiles += 1

    def compute(self) -> dict[str, float]:
        """``pq/sq/rq/<class>``, ``pq/things`` (mean over road + intersection), ``pq/all``, and pixel IoUs."""
        out: dict[str, float] = {"tiles": float(self.tiles)}
        pqs = []
        for c, name in enumerate(CLASS_NAMES):
            denom = self.tp[c] + 0.5 * self.fp[c] + 0.5 * self.fn[c]
            pq = self.iou_sum[c] / denom if denom else float("nan")
            sq = self.iou_sum[c] / self.tp[c] if self.tp[c] else float("nan")
            rq = self.tp[c] / denom if denom else float("nan")
            out[f"pq/{name}"], out[f"sq/{name}"], out[f"rq/{name}"] = float(pq), float(sq), float(rq)
            pqs.append(pq)
        things = [pqs[c] for c in THING_CLASSES if not np.isnan(pqs[c])]
        out["pq/things"] = float(np.mean(things)) if things else float("nan")
        valid = [v for v in pqs if not np.isnan(v)]
        out["pq/all"] = float(np.mean(valid)) if valid else float("nan")
        for c, name in enumerate(CLASS_NAMES):
            tp = self.pixel[c, c]
            union = self.pixel[c, :].sum() + self.pixel[:, c].sum() - tp
            out[f"iou/{name}"] = float(tp / union) if union else float("nan")
        ious = [out[f"iou/{n}"] for n in CLASS_NAMES if not np.isnan(out[f"iou/{n}"])]
        out["miou"] = float(np.mean(ious)) if ious else float("nan")
        return out
