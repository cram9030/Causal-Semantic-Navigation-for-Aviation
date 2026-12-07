"""`ConfusionMatrix`: streaming instance- and pixel-level error counts, kept per spatial block.

UML §7: ``ConfusionMatrix.from_validation(preds, truth)`` and
``.noise_prior(class_name)``. Two levels are counted:

* **Pixel** - a 3x3 true x predicted count matrix. Diagnostic.
* **Instance** - what the slice DAG's match step consumes. Per true thing
  class: how often a true instance was detected *as each predicted class*
  (class swaps included) or missed; per predicted class: how many
  unmatched (false-positive) instances appeared, per unit ground area; the
  IoU distribution of matches; and confidence-score histograms for correct
  matches vs false positives (for calibration).

Every count is a fixed-size array (histograms, not lists of samples), so
accumulation is O(1) memory per tile and O(#blocks) overall. Counts are kept
**per spatial block** because neighbouring tiles are correlated: confidence
intervals come from a block bootstrap (resample blocks, not tiles) - see
`ConfusionMatrix.bootstrap`.

Units: ``area_m2`` is ground area in square metres, computed in a local ENU
frame (`tile_area_m2`); false-positive rates are reported per km^2.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import box

from csnav.geometry.local_frame import LocalFrame
from csnav.geometry.shapes import to_enu
from csnav.segmentation.metrics import CLASS_NAMES, NUM_CLASSES, THING_CLASSES, TileMatch

IOU_BINS = 50  # histogram bins over IoU in [0, 1]
SCORE_BINS = 20  # histogram bins over confidence in [0, 1]
MISSED = NUM_CLASSES  # column index for "not detected" in `outcome`

SCHEMA_VERSION = 1


def tile_area_m2(bounds: tuple[float, float, float, float]) -> float:
    """Ground area (m^2) of a WGS84 ``(min_lon, min_lat, max_lon, max_lat)`` box, via a local ENU frame at its centre."""
    xmin, ymin, xmax, ymax = bounds
    frame = LocalFrame(origin_lat=(ymin + ymax) / 2.0, origin_lon=(xmin + xmax) / 2.0)
    return float(to_enu(box(xmin, ymin, xmax, ymax), frame).area)


def _hist_index(values: float, bins: int) -> int:
    return min(int(values * bins), bins - 1) if values >= 0 else 0


@dataclass
class Counts:
    """Additive error counts for one block (or any union of blocks).

    ``outcome[g, p]``: true instances of class ``g`` matched to a prediction of
    class ``p``; ``outcome[g, MISSED]``: true instances of class ``g`` not detected.
    ``false_positives[p]``: unmatched predicted instances of class ``p``.
    """

    outcome: np.ndarray = field(default_factory=lambda: np.zeros((NUM_CLASSES, NUM_CLASSES + 1), dtype=np.int64))
    false_positives: np.ndarray = field(default_factory=lambda: np.zeros(NUM_CLASSES, dtype=np.int64))
    pixel: np.ndarray = field(default_factory=lambda: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64))
    iou_hist: np.ndarray = field(default_factory=lambda: np.zeros((NUM_CLASSES, IOU_BINS), dtype=np.int64))
    score_tp_hist: np.ndarray = field(default_factory=lambda: np.zeros((NUM_CLASSES, SCORE_BINS), dtype=np.int64))
    score_fp_hist: np.ndarray = field(default_factory=lambda: np.zeros((NUM_CLASSES, SCORE_BINS), dtype=np.int64))
    tiles: int = 0
    area_m2: float = 0.0

    _ARRAYS = ("outcome", "false_positives", "pixel", "iou_hist", "score_tp_hist", "score_fp_hist")

    def add_tile(self, match: TileMatch, area_m2: float) -> None:
        """Fold one tile's `TileMatch` in."""
        for pair in match.pairs:
            self.outcome[pair.gt_class, pair.pred_class] += 1
            self.iou_hist[pair.gt_class, _hist_index(pair.iou, IOU_BINS)] += 1
            if pair.pred_class == pair.gt_class:
                self.score_tp_hist[pair.pred_class, _hist_index(pair.score, SCORE_BINS)] += 1
            else:
                self.score_fp_hist[pair.pred_class, _hist_index(pair.score, SCORE_BINS)] += 1
        for gt_class in match.missed:
            self.outcome[gt_class, MISSED] += 1
        for pred_class, score in match.false_positives:
            self.false_positives[pred_class] += 1
            self.score_fp_hist[pred_class, _hist_index(score, SCORE_BINS)] += 1
        self.pixel += match.pixel
        self.tiles += 1
        self.area_m2 += area_m2

    def __iadd__(self, other: "Counts") -> "Counts":
        for name in self._ARRAYS:
            getattr(self, name).__iadd__(getattr(other, name))
        self.tiles += other.tiles
        self.area_m2 += other.area_m2
        return self

    def copy(self) -> "Counts":
        out = Counts()
        out += self
        return out

    def to_dict(self) -> dict[str, Any]:
        raw: dict[str, Any] = {name: getattr(self, name).tolist() for name in self._ARRAYS}
        raw["tiles"] = self.tiles
        raw["area_m2"] = self.area_m2
        return raw

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Counts":
        out = cls()
        for name in cls._ARRAYS:
            setattr(out, name, np.asarray(raw[name], dtype=np.int64))
        out.tiles = int(raw["tiles"])
        out.area_m2 = float(raw["area_m2"])
        return out

    # ---- derived rates (point estimates) ------------------------------------------

    def p_detect(self, cls: int) -> float:
        n = self.outcome[cls].sum()
        return float(1.0 - self.outcome[cls, MISSED] / n) if n else float("nan")

    def p_correct_class(self, cls: int) -> float:
        detected = self.outcome[cls, :MISSED].sum()
        return float(self.outcome[cls, cls] / detected) if detected else float("nan")

    def fp_rate_per_km2(self, cls: int) -> float:
        return float(self.false_positives[cls] / (self.area_m2 / 1e6)) if self.area_m2 else float("nan")


class ConfusionMatrix:
    """Per-block `Counts` for one evaluation stratum (e.g. ``holdout_strict/pooled``)."""

    def __init__(self, stratum: str = "all") -> None:
        self.stratum = stratum
        self.blocks: dict[str, Counts] = {}

    @staticmethod
    def block_key(block: tuple[int, int] | str) -> str:
        return block if isinstance(block, str) else f"{block[0]}_{block[1]}"

    def update(self, match: TileMatch, block: tuple[int, int] | str, area_m2: float) -> None:
        """Fold one tile in under its spatial block."""
        key = self.block_key(block)
        counts = self.blocks.get(key)
        if counts is None:
            counts = self.blocks[key] = Counts()
        counts.add_tile(match, area_m2)

    @classmethod
    def from_validation(
        cls, tiles: Iterable[tuple[TileMatch, tuple[int, int] | str, float]], stratum: str = "all"
    ) -> "ConfusionMatrix":
        """Build from a (single-pass) iterable of ``(tile_match, block, area_m2)``."""
        out = cls(stratum)
        for match, block, area in tiles:
            out.update(match, block, area)
        return out

    def total(self) -> Counts:
        total = Counts()
        for counts in self.blocks.values():
            total += counts
        return total

    def noise_prior(self, class_name: str):
        """The `ClassNoisePrior` for one thing class (``"road"`` / ``"intersection"``), from all blocks."""
        from csnav.segmentation.noise_priors import ClassNoisePrior

        return ClassNoisePrior.from_counts(class_name, self.total())

    def bootstrap(self, n: int, seed: int = 0, ci: float = 0.9) -> dict[str, dict[str, list[float]]]:
        """Spatial block-bootstrap ``[lo, hi]`` intervals for each thing class's key rates (``[None, None]`` if undefined).

        Resamples whole blocks with replacement ``n`` times. Returns
        ``{class: {"p_detect": [lo, hi], "p_correct_class": [...], "fp_rate_per_km2": [...]}}``.
        """
        keys = sorted(self.blocks)
        out: dict[str, dict[str, list[float]]] = {}
        if not keys or n <= 0:
            return out
        rng = np.random.default_rng(seed)
        stacked = {name: np.stack([getattr(self.blocks[k], name) for k in keys]) for name in ("outcome", "false_positives")}
        areas = np.array([self.blocks[k].area_m2 for k in keys])
        samples = {c: {"p_detect": [], "p_correct_class": [], "fp_rate_per_km2": []} for c in THING_CLASSES}
        for _ in range(n):
            idx = rng.integers(0, len(keys), size=len(keys))
            weights = np.bincount(idx, minlength=len(keys))
            outcome = np.tensordot(weights, stacked["outcome"], axes=1)
            fps = weights @ stacked["false_positives"]
            area = float(weights @ areas)
            for c in THING_CLASSES:
                total = outcome[c].sum()
                detected = outcome[c, :MISSED].sum()
                samples[c]["p_detect"].append(1 - outcome[c, MISSED] / total if total else np.nan)
                samples[c]["p_correct_class"].append(outcome[c, c] / detected if detected else np.nan)
                samples[c]["fp_rate_per_km2"].append(fps[c] / (area / 1e6) if area else np.nan)
        lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
        for c in THING_CLASSES:
            out[CLASS_NAMES[c]] = {}
            for metric, values in samples[c].items():
                arr = np.asarray(values, dtype=float)
                arr = arr[~np.isnan(arr)]
                # ``None`` (JSON null) when the rate is undefined - e.g. no true instances of the class.
                out[CLASS_NAMES[c]][metric] = (
                    [float(np.percentile(arr, lo_q)), float(np.percentile(arr, hi_q))] if arr.size else [None, None]
                )
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "stratum": self.stratum,
            "classes": list(CLASS_NAMES),
            "iou_bins": IOU_BINS,
            "score_bins": SCORE_BINS,
            "blocks": {k: v.to_dict() for k, v in sorted(self.blocks.items())},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ConfusionMatrix":
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"confusion matrix schema {raw.get('schema_version')} != {SCHEMA_VERSION}")
        out = cls(raw["stratum"])
        out.blocks = {k: Counts.from_dict(v) for k, v in raw["blocks"].items()}
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ConfusionMatrix":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
