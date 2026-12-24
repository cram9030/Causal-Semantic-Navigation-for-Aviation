"""Segmentation sources for simulated frames (Phase 3 plan §7.4).

Every source turns a rendered frame into a panoptic segmentation in camera
pixels and records, for each predicted instance, which *true* instance of
the ideal label (`CameraFrameLabel`) it came from (0 = false positive):

* `OracleSource` - the ideal label itself (perfect segmentation).
* `NoisyOracleSource` - the ideal label put through instance-level detection
  noise: miss / class swap per true instance and Poisson false positives per
  km^2 of footprint (Phase 2's `DetectionKernel`s, or fixed rates), plus
  per-road width noise as whole-pixel erosion/dilation of the mask. Fast and
  needs no model, so the N4 mechanisms can be fitted and tested before real
  imagery frames exist.
* `OccludedSource` - any of the others with round tree crowns cut out of some
  roads; what is left of a road becomes several instances.
* `Mask2FormerSource` - the fine-tuned checkpoint on the rendered imagery
  frame; identities come from IoU matching against the ideal label. Imports
  torch only when constructed.

Pixel conventions match `csnav.sim.frames`; widths are in pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy import ndimage

from csnav.data.ground_truth.labels import PanopticClass
from csnav.segmentation.features import match_instances
from csnav.segmentation.noise_priors import DetectionParameters, NoisePriors
from csnav.sim.frames import CameraFrameLabel

CLASS_IDS = {"road": int(PanopticClass.ROAD), "intersection": int(PanopticClass.INTERSECTION)}
CLASS_NAMES = {v: k for k, v in CLASS_IDS.items()}
_EIGHT = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class Segmentation:
    """A panoptic segmentation of one frame plus its provenance.

    ``semantic``/``instance`` are ``uint32 (rows, cols)``; ``scores`` maps
    predicted instance id to confidence; ``true_instance`` maps predicted
    instance id to the ideal label's instance id it depicts (0 = false
    positive). Missed true instances simply have no predicted id.
    """

    semantic: np.ndarray
    instance: np.ndarray
    scores: dict[int, float]
    true_instance: dict[int, int]
    source: str


class SegmentationSource(Protocol):
    def segment(self, label: CameraFrameLabel, image: np.ndarray | None = None) -> Segmentation: ...


class OracleSource:
    """Perfect segmentation: the ideal label, every instance scored 1.0."""

    name = "oracle"

    def segment(self, label: CameraFrameLabel, image: np.ndarray | None = None) -> Segmentation:
        ids = sorted(set(np.unique(label.instance).tolist()) - {0})
        return Segmentation(label.semantic.copy(), label.instance.copy(), {i: 1.0 for i in ids},
                            {i: i for i in ids}, self.name)  # fmt: skip


class _Kernel(Protocol):
    def parameters(self, rng: np.random.Generator) -> DetectionParameters: ...


@dataclass(frozen=True)
class FixedKernel:
    """A detection kernel with fixed rates (no posterior), same interface as `DetectionKernel`.

    ``p_detect`` and ``p_swap`` are probabilities; ``fp_rate_per_km2`` is false
    positives of this class per km^2 of ground footprint.
    """

    own_class: str
    p_detect: float
    p_swap: float = 0.0
    fp_rate_per_km2: float = 0.0

    def parameters(self, rng: np.random.Generator) -> DetectionParameters:
        other = "intersection" if self.own_class == "road" else "road"
        return DetectionParameters(self.p_detect, {self.own_class: 1.0 - self.p_swap, other: self.p_swap},
                                   self.fp_rate_per_km2)  # fmt: skip


@dataclass
class NoisyOracleSource:
    """Ideal label + instance-level detection noise + width noise (see module docstring).

    ``kernels`` maps ``"road"``/``"intersection"`` to a kernel. Width noise:
    each detected road's mask is dilated (positive) or eroded (negative) by
    ``round(N(width_bias_px / 2, width_sigma_px / 2))`` pixels per side, so the
    full-width error has mean ``width_bias_px`` and standard deviation
    ``width_sigma_px``. A false-positive road is a ribbon ``fp_width_px`` wide
    and ``fp_length_px`` long at a random pose; a false-positive intersection
    a disc of radius ``fp_radius_px``. Scores are ``tp_score`` / ``fp_score``.
    """

    kernels: dict[str, _Kernel]
    width_sigma_px: float = 1.0
    width_bias_px: float = 0.0
    fp_width_px: tuple[float, float] = (8.0, 30.0)
    fp_length_px: tuple[float, float] = (60.0, 300.0)
    fp_radius_px: tuple[float, float] = (8.0, 25.0)
    tp_score: float = 0.9
    fp_score: float = 0.6
    seed: int = 0
    name: str = "noisy_oracle"
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        missing = set(CLASS_IDS) - set(self.kernels)
        if missing:
            raise ValueError(f"kernels missing for classes {sorted(missing)}")
        self._rng = np.random.default_rng(self.seed)

    @classmethod
    def from_noise_priors(
        cls, priors: NoisePriors, stratum: str | None = None, propagate_uncertainty: bool = True, **kw
    ) -> NoisyOracleSource:
        """Kernels from Phase 2's ``noise_priors.json`` (instance-level, native-GSD-tagged; see its caveats)."""
        kernels = {n: priors.kernel(n, stratum, propagate_uncertainty) for n in CLASS_IDS}
        return cls(kernels=kernels, **kw)

    def segment(self, label: CameraFrameLabel, image: np.ndarray | None = None) -> Segmentation:
        rng = self._rng
        rows, cols = label.semantic.shape
        semantic = np.zeros_like(label.semantic)
        instance = np.zeros_like(label.instance)
        scores: dict[int, float] = {}
        truth: dict[int, int] = {}
        params = {n: k.parameters(rng) for n, k in self.kernels.items()}
        slices = ndimage.find_objects(label.instance.astype(np.int64))
        for tid, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            true_cls = CLASS_NAMES.get(int(np.bincount(label.semantic[sl][label.instance[sl] == tid]).argmax()))
            if true_cls is None:
                continue
            p = params[true_cls]
            if rng.random() >= p.p_detect:
                continue  # missed
            names = list(p.class_probs)
            pred_cls = names[int(rng.choice(len(names), p=np.asarray([p.class_probs[n] for n in names])))]
            mask = label.instance == tid
            if true_cls == "road" and pred_cls == "road" and self.width_sigma_px + abs(self.width_bias_px) > 0:
                k = round(float(rng.normal(self.width_bias_px / 2.0, self.width_sigma_px / 2.0)))
                if k > 0:
                    grown = ndimage.binary_dilation(mask, _EIGHT, iterations=k)
                    mask = mask | (grown & (label.instance == 0))  # never grow over another instance
                elif k < 0:
                    mask = ndimage.binary_erosion(mask, _EIGHT, iterations=-k, border_value=1)
            free = mask & (instance == 0)
            if not free.any():
                continue
            semantic[free] = CLASS_IDS[pred_cls]
            instance[free] = tid
            scores[tid] = self.tp_score
            truth[tid] = tid

        next_id = int(label.instance.max()) + 1
        area_km2 = label.view.footprint_enu.area / 1e6
        for cls_name, p in params.items():
            for _ in range(int(rng.poisson(p.fp_rate_per_km2 * area_km2))):
                blob = self._fp_mask(cls_name, rows, cols) & (instance == 0)
                if not blob.any():
                    continue
                semantic[blob] = CLASS_IDS[cls_name]
                instance[blob] = next_id
                scores[next_id] = self.fp_score
                truth[next_id] = 0
                next_id += 1
        return Segmentation(semantic, instance, scores, truth, self.name)

    def _fp_mask(self, cls_name: str, rows: int, cols: int) -> np.ndarray:
        from skimage.draw import disk, polygon

        rng = self._rng
        out = np.zeros((rows, cols), dtype=bool)
        cu, cv = rng.uniform(0, cols), rng.uniform(0, rows)
        if cls_name == "intersection":
            rr, cc = disk((cv, cu), rng.uniform(*self.fp_radius_px), shape=out.shape)
        else:
            ang = rng.uniform(0, math.pi)
            d = np.array([math.cos(ang), math.sin(ang)])
            n = np.array([-d[1], d[0]]) * rng.uniform(*self.fp_width_px) / 2.0
            half = d * rng.uniform(*self.fp_length_px) / 2.0
            c = np.array([cu, cv])
            corners = np.array([c - half + n, c + half + n, c + half - n, c - half - n])
            rr, cc = polygon(corners[:, 1], corners[:, 0], out.shape)
        out[rr, cc] = True
        return out


class OccludedSource:
    """``inner``'s segmentation with tree crowns over some roads.

    Each road instance is hit with probability ``broken_share``; it then loses
    ``crowns`` discs of ``crown_radius_px`` pixels centred on its own surface.
    Its separated remains get their own instance ids and keep its true identity.
    """

    def __init__(self, inner: SegmentationSource, broken_share: float, crowns: int, crown_radius_px: float, seed: int = 0) -> None:
        if not 0.0 <= broken_share <= 1.0 or crowns < 0 or crown_radius_px <= 0:
            raise ValueError("need 0 <= broken_share <= 1, crowns >= 0 and crown_radius_px > 0")
        self.inner, self.broken_share, self.crowns, self.crown_radius_px = inner, broken_share, crowns, crown_radius_px
        self.name = f"{inner.name}+occlusion"
        self._rng = np.random.default_rng(seed)

    def segment(self, label: CameraFrameLabel, image: np.ndarray | None = None) -> Segmentation:
        seg, rng = self.inner.segment(label, image), self._rng
        semantic, instance = seg.semantic.copy(), seg.instance.copy()
        scores, truth = dict(seg.scores), dict(seg.true_instance)
        next_id = int(instance.max()) + 1
        rr, cc = np.indices(instance.shape)
        for i in sorted(set(np.unique(instance[semantic == CLASS_IDS["road"]]).tolist()) - {0}):
            if rng.random() >= self.broken_share:
                continue
            rows, cols = np.nonzero(instance == i)
            for q in rng.integers(len(rows), size=self.crowns):
                crown = (rr - rows[q]) ** 2 + (cc - cols[q]) ** 2 < self.crown_radius_px**2
                hidden = crown & (instance == i)
                semantic[hidden] = instance[hidden] = 0
            blobs, count = ndimage.label(instance == i)
            for k in range(2, count + 1):
                instance[blobs == k] = next_id
                scores[next_id], truth[next_id] = scores[i], truth[i]
                next_id += 1
            if not count:
                del scores[i], truth[i]
        return Segmentation(semantic, instance, scores, truth, self.name)


class Mask2FormerSource:
    """The fine-tuned Mask2Former on the rendered imagery frame (torch imported on construction).

    ``eval_cfg`` is `csnav.segmentation.config.EvalConfig` (thresholds and
    the IoU used to attach each prediction to a true instance).
    """

    name = "mask2former"

    def __init__(self, checkpoint: str, eval_cfg, device: str | None = None) -> None:
        from csnav.segmentation.model import Mask2FormerModel

        self.model, _ = Mask2FormerModel.load(checkpoint, device=device)
        self.eval_cfg = eval_cfg

    def segment(self, label: CameraFrameLabel, image: np.ndarray | None = None) -> Segmentation:
        if image is None:
            raise ValueError("Mask2FormerSource needs the rendered imagery frame")
        cfg = self.eval_cfg
        (pred,) = self.model.infer([image], cfg.score_thresh, cfg.mask_thresh, cfg.overlap_thresh)
        matches = match_instances(label.instance, pred.instance, max(cfg.iou_thresh, 0.5))
        ids = sorted(set(np.unique(pred.instance).tolist()) - {0})
        truth = {i: matches[i][0] if i in matches else 0 for i in ids}
        return Segmentation(pred.semantic.astype(np.uint32), pred.instance.astype(np.uint32), dict(pred.scores),
                            truth, self.name)  # fmt: skip
