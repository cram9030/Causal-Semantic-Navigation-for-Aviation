"""`NoisePriors`: the exogenous measurement-noise distributions Phase 3's GCM mechanisms consume.

Integration plan §3.4/§3.5: the slice DAG's "Mask2Former match" node turns
detections into a likelihood over candidate states. Its exogenous noise - how
the detector errs - is learned here from held-out data and stored as
**posterior distributions with their counts** (not bare point estimates), so
uncertainty about the noise itself can be carried into integrity risk:

* ``p_detect``   - Beta(1 + detected, 1 + missed): P(a true instance is found).
* ``class_given_detected`` - Dirichlet(1 + counts) over predicted thing classes,
  for a detected true instance (road <-> intersection swaps).
* ``fp_rate``    - Gamma(0.5 + count, area_km2) (Jeffreys prior): false-positive
  instances per km^2 of ground.
* ``iou`` / score histograms - empirical, for localisation quality and calibration.

Scope and caveats recorded *in* the file (``caveats`` field) so they travel with it:

* Ground truth is CSJ centerlines buffered by recorded/default widths, paired
  with *current* streets for every vintage - these are rates of disagreement
  with CSJ-derived labels, not true perception error.
* ``stratum`` (default ``native_6cm``) is the image scale the model was evaluated
  at. Native-tile priors do not describe a camera at flight altitude; the
  mosaic/GSD follow-up adds altitude-band strata without a schema change.

`NoisePriors.kernel` returns a `DetectionKernel`, the sampler a GCM stochastic
mechanism wraps (DoWhy-GCM:
https://www.pywhy.org/dowhy/main/user_guide/modeling_gcm/index.html).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from csnav.segmentation.confusion_matrix import IOU_BINS, MISSED, Counts
from csnav.segmentation.metrics import CLASS_NAMES, THING_CLASSES

SCHEMA_VERSION = 1

THING_NAMES = tuple(CLASS_NAMES[c] for c in THING_CLASSES)

DEFAULT_CAVEATS = (
    "Rates measure disagreement with CSJ-derived proxy labels (centerline x width buffers, current streets "
    "for every vintage), not true perception error.",
    "Native-tile scale only: not valid for a flight-altitude camera until altitude/GSD strata are added.",
)


@dataclass(frozen=True)
class ClassNoisePrior:
    """Posterior noise parameters for one true thing class. Counts are instances; area is km^2."""

    class_name: str
    detected: int
    missed: int
    detected_as: dict[str, int]  # predicted thing class -> count, for detected true instances
    false_positives: int  # unmatched predictions *of this class*
    area_km2: float
    iou_hist: tuple[int, ...]
    score_tp_hist: tuple[int, ...]
    score_fp_hist: tuple[int, ...]

    @classmethod
    def from_counts(cls, class_name: str, counts: Counts) -> "ClassNoisePrior":
        c = CLASS_NAMES.index(class_name)
        if c not in THING_CLASSES:
            raise ValueError(f"noise priors are defined for thing classes {THING_NAMES}, not {class_name!r}")
        return cls(
            class_name=class_name,
            detected=int(counts.outcome[c, :MISSED].sum()),
            missed=int(counts.outcome[c, MISSED]),
            detected_as={CLASS_NAMES[p]: int(counts.outcome[c, p]) for p in THING_CLASSES},
            false_positives=int(counts.false_positives[c]),
            area_km2=float(counts.area_m2 / 1e6),
            iou_hist=tuple(int(v) for v in counts.iou_hist[c]),
            score_tp_hist=tuple(int(v) for v in counts.score_tp_hist[c]),
            score_fp_hist=tuple(int(v) for v in counts.score_fp_hist[c]),
        )

    # ---- posterior parameters -----------------------------------------------------

    @property
    def p_detect_beta(self) -> tuple[float, float]:
        return 1.0 + self.detected, 1.0 + self.missed

    @property
    def class_dirichlet(self) -> dict[str, float]:
        return {name: 1.0 + n for name, n in self.detected_as.items()}

    @property
    def fp_rate_gamma(self) -> tuple[float, float]:
        """``(shape, rate)``; rate in km^2, so the mean is FPs per km^2."""
        return 0.5 + self.false_positives, max(self.area_km2, 1e-12)

    @property
    def p_detect_mean(self) -> float:
        a, b = self.p_detect_beta
        return a / (a + b)

    @property
    def class_probs_mean(self) -> dict[str, float]:
        alpha = self.class_dirichlet
        total = sum(alpha.values())
        return {k: v / total for k, v in alpha.items()}

    @property
    def fp_rate_mean(self) -> float:
        shape, rate = self.fp_rate_gamma
        return shape / rate

    def iou_distribution(self) -> tuple[np.ndarray, np.ndarray]:
        """``(bin_centres, probabilities)`` of matched-instance IoU."""
        hist = np.asarray(self.iou_hist, dtype=float)
        centres = (np.arange(IOU_BINS) + 0.5) / IOU_BINS
        total = hist.sum()
        return centres, (hist / total if total else hist)

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "detected": self.detected,
            "missed": self.missed,
            "detected_as": dict(self.detected_as),
            "false_positives": self.false_positives,
            "area_km2": self.area_km2,
            "iou_hist": list(self.iou_hist),
            "score_tp_hist": list(self.score_tp_hist),
            "score_fp_hist": list(self.score_fp_hist),
            "summary": {
                "p_detect_beta": list(self.p_detect_beta),
                "p_detect_mean": self.p_detect_mean,
                "class_dirichlet": self.class_dirichlet,
                "class_probs_mean": self.class_probs_mean,
                "fp_rate_gamma_shape_rate_km2": list(self.fp_rate_gamma),
                "fp_rate_mean_per_km2": self.fp_rate_mean,
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ClassNoisePrior":
        return cls(
            class_name=raw["class_name"],
            detected=int(raw["detected"]),
            missed=int(raw["missed"]),
            detected_as={k: int(v) for k, v in raw["detected_as"].items()},
            false_positives=int(raw["false_positives"]),
            area_km2=float(raw["area_km2"]),
            iou_hist=tuple(raw["iou_hist"]),
            score_tp_hist=tuple(raw["score_tp_hist"]),
            score_fp_hist=tuple(raw["score_fp_hist"]),
        )


@dataclass(frozen=True)
class DetectionParameters:
    """One draw of the noise parameters for a class."""

    p_detect: float
    class_probs: dict[str, float]
    fp_rate_per_km2: float


class DetectionKernel:
    """Sampler for one true thing class's detection noise - the object a GCM stochastic mechanism wraps.

    ``propagate_uncertainty=True`` draws fresh parameters from the posteriors
    for every call (epistemic + aleatoric); ``False`` uses posterior means.
    """

    def __init__(self, prior: ClassNoisePrior, propagate_uncertainty: bool = True) -> None:
        self.prior = prior
        self.propagate_uncertainty = propagate_uncertainty
        self._class_names = tuple(prior.detected_as)

    def parameters(self, rng: np.random.Generator) -> DetectionParameters:
        p = self.prior
        if not self.propagate_uncertainty:
            return DetectionParameters(p.p_detect_mean, p.class_probs_mean, p.fp_rate_mean)
        a, b = p.p_detect_beta
        alpha = np.array([p.class_dirichlet[n] for n in self._class_names])
        shape, rate = p.fp_rate_gamma
        return DetectionParameters(
            p_detect=float(rng.beta(a, b)),
            class_probs=dict(zip(self._class_names, rng.dirichlet(alpha).tolist())),
            fp_rate_per_km2=float(rng.gamma(shape, 1.0 / rate)),
        )

    def observe_instance(self, rng: np.random.Generator, params: DetectionParameters | None = None) -> str | None:
        """Predicted class for one true instance, or ``None`` if missed."""
        params = params or self.parameters(rng)
        if rng.random() >= params.p_detect:
            return None
        names = list(params.class_probs)
        return names[int(rng.choice(len(names), p=np.asarray([params.class_probs[n] for n in names])))]

    def sample(self, rng: np.random.Generator, n_true: int, area_km2: float) -> dict[str, int]:
        """Counts for ``n_true`` true instances in ``area_km2`` of ground: per predicted class, missed, and FPs."""
        params = self.parameters(rng)
        detected = rng.binomial(n_true, params.p_detect)
        names = list(params.class_probs)
        split = rng.multinomial(detected, [params.class_probs[n] for n in names])
        out = {f"detected_as/{n}": int(k) for n, k in zip(names, split)}
        out["missed"] = int(n_true - detected)
        out["false_positives"] = int(rng.poisson(params.fp_rate_per_km2 * area_km2))
        return out


@dataclass
class NoisePriors:
    """Schema-versioned collection of `ClassNoisePrior`s by evaluation stratum, with provenance and CIs.

    ``strata`` keys are evaluation strata (``holdout_strict/pooled``,
    ``holdout_strict/2026``, ...); ``default_stratum`` is the one `kernel`
    uses when none is named. ``ci`` holds spatial block-bootstrap intervals,
    keyed the same way.
    """

    scale_stratum: str
    gsd_m: float
    default_stratum: str
    strata: dict[str, dict[str, ClassNoisePrior]]
    ci: dict[str, dict[str, dict[str, list[float]]]] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    caveats: tuple[str, ...] = DEFAULT_CAVEATS

    def kernel(self, class_name: str, stratum: str | None = None, propagate_uncertainty: bool = True) -> DetectionKernel:
        stratum = stratum or self.default_stratum
        if stratum not in self.strata:
            raise KeyError(f"no stratum {stratum!r}; have {sorted(self.strata)}")
        return DetectionKernel(self.strata[stratum][class_name], propagate_uncertainty)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "scale_stratum": self.scale_stratum,
            "gsd_m": self.gsd_m,
            "default_stratum": self.default_stratum,
            "caveats": list(self.caveats),
            "provenance": self.provenance,
            "strata": {s: {c: p.to_dict() for c, p in classes.items()} for s, classes in self.strata.items()},
            "ci": self.ci,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "NoisePriors":
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"noise priors schema {raw.get('schema_version')} != {SCHEMA_VERSION}")
        return cls(
            scale_stratum=raw["scale_stratum"],
            gsd_m=float(raw["gsd_m"]),
            default_stratum=raw["default_stratum"],
            strata={
                s: {c: ClassNoisePrior.from_dict(p) for c, p in classes.items()} for s, classes in raw["strata"].items()
            },
            ci=raw.get("ci", {}),
            provenance=raw.get("provenance", {}),
            caveats=tuple(raw.get("caveats", DEFAULT_CAVEATS)),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NoisePriors":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
