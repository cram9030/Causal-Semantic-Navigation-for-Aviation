"""Settings of the slice causal model: how it is solved, and its mechanisms' parameters.

Read from ``params.yaml`` ``causal_model.solver`` and ``causal_model.mechanisms``
(`docs/phase3_n4_design.md` §4). Unknown keys are refused, so a misspelt
setting cannot silently fall back to a default.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

#: The hidden occlusion states of a CSJ row, in the order every table uses.
OCCLUSION_STATES = ("clear", "partial", "hidden")
#: What the segmenter shows of a row in view: a clean detection along it, along part of it, or none.
OUTCOMES = ("whole", "stretch", "none")


def _checked(cls, raw: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = dict(raw or {})
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return raw


@dataclass(frozen=True)
class CleanRule:
    """When a road detection may set position. Everything else is a piece.

    ``min_length_widths`` is visible length over measured width;
    ``max_width_iqr`` the spread of the measured widths over their median;
    ``max_width_error`` ``|measured / FOCWIDTH - 1|`` against the CSJ row being
    tested, so one detection can be clean for one row and not for another.
    """

    min_length_widths: float = 1.5
    min_width_samples: int = 5
    max_width_iqr: float = 0.25
    reject_poor_fit: bool = True
    max_width_error: float = 0.25


@dataclass(frozen=True)
class SolverConfig:
    """How the slice model is solved.

    ``mode``:

    * ``joint`` - one inference. Every set of CSJ IDs is scored with one shared
      true position, so the roads constrain each other, and the winning set's
      position is the state.
    * ``two_stage`` - N4 matches detections to the manifest, judging each
      detection's position against the prediction on its own, and commits to
      the best set; N5 then solves the factor graph for position from it.

    ``occluded_roads``: ``support`` (pieces affect the IDs, never the
    position), ``ignore`` (pieces are dropped) or ``localize`` (pieces are
    treated like clean detections).

    ``gate_probability`` is the plan's ``P_G``; ``beam_width`` the partial sets
    kept while searching and ``max_hypotheses`` the complete sets scored in full.
    """

    mode: str = "joint"
    occluded_roads: str = "support"
    clean: CleanRule = CleanRule()
    gate_probability: float = 0.997
    beam_width: int = 100
    max_hypotheses: int = 30

    def __post_init__(self) -> None:
        if self.mode not in ("joint", "two_stage"):
            raise ValueError(f"solver mode must be 'joint' or 'two_stage', got {self.mode!r}")
        if self.occluded_roads not in ("support", "ignore", "localize"):
            raise ValueError(f"occluded_roads must be 'support', 'ignore' or 'localize', got {self.occluded_roads!r}")
        if not 0.0 < self.gate_probability < 1.0:
            raise ValueError("gate_probability must be in (0, 1)")
        if self.max_hypotheses < 1 or self.beam_width < self.max_hypotheses:
            raise ValueError("need beam_width >= max_hypotheses >= 1")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> SolverConfig:
        """From ``params.yaml`` ``causal_model.solver``."""
        raw = _checked(cls, raw)
        if "clean" in raw:
            raw["clean"] = CleanRule(**_checked(CleanRule, raw["clean"]))
        return cls(**raw)


def _default_occlusion_prior() -> dict[str, float]:
    return {"clear": 0.6, "partial": 0.25, "hidden": 0.15}


def _default_outcomes() -> dict[str, tuple[float, float, float]]:
    return {"clear": (0.90, 0.07, 0.03), "partial": (0.10, 0.45, 0.45), "hidden": (0.01, 0.01, 0.98)}


def _default_piece_rate() -> dict[str, float]:
    return {"clear": 0.1, "partial": 1.5, "hidden": 0.05}


@dataclass(frozen=True)
class Mechanisms:
    """Parameters of the slice model's mechanisms. **Not fitted yet**: provisional until the fitting step.

    Occlusion is a hidden state of every CSJ row in view: ``occlusion_prior``
    is P(state), ``outcomes`` P(`OUTCOMES` | state), ``piece_rate`` the mean
    number of pieces a row in that state breaks into. The 3 % of ``clear`` rows
    with outcome ``none`` is label noise: a visible road the network missed.

    ``localization_sigma_m`` is a detection's offset noise across the road and
    ``bearing_sigma_deg`` its bearing noise; ``piece_sigma_m`` the same for a
    piece's centroid; ``center_sigma_m`` a junction centre's per axis.
    ``width_rel_sigma`` is relative width noise; an unmatched detection's width
    is spread evenly over ``width_range_m``. ``legs_exact`` is
    P(leg count right); a junction in view is detected with
    ``junction_detect``. False positives per square meter of footprint:
    ``fp_road_per_m2``, ``fp_junction_per_m2``. ``topology_penalty`` is the
    plan's ε_T. A row counts as in view from ``min_visible_m`` of visible
    centerline, and as seen whole from ``whole_coverage`` of it.
    ``end_tolerance_m`` is how far a detection may run past a row's end.
    """

    occlusion_prior: dict[str, float] = field(default_factory=_default_occlusion_prior)
    outcomes: dict[str, tuple[float, float, float]] = field(default_factory=_default_outcomes)
    piece_rate: dict[str, float] = field(default_factory=_default_piece_rate)
    localization_sigma_m: float = 1.0
    bearing_sigma_deg: float = 2.0
    piece_sigma_m: float = 3.0
    center_sigma_m: float = 1.5
    width_rel_sigma: float = 0.08
    width_range_m: tuple[float, float] = (3.0, 33.0)
    legs_exact: float = 0.8
    junction_detect: float = 0.6
    fp_road_per_m2: float = 5e-5
    fp_junction_per_m2: float = 1e-5
    topology_penalty: float = 0.05
    min_visible_m: float = 10.0
    whole_coverage: float = 0.8
    end_tolerance_m: float = 6.0

    def __post_init__(self) -> None:
        for name in ("occlusion_prior", "outcomes", "piece_rate"):
            if set(getattr(self, name)) != set(OCCLUSION_STATES):
                raise ValueError(f"{name} needs exactly the states {OCCLUSION_STATES}")
        if not math.isclose(sum(self.occlusion_prior.values()), 1.0, abs_tol=1e-9):
            raise ValueError("occlusion_prior must sum to 1")
        for state, row in self.outcomes.items():
            if len(row) != len(OUTCOMES) or min(row) <= 0.0 or not math.isclose(sum(row), 1.0, abs_tol=1e-9):
                raise ValueError(f"outcomes[{state!r}] must be {len(OUTCOMES)} positive probabilities summing to 1")
        if min(self.piece_rate.values()) <= 0.0:
            raise ValueError("piece_rate values must be > 0")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> Mechanisms:
        """From ``params.yaml`` ``causal_model.mechanisms``."""
        raw = _checked(cls, raw)
        if "outcomes" in raw:
            raw["outcomes"] = {k: tuple(v) for k, v in raw["outcomes"].items()}
        if "width_range_m" in raw:
            raw["width_range_m"] = tuple(raw["width_range_m"])
        return cls(**raw)
