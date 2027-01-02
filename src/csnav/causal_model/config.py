"""Settings of the slice causal model: how it is solved, and its mechanisms' parameters.

Read from ``params.yaml`` ``causal_model.solver`` and ``causal_model.mechanisms``
(`docs/phase3_n4_design.md` §4). Unknown keys are refused, so a misspelt
setting cannot silently fall back to a default.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

#: The hidden occlusion states of a CSJ row, in the order every table uses.
OCCLUSION_STATES = ("clear", "partial", "hidden")
#: The hidden states of a CSJ row and of a street: occluded that much, or not there as the map says.
ROW_STATES = (*OCCLUSION_STATES, "absent")
#: What the segmenter shows of a row in view: a clean detection along it, along part of it, or none.
OUTCOMES = ("whole", "stretch", "none")
#: What it shows of an intersection in view: the whole disc, a part of it (so its center is off), or nothing.
JUNCTION_OUTCOMES = ("whole", "part", "none")
#: The leg counts a junction detection can report: 1 to this many.
LEG_CHOICES = 5
#: The algorithms of `SolverConfig.mode`.
SOLVER_MODES = ("joint", "two_stage")
#: The choices of `SolverConfig.occluded_roads`.
OCCLUDED_ROADS = ("support", "ignore", "localize")
#: The `Mechanisms` a noise set must give, all of them. The other fields are shared by every set.
NOISE_VALUES = (
    "outcomes", "piece_rate", "localization_sigma_m", "bearing_sigma_deg", "piece_sigma_m", "center_sigma_m",
    "center_part_sigma_m", "width_rel_sigma", "legs_exact", "junction_outcomes", "junction_follows_rows",
    "row_follows_street",
    "fp_road_per_m2", "fp_junction_per_m2",
)  # fmt: skip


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

    def shape_ok(self, length_m: float, width_m: float, width_iqr_m: float, n_width_samples: int, poor_fit: bool) -> bool:
        """The part of the rule that needs only the detection (meters)."""
        return bool(
            n_width_samples >= self.min_width_samples
            and length_m >= self.min_length_widths * width_m
            and width_iqr_m <= self.max_width_iqr * width_m
            and not (self.reject_poor_fit and poor_fit)
        )

    def width_ok(self, relative_error: float) -> bool:
        """The part that compares with a CSJ row: ``measured / FOCWIDTH - 1``, nan for a row without a width."""
        return not math.isfinite(relative_error) or abs(relative_error) <= self.max_width_error


@dataclass(frozen=True)
class SolverConfig:
    """How the slice model is solved.

    ``mode``:

    * ``joint`` - one inference. Every set of CSJ IDs is scored with one shared
      true position, so the roads constrain each other, and the winning set's
      position is the state.
    * ``two_stage`` - N4 matches detections to the manifest, judging each
      detection's position against the prediction on its own, and commits to
      the best set; N5 then solves for position from it.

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
        if self.mode not in SOLVER_MODES:
            raise ValueError(f"solver mode must be one of {SOLVER_MODES}, got {self.mode!r}")
        if self.occluded_roads not in OCCLUDED_ROADS:
            raise ValueError(f"occluded_roads must be one of {OCCLUDED_ROADS}, got {self.occluded_roads!r}")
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


@dataclass(frozen=True)
class OcclusionClass:
    """P(state) for the CSJ rows whose recorded width is below ``below_m`` (meters; ``None``: every wider row)."""

    below_m: float | None
    clear: float
    partial: float
    hidden: float

    def __post_init__(self) -> None:
        if min(self.rates) <= 0.0 or not math.isclose(sum(self.rates), 1.0, abs_tol=1e-9):
            raise ValueError(f"an occlusion_prior class needs positive rates summing to 1, got {self.rates}")

    @property
    def rates(self) -> tuple[float, float, float]:
        """In `OCCLUSION_STATES` order."""
        return self.clear, self.partial, self.hidden


def _default_occlusion_prior() -> tuple[OcclusionClass, ...]:
    return (
        OcclusionClass(12.5, 0.42, 0.57, 0.01),
        OcclusionClass(18.5, 0.41, 0.56, 0.03),
        OcclusionClass(None, 0.73, 0.26, 0.01),
    )


def _default_outcomes() -> dict[str, tuple[float, float, float]]:
    return {"clear": (0.90, 0.07, 0.03), "partial": (0.10, 0.45, 0.45), "hidden": (0.01, 0.01, 0.98)}


def _default_junction_outcomes() -> dict[str, tuple[float, float, float]]:
    return {"clear": (0.60, 0.05, 0.35), "partial": (0.15, 0.35, 0.50), "hidden": (0.01, 0.04, 0.95)}


def _default_piece_rate() -> dict[str, float]:
    return {"clear": 0.1, "partial": 1.5, "hidden": 0.05}


@dataclass(frozen=True)
class Mechanisms:
    """Parameters of the slice model's mechanisms: the shared settings plus one noise set (`load_noise_sets`).

    Occlusion is a hidden state of every CSJ row in view: ``occlusion_prior``
    is P(state) by road width, narrowest class first, from the hand labels
    (`docs/occlusion_labeling.md`, both hold-out vintages pooled);
    ``occlusion_change_per_s`` the probability that a row's state is drawn
    afresh from that prior within one second instead of staying as it was;
    ``outcomes`` P(`OUTCOMES` | state), ``piece_rate`` the mean number of
    pieces a row in that state breaks into. The 3 % of ``clear`` rows with
    outcome ``none`` is label noise: a visible road the network missed.

    A row may also not be there as mapped (state ``absent``, probability
    ``absent_rate`` whatever its width); then nothing is detected of it. The
    rows of one street resemble each other: with probability
    ``row_follows_street`` a row is in the state of its street
    (`csnav.causal_model.streets`), else in one drawn for itself.

    An intersection has the same three states. With probability
    ``junction_follows_rows`` it is covered like one of the rows meeting
    there, else it is clear; a disc that others overlap on the map by more
    than ``state_cutoffs`` (the labels' shares) is at least ``partial`` or
    ``hidden``. ``junction_outcomes`` is P(`JUNCTION_OUTCOMES` | state).

    ``localization_sigma_m`` is a detection's offset noise across the road and
    ``bearing_sigma_deg`` its bearing noise; ``piece_sigma_m`` the same for a
    piece's centroid; ``center_sigma_m`` a whole disc's center per axis and
    ``center_part_sigma_m`` that of a disc seen only in part.
    ``width_rel_sigma`` is relative width noise; an unmatched detection's width
    is spread evenly over ``width_range_m``. ``legs_exact`` is
    P(leg count right). False positives per square meter of footprint:
    ``fp_road_per_m2``, ``fp_junction_per_m2``. ``topology_penalty`` is the
    plan's ε_T. A row counts as in view from ``min_visible_m`` of visible
    centerline, and as seen whole from ``whole_coverage`` of it.
    ``end_tolerance_m`` is how far a detection may run past a row's end.
    """

    occlusion_prior: tuple[OcclusionClass, ...] = field(default_factory=_default_occlusion_prior)
    occlusion_change_per_s: float = 0.1
    absent_rate: float = 0.01
    row_follows_street: float = 0.5
    junction_follows_rows: float = 0.25
    state_cutoffs: tuple[float, float] = (0.15, 0.75)
    outcomes: dict[str, tuple[float, float, float]] = field(default_factory=_default_outcomes)
    junction_outcomes: dict[str, tuple[float, float, float]] = field(default_factory=_default_junction_outcomes)
    piece_rate: dict[str, float] = field(default_factory=_default_piece_rate)
    localization_sigma_m: float = 1.0
    bearing_sigma_deg: float = 2.0
    piece_sigma_m: float = 3.0
    center_sigma_m: float = 1.5
    center_part_sigma_m: float = 5.0
    width_rel_sigma: float = 0.08
    width_range_m: tuple[float, float] = (3.0, 33.0)
    legs_exact: float = 0.8
    fp_road_per_m2: float = 5e-5
    fp_junction_per_m2: float = 1e-5
    topology_penalty: float = 0.05
    min_visible_m: float = 10.0
    whole_coverage: float = 0.8
    end_tolerance_m: float = 6.0

    def __post_init__(self) -> None:
        for name in ("outcomes", "junction_outcomes", "piece_rate"):
            if set(getattr(self, name)) != set(OCCLUSION_STATES):
                raise ValueError(f"{name} needs exactly the states {OCCLUSION_STATES}")
        edges = [c.below_m for c in self.occlusion_prior]
        if not edges or edges[-1] is not None or None in edges[:-1] or sorted(set(edges[:-1])) != edges[:-1]:
            raise ValueError("occlusion_prior needs classes of increasing below_m, the last one null")
        for name in ("outcomes", "junction_outcomes"):
            for state, row in getattr(self, name).items():
                if len(row) != len(OUTCOMES) or min(row) <= 0.0 or not math.isclose(sum(row), 1.0, abs_tol=1e-9):
                    raise ValueError(f"{name}[{state!r}] must be {len(OUTCOMES)} positive probabilities summing to 1")
        for name in ("occlusion_change_per_s", "junction_follows_rows", "row_follows_street", "absent_rate"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} is a probability, got {getattr(self, name)}")
        if not 0.0 < self.state_cutoffs[0] < self.state_cutoffs[1] < 1.0:
            raise ValueError("state_cutoffs must be two increasing shares in (0, 1)")
        if self.center_part_sigma_m < self.center_sigma_m:
            raise ValueError("center_part_sigma_m must be at least center_sigma_m: a disc seen in part is measured worse")
        if min(self.piece_rate.values()) <= 0.0:
            raise ValueError("piece_rate values must be > 0")

    def occlusion_rates(self, width_m: float) -> tuple[float, float, float]:
        """P(state) of a CSJ row of recorded width ``width_m`` (meters), in `OCCLUSION_STATES` order.

        A row without a recorded width (nan) counts as narrow, as the label builder's default width does.
        """
        for c in self.occlusion_prior[:-1]:
            if math.isnan(width_m) or width_m < c.below_m:
                return c.rates
        return self.occlusion_prior[-1].rates

    def row_rates(self, width_m: float) -> tuple[float, ...]:
        """P(state) of a CSJ row of recorded width ``width_m`` (meters) with nothing else known, in `ROW_STATES` order."""
        return (*((1.0 - self.absent_rate) * p for p in self.occlusion_rates(width_m)), self.absent_rate)

    def row_given_street(self, width_m: float) -> np.ndarray:
        """``(4, 4)``: P(state of a row of width ``width_m`` (meters) | state of its street), one line per street state."""
        follow = self.row_follows_street
        return follow * np.eye(len(ROW_STATES)) + (1.0 - follow) * np.array(self.row_rates(width_m))

    def change_probability(self, dt_s: float) -> float:
        """P(a row's occlusion was drawn afresh at least once within ``dt_s`` seconds)."""
        if dt_s < 0.0:
            raise ValueError(f"dt_s must be >= 0 seconds, got {dt_s}")
        return 1.0 - (1.0 - self.occlusion_change_per_s) ** dt_s

    def row_later(self, table: np.ndarray, width_m: float, dt_s: float) -> np.ndarray:
        """``table``, P(row's state | street's state) ``(4, 4)``, ``dt_s`` seconds later.

        The row's occlusion is drawn afresh given its street with `change_probability`
        and otherwise stays, which leaves `row_given_street` unchanged. Whether the row is there does not change.
        """
        change, fresh = self.change_probability(dt_s), self.row_given_street(width_m)[:, :-1]
        there, out = table[:, :-1], table.copy()
        out[:, :-1] = (1.0 - change) * there + change * there.sum(axis=1, keepdims=True) * fresh / fresh.sum(axis=1, keepdims=True)
        return out

    def legs_probability(self, counted: int, mapped: int) -> float:
        """P(a whole disc's leg count is ``counted`` | ``mapped`` legs on the map). Wrong counts are equally likely."""
        return self.legs_exact if counted == mapped else (1.0 - self.legs_exact) / (LEG_CHOICES - 1)

    def junction_table(self) -> np.ndarray:
        """``(3, 3)``: P(`JUNCTION_OUTCOMES` | state), one line per state in `OCCLUSION_STATES` order."""
        return np.array([self.junction_outcomes[o] for o in OCCLUSION_STATES])

    def overlap_state(self, covered_share: float) -> int:
        """The least covered state (index into `OCCLUSION_STATES`) of a disc with ``covered_share`` under other discs."""
        return sum(covered_share >= c for c in self.state_cutoffs)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> Mechanisms:
        """From ``params.yaml`` ``causal_model.mechanisms``."""
        raw = _checked(cls, raw)
        if "occlusion_prior" in raw:
            raw["occlusion_prior"] = tuple(OcclusionClass(**_checked(OcclusionClass, c)) for c in raw["occlusion_prior"])
        for name in {"outcomes", "junction_outcomes"} & set(raw):
            raw[name] = {k: tuple(v) for k, v in raw[name].items()}
        for name in {"width_range_m", "state_cutoffs"} & set(raw):
            raw[name] = tuple(raw[name])
        return cls(**raw)


def load_noise_sets(causal_model: Mapping[str, Any], root: str | Path) -> dict[str, Mechanisms]:
    """The noise sets to run, first one first: name -> `Mechanisms`.

    ``causal_model`` is that block of ``params.yaml``. ``noise_sets.use`` lists
    the names; each set is a mapping of `NOISE_VALUES`, or the path (relative
    to ``root``) of a JSON file with them under ``values``. A set must give
    every noise value and nothing else, so a gap can never be filled silently
    from another set. ``mechanisms`` must give every other one, for the same
    reason.
    """
    sets, shared = dict(causal_model["noise_sets"]), dict(causal_model["mechanisms"])
    if misplaced := sorted(set(shared) & set(NOISE_VALUES)):
        raise ValueError(f"causal_model.mechanisms: {misplaced} belong in causal_model.noise_sets")
    if absent := sorted({f.name for f in fields(Mechanisms)} - set(NOISE_VALUES) - set(shared)):
        raise ValueError(f"causal_model.mechanisms: missing {absent}")
    names = list(sets.pop("use"))
    if not names or len(set(names)) != len(names) or not set(names) <= set(sets):
        raise ValueError(f"noise_sets.use must name some of {sorted(sets)}, each once; got {names}")
    out = {}
    for name in names:
        values = sets[name]
        if isinstance(values, str):
            values = json.loads((Path(root) / values).read_text(encoding="utf-8"))["values"]
        if set(values) != set(NOISE_VALUES):
            missing, extra = sorted(set(NOISE_VALUES) - set(values)), sorted(set(values) - set(NOISE_VALUES))
            raise ValueError(f"noise set {name!r}: missing {missing}, not noise values {extra}")
        out[name] = Mechanisms.from_dict(shared | dict(values))
    return out
