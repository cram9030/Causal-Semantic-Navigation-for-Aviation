"""What the slice solver answers: every set of CSJ IDs it considered, and the hidden states behind them.

`csnav.causal_model.association.solve_slice` makes these; the filter loop, the
trace and the scoring read them. No truth, no solving here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from csnav.causal_model.localization import StateBelief
from csnav.causal_model.streets import StreetBelief


@dataclass(frozen=True)
class Hypothesis:
    """One complete set of CSJ IDs and its posterior ``probability``.

    ``roads``: detection id -> the CSJ rows it shows. ``junctions``: detection
    id -> index into ``Candidates.intersections``. Detections absent from both
    are pieces or false positives. ``belief`` is the state given this set.
    ``terms`` are named natural-log terms that sum to ``log_weight``.
    ``occlusion`` is P(state | this set) per row, `ROW_STATES` order,
    ``occlusion_alone`` the same without what the rest of its street says, and
    ``row_joint`` P(street's state, row's state) whether or not in view.
    ``junction_occlusion`` is P(state), `OCCLUSION_STATES` order, per candidate intersection; ``whole`` is P(its disc
    was seen whole) per matched junction detection.

    ``pieces``: unmatched road detection -> P(it is a piece of the row) per CSJ
    row; what is missing to 1 is P(false positive). ``support``: detection that
    is not clean -> ``ln p(detection | everything else, this set)``. Between two
    sets, the difference is what that one detection says about them.
    """

    roads: dict[int, tuple[str, ...]]
    junctions: dict[int, int]
    probability: float
    log_weight: float
    belief: StateBelief
    terms: dict[str, float]
    occlusion: np.ndarray = field(repr=False)
    occlusion_alone: np.ndarray = field(repr=False)
    row_joint: np.ndarray = field(repr=False)
    in_view: np.ndarray = field(repr=False)
    junction_occlusion: np.ndarray = field(repr=False)
    junction_in_view: np.ndarray = field(repr=False)
    whole: dict[int, float]
    pieces: dict[int, dict[str, float]]
    support: dict[int, float]


@dataclass(frozen=True)
class RowOcclusion:
    """The hidden state of a CSJ row or an intersection: P(each state) if in view, and P(in view).

    ``absent``: the row is not there as mapped. Always 0 for an intersection.
    """

    clear: float
    partial: float
    hidden: float
    in_view: float
    absent: float = 0.0


@dataclass(frozen=True)
class SliceSolution:
    """The solved slice.

    ``hypotheses`` are sorted, most probable first, and their probabilities sum
    to 1. ``occlusion`` has every candidate row and ``junction_occlusion`` every
    candidate intersection, in their order; ``occlusion_alone`` is ``occlusion``
    without what the other rows of the same street say. ``streets`` is what is
    known about the streets and rows after this frame, for the next slice. ``pieces`` are the detections the
    best set left unmatched, ``unlocated`` those with no centerline, which
    carry no evidence.
    """

    mode: str
    hypotheses: tuple[Hypothesis, ...]
    occlusion: dict[str, RowOcclusion]
    occlusion_alone: dict[str, RowOcclusion]
    streets: StreetBelief
    junction_occlusion: tuple[RowOcclusion, ...]
    pieces: tuple[int, ...]
    unlocated: tuple[int, ...]

    @property
    def best(self) -> Hypothesis:
        """The most probable set of IDs; its ``belief`` is x̂(t|t), its ``probability`` the P_CA."""
        return self.hypotheses[0]

    @property
    def state(self) -> StateBelief:
        """The updated state."""
        return self.best.belief

    def match_probability(self, weights: Sequence[float] | None = None) -> dict[str, float]:
        """CSJ row -> P(some clean detection shows it), over every set of IDs; a row in none of them is left out.

        ``weights`` replaces the hypotheses' probabilities, as `without` gives them.
        """
        out: dict[str, float] = {}
        for h, w in zip(self.hypotheses, [h.probability for h in self.hypotheses] if weights is None else weights, strict=True):
            for row in {row for rows in h.roads.values() for row in rows}:
                out[row] = out.get(row, 0.0) + float(w)
        return out

    def row_probability(self, instance_id: int) -> dict[str, float]:
        """P(road detection ``instance_id`` shows the CSJ row), over every set of IDs, as a match or as a piece.

        A detection matched to several touching rows shows all of them, so the
        values can sum to more than 1. A detection with no centerline has none.
        """
        out: dict[str, float] = {}
        for h in self.hypotheses:
            shown = dict.fromkeys(h.roads[instance_id], 1.0) if instance_id in h.roads else h.pieces.get(instance_id, {})
            for row, p in shown.items():
                out[row] = out.get(row, 0.0) + h.probability * p
        return out

    def false_probability(self, instance_id: int) -> float:
        """P(road detection ``instance_id`` is a false positive), over every set of IDs."""
        return float(sum(h.probability * (1.0 - sum(h.pieces[instance_id].values())) for h in self.hypotheses if instance_id in h.pieces))

    def without(self, detections: Sequence[int] | None = None) -> np.ndarray:
        """The hypotheses' probabilities had these unclean ``detections`` not been made (``None``: all of them together).

        One id is exact given the sets of IDs in ``hypotheses``. For several,
        their supports are added, which ignores that they may explain each other.
        """
        if detections is None:
            log_w = np.array([h.log_weight - h.terms["partial detections"] for h in self.hypotheses])
        else:
            log_w = np.array([h.log_weight - sum(h.support.get(d, 0.0) for d in detections) for h in self.hypotheses])
        w = np.exp(log_w - log_w.max())
        return w / w.sum()
