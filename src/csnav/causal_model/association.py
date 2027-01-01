"""Solves the slice causal model: which CSJ rows were seen (N4), which are occluded, and the state (N5).

The formulas are in `docs/phase3_n4_math.md`. The unknowns are Object Presence
(which detection shows which CSJ rows or intersection), one occlusion state per
row in view, and the true position. Evidence about one row reaches others in two
ways: the rows of one street share its state (`csnav.causal_model.streets`), and
an intersection's state follows from those of the rows meeting there.
`solve_slice` returns their posterior (`csnav.causal_model.solution`) in either
`SolverConfig.mode`:

* ``joint``: P(IDs | evidence) with one true position shared by every road;
* ``two_stage``: N4 scores each detection against the prediction on its own
  and commits to the best set; N5 solves position from that set.

Both modes use the same candidates, mechanisms and search, so they differ only
in the algorithm. Every road detection is either matched to a chain of
touching CSJ rows, where it sets position, or left in the pool, where it is a
piece of some row or a false positive and never moves the state. A piece's
probabilities are still worked out and reported (`Hypothesis.pieces`).

The steps: `slice_problem` arranges the evidence, `hypothesis_search` finds the
sets of IDs worth scoring, `hypothesis_score` scores each, and `solve_slice`
turns the scores into probabilities.

Frame: slice ENU, meters. Nothing here knows the truth.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import TypeVar

import numpy as np

from csnav.causal_model.config import (
    OCCLUSION_STATES,
    ROW_STATES,
    Mechanisms,
    SolverConfig,
)
from csnav.causal_model.hypothesis_score import PositionGrid, score
from csnav.causal_model.hypothesis_search import search
from csnav.causal_model.slice_problem import SliceProblem
from csnav.causal_model.solution import RowOcclusion, SliceSolution
from csnav.causal_model.streets import StreetBelief
from csnav.scene_graph.slice_builder import SliceEvidence

_T = TypeVar("_T")


def solve_slice(
    evidence: SliceEvidence, mechanisms: Mechanisms, config: SolverConfig,
    streets: StreetBelief | None = None,
) -> SliceSolution:  # fmt: skip
    """N4 and N5 for one slice (module docstring). ``evidence`` comes from `SliceBuilder.build`.

    ``streets``: what is known about the candidates' streets and rows before
    this frame (`FilterLoop.streets_now`); by default nothing but the priors.
    """
    streets = streets or StreetBelief.before_frame(evidence.candidates.roads, mechanisms)
    p = SliceProblem(evidence, mechanisms, config, streets)
    prediction = PositionGrid.of_prediction(p) if config.mode == "two_stage" else None
    scored = sorted((score(p, h, prediction) for h in search(p)), key=lambda h: -h.log_weight)
    weights = np.exp(np.array([h.log_weight for h in scored]) - scored[0].log_weight)
    weights /= weights.sum()
    final = tuple(replace(h, probability=float(w)) for h, w in zip(scored, weights, strict=True))

    def average(seen: str, states: str, names: tuple[str, ...] = ROW_STATES) -> list[RowOcclusion]:
        in_view = sum(h.probability * getattr(h, seen) for h in final)
        state = sum(h.probability * getattr(h, seen)[:, None] * getattr(h, states) for h in final)
        state = state / np.maximum(in_view, 1e-12)[:, None]
        return [RowOcclusion(in_view=float(v), **dict(zip(names, map(float, s), strict=True))) for s, v in zip(state, in_view, strict=True)]

    pieces = tuple(d.instance_id for d in p.dets if d.instance_id not in final[0].roads)
    joint = sum(h.probability * h.row_joint for h in final)

    def by_row(values: Iterable[_T]) -> dict[str, _T]:
        return dict(zip(p.row_ids, values, strict=True))

    return SliceSolution(
        mode=config.mode, hypotheses=final,
        occlusion=by_row(average("in_view", "occlusion")), occlusion_alone=by_row(average("in_view", "occlusion_alone")),
        streets=StreetBelief.from_joint(by_row(joint), streets),
        junction_occlusion=tuple(average("junction_in_view", "junction_occlusion", OCCLUSION_STATES)),
        pieces=pieces, unlocated=p.unlocated,
    )  # fmt: skip
