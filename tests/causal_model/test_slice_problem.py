"""How one slice's evidence is arranged for the solver, and the search for sets of IDs."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from csnav.causal_model.association import solve_slice
from csnav.causal_model.config import Mechanisms, SolverConfig
from csnav.causal_model.hypothesis_score import score
from csnav.causal_model.hypothesis_search import search
from csnav.causal_model.slice_problem import Match, SliceProblem
from csnav.causal_model.streets import StreetBelief
from tests.causal_model.scenes import make_scene
from tests.causal_model.test_association import (
    ROWS,
    _detection,
    _toy_evidence,
    _unit,
)

MECH = Mechanisms()


def _problem(evidence) -> SliceProblem:
    return SliceProblem(evidence, MECH, SolverConfig(), StreetBelief.before_frame(evidence.candidates.roads, MECH))


def test_an_intersection_may_join_a_row_that_is_no_candidate():
    """Nothing is known of such a row but the prior; what is shown of the intersection stays a probability."""
    evidence = _toy_evidence(junctions=True)
    fewer = tuple(r for r in evidence.candidates.roads if r.segment_id != "A2")  # meets X in the second one
    whole, short = _problem(evidence), _problem(replace(evidence, candidates=replace(evidence.candidates, roads=fewer)))
    assert [len(rows) for rows in short.junction_rows] == [2, 1, 2]
    for p in (whole, short):
        np.testing.assert_allclose(p.junction_prior.sum(axis=1), 1.0)
    np.testing.assert_allclose(short.junction_prior[[0, 2]], whole.junction_prior[[0, 2]])


@pytest.mark.parametrize("along", [-430.0, -100.0, 100.0, 430.0])
def test_where_a_detection_lies_along_its_row(along):
    """A1 reaches 400 m either way. A detection past its end is placed past it, not at it."""
    evidence = _toy_evidence()
    at, bearing, width = ROWS["A1"]
    det = _detection(1, np.array(at) + along * _unit(bearing), bearing, 50.0, width)
    p = _problem(replace(evidence, observation=replace(evidence.observation, roads=(det,))))
    i, run = next((i, r) for i, r in enumerate(p.runs) if p.row_ids[r.rows[0]] == "A1")
    fit = p.fit(0, run, np.zeros(3))
    low, high = fit.span
    assert high - low == pytest.approx(50.0) and abs((low + high) / 2 - run.line.length / 2) == pytest.approx(abs(along), abs=0.1)
    # The slides that keep it on the row, give or take the tolerance at each end, take it from one end to the other.
    a, b = p.window(Match(0, i, 0, 0), fit)
    assert b - a == pytest.approx(run.line.length - 50.0 + 2 * MECH.end_tolerance_m, abs=0.1)
    assert (a <= 0.0 <= b) == (abs(along) < 400.0)
    speck = replace(fit, span=((low + high) / 2 - 1.0, (low + high) / 2 + 1.0))  # shorter than the tolerance: its middle counts
    a, b = p.window(Match(0, i, 0, 0), speck)
    assert b - a == pytest.approx(run.line.length, abs=0.1) and -a == pytest.approx(sum(speck.span) / 2, abs=0.1)


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_a_narrow_search_finds_the_same_answer(grid_streets, grid_manifest, seed):
    """The search orders sets of IDs by an approximate score. It must be good enough to keep the right one among a few."""
    evidence = make_scene(grid_streets, grid_manifest, np.random.default_rng(seed), broken_share=0.5).evidence
    few, many = (solve_slice(evidence, MECH, SolverConfig(beam_width=b, max_hypotheses=h)).best for b, h in ((6, 3), (100, 30)))
    assert few.roads == many.roads and few.junctions == many.junctions


@pytest.mark.parametrize("junctions, within", [(False, 1.0), (True, 3.5)])
def test_the_search_ranks_by_nearly_the_models_own_score(junctions, within):
    """Log odds against the first set found. What a few nats decide is only which sets are scored in full."""
    p = _problem(_toy_evidence(pieces=False, junctions=junctions))
    found = search(p)
    exact = [score(p, h, None).log_weight for h in found]
    assert len(found) > 5 and exact[0] == max(exact)
    np.testing.assert_allclose([h.score - found[0].score for h in found], np.array(exact) - exact[0], atol=within)


@pytest.mark.parametrize("along, offered", [(100.0, True), (-600.0, False), (600.0, False)])
def test_a_row_is_offered_only_where_it_reaches(along, offered):
    """A1 ends 400 m out, and the prediction is off by tens of meters, not by 200."""
    evidence = _toy_evidence()
    at, bearing, width = ROWS["A1"]
    det = _detection(1, np.array(at) + along * _unit(bearing), bearing, 50.0, width)
    p = _problem(replace(evidence, observation=replace(evidence.observation, roads=(det,))))
    given = {p.row_ids[k] for h in search(p) for m in h.matches for k in p.runs[m.run].rows}
    assert ("A1" in given) == offered


@pytest.mark.parametrize("apart, both", [(70.0, True), (10.0, False)])
def test_two_detections_cannot_show_the_same_stretch(apart, both):
    """Two 50 m detections on A1's line: one after the other they may both be A1, side by side on the same stretch not."""
    evidence = _toy_evidence()
    at, bearing, width = ROWS["A1"]
    dets = tuple(_detection(i, np.array(at) + s * apart / 2 * _unit(bearing), bearing, 50.0, width) for i, s in ((1, -1), (2, 1)))
    found = solve_slice(replace(evidence, observation=replace(evidence.observation, roads=dets)), MECH, SolverConfig()).hypotheses
    assert any(h.roads.get(1) == h.roads.get(2) == ("A1",) for h in found) == both
