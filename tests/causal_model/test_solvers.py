"""The solvers behind one interface: the same answers on the toy slice, under the graph that was asked for."""

from __future__ import annotations

import shutil
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import yaml

from csnav.causal_model.config import ROW_STATES, SolverConfig
from csnav.causal_model.scm.engines import ENGINES
from csnav.causal_model.scm.model import GraphSpec
from csnav.causal_model.scm.slice_model import CAUSES, GridSettings, slice_model
from csnav.causal_model.solvers import SOLVERS, UnsupportedQuestion, make_solver
from csnav.sim.toy_slice import SHARED, TRUE_DELTA, toy_evidence
from tests.causal_model.test_association import MECH, _brute_force

GRAPHS = Path(__file__).resolve().parents[2] / "configs" / "slice_graphs"
BASE = yaml.safe_load((GRAPHS / "base.yaml").read_text())


def _solver(name: str, graph: str = "base", step_m: float = 2.0):
    return make_solver(name, MECH, SolverConfig(), None if name == "multi_hypothesis" else GRAPHS / f"{graph}.yaml", GridSettings(step_m=step_m))


def _built(path: Path, junctions: bool = True):
    return slice_model(toy_evidence(junctions=junctions, street_of=SHARED), MECH, SolverConfig(), GraphSpec.load(path), GridSettings(step_m=6.0)).model


def _kinds(model) -> set[tuple[str, str]]:
    kind = model.graph.nodes
    return {(kind[a]["kind"], kind[b]["kind"]) for a, b in model.graph.edges}


@cache
def _reference():
    """The toy with pieces and intersections, and `_brute_force`'s answer to it."""
    evidence = toy_evidence(junctions=True, street_of=SHARED)
    return evidence, _brute_force(evidence, MECH, SHARED)


@pytest.mark.parametrize("name", sorted(ENGINES))
def test_the_causal_model_matches_the_sum_over_every_assignment(name):
    """`_brute_force` shares no code with the model. Pieces, intersections and shared streets are all in."""
    evidence, (ids, occlusion, _) = _reference()
    solver = _solver(name, step_m=1.0)
    m = solver.model(evidence)
    roads = len(evidence.observation.roads)
    want: dict = {}
    for key, p in ids.items():
        key = tuple((r,) if r else None for r in key[:len(m.roads)]) + tuple(key[roads:])
        want[key] = want.get(key, 0.0) + p
    got = solver.query(m, [*m.roads.values(), *m.discs.values()], m.evidence)
    assert max(abs(got.get(k, 0.0) - p) for k, p in want.items()) < 0.005
    state = solver.query(m, "state of O", m.evidence)
    assert [state[s] for s in ROW_STATES] == pytest.approx([occlusion[s] for s in ROW_STATES], abs=0.002)


@pytest.mark.parametrize("name", SOLVERS)
def test_every_solver_localizes_the_same(name):
    """If localization is the only objective, the choice of solver does not matter."""
    evidence = toy_evidence(junctions=True, street_of=SHARED)
    got, want = _solver(name).localize(evidence), _solver("multi_hypothesis").localize(evidence)
    assert next(iter(got.ids)) == next(iter(want.ids)) == (("A1",), ("X",), 0, 2)
    assert got.detections == want.detections
    assert next(iter(got.ids.values())) == pytest.approx(next(iter(want.ids.values())), abs=0.01)
    assert got.mean == pytest.approx(want.mean, abs=0.3)
    assert np.hypot(*(got.mean[:2] - TRUE_DELTA[:2])) < 2.0
    for row, p in want.rows.items():
        assert got.rows[row] == pytest.approx(p, abs=0.01)


def test_the_multi_hypothesis_solver_refuses_causal_questions():
    solver = _solver("multi_hypothesis")
    with pytest.raises(UnsupportedQuestion, match="only localizes"):
        solver.model(toy_evidence())
    with pytest.raises(ValueError, match="would change nothing"):
        make_solver("multi_hypothesis", MECH, SolverConfig(), GRAPHS / "base.yaml")


def test_what_would_be_seen_if_a_road_were_covered_or_gone():
    solver = _solver("bnlearn")
    m = solver.model(toy_evidence(pieces=False, street_of=SHARED))
    missed = {s: solver.query(m, "X seen", do={"state of X": s})["none"] for s in ROW_STATES}
    assert missed["clear"] < missed["partial"] < missed["hidden"] <= missed["absent"]
    other = solver.query(m, "O seen", do={"state of X": "absent"})
    assert other == pytest.approx(solver.query(m, "O seen"), abs=1e-4)  # covering X does not cover O


def test_an_intersection_cut_by_the_frame_edge_can_still_be_found():
    """On a real slice, one 8 m inside the edge was detected although it did not count as in view: that must not be impossible."""
    evidence = toy_evidence(junctions=True, street_of=SHARED)

    def seen(radius_m: float) -> np.ndarray:
        discs = tuple(replace(j, radius_m=radius_m) for j in evidence.candidates.intersections)
        m = _solver("bnlearn", step_m=6.0).model(replace(evidence, candidates=replace(evidence.candidates, intersections=discs)))
        return m.model.nodes["disc 0 seen"].table[m.positions.tolist().index([0.0, 0.0, 0.0]), 0]  # of a clear disc

    whole, cut, more_cut = seen(7.0), seen(400.0), seen(800.0)
    assert whole[0] > 0.0 and cut[0] == more_cut[0] == 0.0  # a cut disc is never seen whole
    assert whole[2] < cut[2] < more_cut[2] < 1.0
    with pytest.raises(ValueError, match="no radius"):
        seen(float("nan"))


# --- the graph file is what is solved ---


def test_the_base_graph_is_exactly_what_the_mechanisms_know():
    assert set(BASE["nodes"]) == set(CAUSES)
    assert {tuple(e) for e in BASE["edges"]} == {(c, effect) for effect, causes in CAUSES.items() for c in causes}


@pytest.fixture(scope="module")
def base_model():
    return _built(GRAPHS / "base.yaml")


def _needed(edge) -> bool:
    """A noise input, or a cause of the bookkeeping, which is logic: without it the effect would be left to chance with no noise input."""
    cause, effect = edge
    in_toy = (cause, effect) not in {("row_count", "row_count"), ("road_identity", "overlap")}
    return cause.endswith("_noise") or (in_toy and effect in {"row_count", "row_agrees", "disc_count", "disc_agrees"} and cause != "position")


def test_the_toy_has_nearly_every_edge(base_model):
    """The two it lacks: its clean detections look at different rows, so no count follows another and none overlap."""
    assert {tuple(e) for e in BASE["edges"]} - _kinds(base_model) == {("row_count", "row_count"), ("road_identity", "overlap")}


@pytest.mark.parametrize("edge", [tuple(e) for e in BASE["edges"] if not _needed(e)], ids="-".join)
def test_removing_an_edge_removes_it_from_the_solved_model(edge, base_model, tmp_path):
    """The engines read nothing but this model, so a graph that changes here changes what is solved."""
    shutil.copy(GRAPHS / "base.yaml", tmp_path)
    variant = tmp_path / "variant.yaml"
    variant.write_text(yaml.safe_dump({"extends": "base", "remove_edges": [list(edge)]}))
    assert _kinds(_built(variant)) == _kinds(base_model) - {edge}


@pytest.mark.parametrize("edge", [tuple(e) for e in BASE["edges"] if _needed(e)], ids="-".join)
def test_chance_without_a_noise_input_is_refused(edge, tmp_path):
    shutil.copy(GRAPHS / "base.yaml", tmp_path)
    variant = tmp_path / "variant.yaml"
    variant.write_text(yaml.safe_dump({"extends": "base", "remove_edges": [list(edge)]}))
    with pytest.raises(ValueError, match=f"{edge[1]} depends on chance but has no noise input"):
        _built(variant)


def test_the_map_error_is_a_property_of_the_landmark(tmp_path):
    """One look at each CSJ ID: taking the map error out of the measurement noise changes no answer. Its size does matter."""
    evidence = toy_evidence(junctions=True, street_of=SHARED)
    (tmp_path / "base.yaml").write_text((GRAPHS / "base.yaml").read_text())
    (tmp_path / "sure.yaml").write_text("extends: base\nmap_sigma_m: {row_map_error: 0.01}\n")
    answers, spread = {}, {}
    for name, path in {"base": GRAPHS / "base.yaml", "no_map_error": GRAPHS / "no_map_error.yaml", "sure": tmp_path / "sure.yaml"}.items():
        solver = make_solver("bnlearn", MECH, SolverConfig(), path)
        m = solver.model(evidence)
        answers[name] = solver.query(m, m.roads[1], m.evidence)[("A1",)]
        if name != "no_map_error":
            p = solver.query(m, "map error of X", m.evidence)
            e = np.array(list(p))
            spread[name] = np.sqrt(np.array(list(p.values())) @ (e - np.array(list(p.values())) @ e) ** 2)
    assert answers["no_map_error"] == pytest.approx(answers["base"], abs=0.002) == answers["sure"]
    assert 0.3 < spread["base"] < 0.5 and spread["sure"] < 0.02


def test_rows_and_intersections_have_their_own_map_error(tmp_path):
    shutil.copy(GRAPHS / "base.yaml", tmp_path)
    variant = tmp_path / "variant.yaml"
    variant.write_text("extends: base\nmap_sigma_m: {disc_map_error: 0.1}\n")
    largest = {}
    for path in (GRAPHS / "base.yaml", variant):
        nodes = make_solver("bnlearn", MECH, SolverConfig(), path).model(toy_evidence(junctions=True, street_of=SHARED)).model.nodes
        largest[path.stem] = [max(nodes[f"map error of {n}"].states) for n in ("X", "disc 0 east")]
    (row, disc), (same_row, smaller) = largest["base"], largest["variant"]
    assert row == same_row == pytest.approx(2 * disc, abs=0.002) and smaller == pytest.approx(0.4 * disc, abs=0.002)
    variant.write_text("extends: base\nmap_sigma_m: {street: 0.1}\n")
    with pytest.raises(ValueError, match="map_sigma_m must give"):
        GraphSpec.load(variant)


def test_a_noise_input_can_be_asked_for_and_set():
    """Without the bad luck of this frame, a missed road would have been found."""
    solver = _solver("bnlearn", step_m=6.0)
    m = solver.model(toy_evidence(pieces=False, street_of=SHARED))
    before, after = solver.query(m, "noise of O seen"), solver.query(m, "noise of O seen", m.evidence)
    assert list(after.values())[-1] > list(before.values())[-1]  # the last noise value is the one that misses most
    lucky = solver.query(m, "O seen", do={"noise of O seen": 0, "state of O": "clear"})
    assert lucky["none"] < solver.query(m, "O seen", do={"state of O": "clear"})["none"]
    with pytest.raises(ValueError, match="summed out"):
        solver.query(m, "noise of road 1 bearing", m.evidence)


def test_the_graph_changes_the_answer():
    """Street 1 holds A1 and O, and O was seen: with streets in the graph that speaks against a clear A1 being missed."""
    evidence = toy_evidence(pieces=False, street_of=SHARED)
    p = {}
    for graph in ("base", "no_street"):
        solver = _solver("bnlearn", graph)
        m = solver.model(evidence)
        p[graph] = solver.query(m, m.roads[1], m.evidence)[("A1",)]
    assert abs(p["base"] - p["no_street"]) > 0.05


def test_an_unknown_connection_is_refused(tmp_path):
    path = tmp_path / "graph.yaml"
    path.write_text(yaml.safe_dump(BASE | {"edges": [*BASE["edges"], ["street_state", "road_located"]]}))
    with pytest.raises(ValueError, match="street_state"):
        _built(path)
