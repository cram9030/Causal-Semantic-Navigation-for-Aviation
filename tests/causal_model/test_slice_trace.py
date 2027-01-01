"""The causal diagram as code, the Mermaid copies of it, and a slice's values written onto it."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from csnav.causal_model.association import solve_slice
from csnav.causal_model.config import (
    OCCLUSION_STATES,
    ROW_STATES,
    Mechanisms,
    SolverConfig,
)
from csnav.causal_model.filter_loop import FilterStep, posterior_state
from csnav.causal_model.slice_dag_spec import (
    HUBS,
    SLICE_DAG,
    NodeSpec,
    SliceDAGSpec,
)
from csnav.causal_model.slice_problem import SliceProblem
from csnav.causal_model.streets import StreetBelief
from csnav.causal_model.tables import mechanism_tables, within_table
from csnav.causal_model.trace import NOTICEABLE, trace_slice
from tests.causal_model.scenes import make_scene

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("path", ["README.md", "docs/phase3_n4_design.md"])
def test_the_documents_show_the_diagram_in_the_code(path):
    """After changing `SLICE_DAG`, paste ``python -m csnav.causal_model.slice_dag_spec`` into both files."""
    text = (ROOT / path).read_text(encoding="utf-8")
    block = re.search(r"<!-- slice-dag -->\n```mermaid\n(.*?)```", text, re.S)
    assert block and block.group(1) == SLICE_DAG.to_mermaid()


def test_mermaid_has_every_edge():
    text = SLICE_DAG.to_mermaid()
    drawn = {tuple(m) for m in re.findall(r"^  (\w+) --> (\w+)$", text, re.M) if "meas" not in m[0] + m[1]}
    through_hub = {(c, e) for causes, estimates in HUBS for c in causes for e in estimates}
    assert drawn | through_hub == set(SLICE_DAG.edges)
    for i, (causes, estimates) in enumerate(HUBS):
        assert f"  {' & '.join(causes)} --> meas{i}\n  meas{i} --> {' & '.join(estimates)}\n" in text
    assert text.count("subgraph") == 3 and "x̂<sub>t|t-1</sub>" in text


def test_every_cause_matters_to_the_state_or_the_ids():
    graph = SLICE_DAG.to_networkx()
    assert nx.is_directed_acyclic_graph(graph)
    assert nx.descendants(graph, "prev") >= {"pred", "upd"}
    # What is seen of one row reaches the others: through their street, and through an intersection.
    assert ("street", "segment") in graph.edges and {"occ_hat", "presence", "upd"} <= nx.descendants(graph, "street_hat")
    apart = graph.copy()
    apart.remove_nodes_from([n for n, d in graph.nodes(data=True) if d["plate"] == "junction"])
    assert "presence" in nx.descendants(graph, "occ_j_hat") and ("presence_j", "presence") in graph.edges
    assert not nx.descendants(apart, "occ") & {"occ_j", "presence_j"}
    for node in graph:
        if not {"upd", "bearing_hat", "legs_hat", "radius_hat"} & ({node} | nx.descendants(graph, node)):
            pytest.fail(f"{node} leads nowhere")


def test_a_cycle_or_an_unknown_node_is_refused():
    nodes = tuple(NodeSpec(i, i, i, "world", "slice", "") for i in "ab")
    with pytest.raises(ValueError, match="cycle"):
        SliceDAGSpec(nodes, (("a", "b"), ("b", "a")))
    with pytest.raises(ValueError, match="unknown"):
        SliceDAGSpec(nodes, (("a", "c"),))


@pytest.mark.parametrize("mode", ["joint", "two_stage"])
def test_trace_files_every_value_under_a_node(grid_streets, grid_manifest, mode):
    scene = make_scene(grid_streets, grid_manifest, np.random.default_rng(3), broken_share=0.5)
    mechanisms, config = Mechanisms(), SolverConfig(mode=mode)
    solution = solve_slice(scene.evidence, mechanisms, config)
    step = FilterStep(None, scene.evidence, solution, posterior_state(scene.evidence, solution, 0.0),
                      StreetBelief.before_frame(scene.evidence.candidates.roads, mechanisms))
    trace = json.loads(json.dumps(trace_slice(step, mechanisms, config), allow_nan=False))
    per_row, per_junction, per_street = ({n.id for n in SLICE_DAG.nodes.values() if n.plate == plate} for plate in ("row", "junction", "street"))
    assert set(trace["nodes"]) <= set(SLICE_DAG.nodes)
    assert trace["junctions"] and all(set(values) <= per_junction for values in trace["junctions"].values())
    for row, values in trace["rows"].items():  # rows and intersections point at each other
        for j in values["segment"]["intersections"]:
            assert row in trace["junctions"][str(j)]["inter"]["rows"]
    for g, values in trace["streets"].items():
        assert set(values) <= per_street
        assert all(trace["rows"][row]["segment"]["street_id"] == g for row in values["street"]["rows"])
    assert sum(len(v["street"]["rows"]) for v in trace["streets"].values()) == len(trace["rows"])
    for d, partial in trace["influence"]["detections"].items():
        assert trace["detections"][d]["clean"] is False
        assert partial["false_probability"] + sum(partial["rows"].values()) == pytest.approx(1.0, abs=0.01)
    assert trace["influence"]["ids"]["now"] == pytest.approx(solution.best.probability, abs=1e-3)
    for values in trace["rows"].values():
        assert set(values) <= per_row
    for detection, rows in solution.best.roads.items():
        assert trace["detections"][str(detection)]["rows"] == list(rows)
        for row in rows:
            values = trace["rows"][row]
            assert values["presence"]["status"] == "detected" and detection in values["presence"]["detections"]
            assert abs(values["loc_hat"]["off_centerline_after_update_m"]) < 1.0
    assert trace["nodes"]["upd"]["probability_of_ids"] == pytest.approx(solution.best.probability, abs=1e-3)
    assert trace["nodes"]["upd"]["east_m"] == pytest.approx(scene.delta[0], abs=0.5)
    assert "truth" not in json.dumps(trace)


def test_trace_shows_the_solutions_own_values(grid_streets, grid_manifest):
    """The numbers under each node, against the objects they come from, for a slice that follows another."""
    mech, config = Mechanisms(), SolverConfig()
    evidence = make_scene(grid_streets, grid_manifest, np.random.default_rng(3), broken_share=0.5).evidence
    solution = solve_slice(evidence, mech, config)
    now = posterior_state(evidence, solution, 0.0)
    before = replace(now, waypoint=replace(now.waypoint, time=now.waypoint.time - 5.0), p_correct_association=0.25)
    trace = trace_slice(FilterStep(before, evidence, solution, now, StreetBelief.before_frame(evidence.candidates.roads, mech)), mech, config)
    nodes, observed = trace["nodes"], evidence.observation
    assert nodes["upd"]["height_change_m"] == pytest.approx(now.waypoint.height - evidence.prediction.waypoint.height, abs=1e-3)
    assert nodes["prev"]["lat_deg"] == pytest.approx(before.waypoint.lat, abs=1e-7) and nodes["prev"]["probability_of_ids"] == 0.25
    assert nodes["noise_O"]["seconds_since_previous"] == 5.0
    assert nodes["noise_O"]["change_probability"] == pytest.approx(mech.change_probability(5.0), abs=1e-3)
    assert nodes["noise_L"]["false_roads_per_km2"] == pytest.approx(1e6 * mech.fp_road_per_m2, rel=1e-3)
    detected = solution.match_probability()
    for row, values in trace["rows"].items():
        assert values["presence"]["probability_detected"] == pytest.approx(min(detected.get(row, 0.0), 1.0), abs=1e-3)
        np.testing.assert_allclose([values["occ_hat_prev"][s] for s in ROW_STATES], before.streets.row(row), atol=1e-3)
    for j, known in enumerate(evidence.candidates.intersections):
        assert (str(j) in trace["junctions"]) == (solution.junction_occlusion[j].in_view >= NOTICEABLE or j in solution.best.junctions.values())
    influence = trace["influence"]
    assert influence["detections"] and influence["ids"]["without_any"] == pytest.approx(solution.without()[0], abs=1e-3)
    for d, partial in influence["detections"].items():
        known = [solution.best.junctions[q] for q in observed.road(int(d)).intersection_ids if q in solution.best.junctions]
        assert partial["touches"] == known and partial["ids_without"] == pytest.approx(solution.without([int(d)])[0], abs=1e-3)
        for row, p in solution.match_probability(solution.without([int(d)])).items():
            assert influence["rows"][row]["without"][d] == pytest.approx(p, abs=1e-3)
    for row, p in solution.match_probability(solution.without()).items():
        assert influence["rows"][row]["without_any"] == pytest.approx(p, abs=1e-3)


def test_tables_are_the_mechanisms():
    mech = Mechanisms()
    tables = mechanism_tables(mech)
    noise = {n.id for n in SLICE_DAG.nodes.values() if n.kind == "noise"}
    assert noise - {"noise_x", "noise_radius"} <= set(tables) <= set(SLICE_DAG.nodes)  # motion comes from the tube
    for name in ("noise_loc", "noise_FoC", "noise_bearing", "noise_center"):
        for table in tables[name]:
            numbers = np.array([row[1:] for row in table["rows"]])
            np.testing.assert_allclose(numbers.sum(axis=0), 1.0)
            assert len(table["bands"]) == len(numbers) - 1
            assert np.sum(numbers[:2, 0]) == pytest.approx(0.683, abs=0.02)  # two half-sigma bands
    for table in [*tables["street_state"], *tables["occ"], *tables["occ_j"], *tables["noise_legs"]]:
        np.testing.assert_allclose([sum(row[1:]) for row in table["rows"]], 1.0)
    narrow, middle, wide = (c.below_m for c in mech.occlusion_prior)
    assert wide is None and [r[0] for r in tables["occ"][0]["rows"]] == [f"under {narrow:g} m", f"{narrow:g} to {middle:g} m", f"{middle:g} m and wider"]
    assert [row[1:4] for row in tables["noise_L"][0]["rows"][:3]] == [list(mech.outcomes[s]) for s in OCCLUSION_STATES]


def test_tables_give_the_solvers_own_numbers(grid_streets, grid_manifest):
    """What a click on the page shows is what the solver multiplies by."""
    mech = Mechanisms()
    tables, evidence = mechanism_tables(mech), make_scene(grid_streets, grid_manifest, np.random.default_rng(3)).evidence
    p = SliceProblem(evidence, mech, SolverConfig(), StreetBelief.before_frame(evidence.candidates.roads, mech))
    j = next(j for j, c in enumerate(p.junctions) if c.covered_share < mech.state_cutoffs[0] and len(p.junction_rows[j]) == len(c.segment_ids) > 0)
    other, each = p.junction_state[j]
    n = len(p.junction_rows[j])
    copies = {row[0]: row[1:] for row in tables["occ_j"][0]["rows"]}
    for name, state in (("all clear", 0), ("all partial", 1), ("all hidden", 2)):
        np.testing.assert_allclose(other + n * each[state], copies[name])
    np.testing.assert_allclose(other + n * (2 * each[0] + each[1]) / 3, copies["one of three partial"])
    for q, seen in enumerate(p.obs_junctions):
        for k, c in enumerate(p.junctions):
            table = {row[0]: row[1:] for row in tables["noise_legs"][0]["rows"]}
            if not seen.cut and str(c.legs) in table:
                assert p.log_legs(q, k) == pytest.approx(np.log(table[str(c.legs)][seen.legs - 1]))
    street, width = np.eye(4)[1], 10.0  # a row known to be partial ...
    later = mech.row_later(np.tile(street, (4, 1)), width, 5.0)
    fresh = mech.row_given_street(width)[0, :3] / mech.row_given_street(width)[0, :3].sum()
    change = {row[0]: row[1] for row in tables["noise_O"][0]["rows"]}["5 s"]
    np.testing.assert_allclose(later[0], [*((1 - change) * street[:3] + change * fresh), 0.0])


def test_within_table():
    share = [row[1] for row in within_table("", (10.0, 10.0))["rows"]]
    np.testing.assert_allclose(share, [1 - np.exp(-0.5 * f**2) for f in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)], atol=1e-6)
    draws = np.random.default_rng(0).normal(0, 1, (200_000, 2)) * [10.0, 2.0]
    for radius, p in within_table("", (10.0, 2.0))["rows"]:
        assert np.mean(np.hypot(*draws.T) < float(radius.split()[0])) == pytest.approx(p, abs=0.005)
