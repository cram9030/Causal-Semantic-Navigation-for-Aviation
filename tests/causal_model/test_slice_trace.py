"""The causal diagram as code, the Mermaid copies of it, and a slice's values written onto it."""

from __future__ import annotations

import json
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from csnav.causal_model.association import solve_slice
from csnav.causal_model.config import OCCLUSION_STATES, Mechanisms, SolverConfig
from csnav.causal_model.filter_loop import FilterStep, posterior_state
from csnav.causal_model.slice_dag_spec import (
    HUBS,
    SLICE_DAG,
    NodeSpec,
    SliceDAGSpec,
)
from csnav.causal_model.streets import StreetBelief
from csnav.causal_model.tables import mechanism_tables, within_table
from csnav.causal_model.trace import trace_slice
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
    assert [row[1:4] for row in tables["noise_L"][0]["rows"][:3]] == [list(mech.outcomes[s]) for s in OCCLUSION_STATES]


def test_within_table():
    share = [row[1] for row in within_table("", (10.0, 10.0))["rows"]]
    np.testing.assert_allclose(share, [1 - np.exp(-0.5 * f**2) for f in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)], atol=1e-6)
    draws = np.random.default_rng(0).normal(0, 1, (200_000, 2)) * [10.0, 2.0]
    for radius, p in within_table("", (10.0, 2.0))["rows"]:
        assert np.mean(np.hypot(*draws.T) < float(radius.split()[0])) == pytest.approx(p, abs=0.005)
