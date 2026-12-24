"""The causal diagram as code, the Mermaid copies of it, and a slice's values written onto it."""

from __future__ import annotations

import json
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from csnav.causal_model.association import solve_slice
from csnav.causal_model.config import Mechanisms, SolverConfig
from csnav.causal_model.slice_dag_spec import (
    ESTIMATES,
    HUB,
    SLICE_DAG,
    NodeSpec,
    SliceDAGSpec,
)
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
    drawn = {tuple(m) for m in re.findall(r"^  (\w+) --> (\w+)$", text, re.M)}
    assert {(c, "meas") for c in HUB} <= drawn
    through_hub = {(c, e) for c in HUB for e in ESTIMATES}
    assert {e for e in drawn if "meas" not in e} | through_hub == set(SLICE_DAG.edges)


def test_every_cause_matters_to_the_state_or_the_ids():
    graph = SLICE_DAG.to_networkx()
    assert nx.is_directed_acyclic_graph(graph)
    assert nx.descendants(graph, "prev") >= {"pred", "upd"}
    for node in graph:
        if not {"upd", "bearing_hat", "legs_hat", "radius_hat"} & ({node} | nx.descendants(graph, node)):
            pytest.fail(f"{node} leads nowhere")


def test_a_cycle_or_an_unknown_node_is_refused():
    nodes = tuple(NodeSpec(i, i, "world", False, "") for i in "ab")
    with pytest.raises(ValueError, match="cycle"):
        SliceDAGSpec(nodes, (("a", "b"), ("b", "a")))
    with pytest.raises(ValueError, match="unknown"):
        SliceDAGSpec(nodes, (("a", "c"),))


@pytest.mark.parametrize("mode", ["joint", "two_stage"])
def test_trace_files_every_value_under_a_node(grid_streets, grid_manifest, mode):
    scene = make_scene(grid_streets, grid_manifest, np.random.default_rng(3), broken_share=0.5)
    mechanisms, config = Mechanisms(), SolverConfig(mode=mode)
    solution = solve_slice(scene.evidence, mechanisms, config)
    trace = json.loads(json.dumps(trace_slice(scene.evidence, solution, mechanisms, config), allow_nan=False))
    per_row = {n.id for n in SLICE_DAG.nodes.values() if n.per_row}
    assert set(trace["nodes"]) <= set(SLICE_DAG.nodes)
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
