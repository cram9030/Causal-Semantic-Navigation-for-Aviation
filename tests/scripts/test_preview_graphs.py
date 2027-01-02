"""The preview shows the graphs the solver is given, and says when it refuses one."""

import json
import re
import shutil
import subprocess

import pytest

from csnav.causal_model.scm.model import GraphSpec
from csnav.viz.graph_preview import definitions
from scripts.preview_graphs import ROOT, main

GRAPHS = ROOT / "configs/slice_graphs"


def _data(page):
    return json.loads(re.search(r'id="data">(.*?)</script>', page.read_text(encoding="utf-8"), re.S)[1])


def test_the_page_holds_every_graph_as_the_solver_reads_it(tmp_path):
    assert main(["--out", str(tmp_path / "g.html")]) == 0
    data = _data(tmp_path / "g.html")
    assert data[0]["name"] == "base" and {g["name"] for g in data} == {p.stem for p in GRAPHS.glob("*.yaml")}
    for g in data:
        spec = GraphSpec.load(GRAPHS / f"{g['name']}.yaml")
        assert set(g["nodes"]) == spec.nodes and {tuple(e) for e in g["edges"]} == spec.edges
        assert g["one_street"] == spec.one_street and g["about"] and g["refused"] is None


def test_every_node_is_in_a_group():
    known = definitions(GRAPHS / "no_street.yaml")  # from base.yaml, which it extends
    assert set(known) == GraphSpec.load(GRAPHS / "base.yaml").nodes and all(d["group"] for d in known.values())
    assert known["position"] == {"about": "where the aircraft really is, relative to the prediction", "group": "The world"}


def test_a_graph_the_solver_refuses_says_so(tmp_path, capsys):
    shutil.copy(GRAPHS / "base.yaml", tmp_path)
    (tmp_path / "silent.yaml").write_text("extends: base\nremove_nodes: [motion_noise]\n")
    main(["--graphs", str(tmp_path / "base.yaml"), str(tmp_path / "silent.yaml"), "--out", str(tmp_path / "g.html")])
    assert "no noise input" in _data(tmp_path / "g.html")[1]["refused"] and "silent: the solver refuses" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("node") is None or subprocess.run(
    ["node", "-e", "require('playwright')"], capture_output=True, cwd=ROOT, check=False).returncode != 0,
    reason="playwright is not installed for node")  # fmt: skip
def test_the_page_in_a_browser(tmp_path):
    main(["--out", str(tmp_path / "g.html")])
    result = subprocess.run(["node", str(ROOT / "tests/viz/graph_preview_browser.js"), str(tmp_path / "g.html")],
                            capture_output=True, text=True, timeout=60)  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
