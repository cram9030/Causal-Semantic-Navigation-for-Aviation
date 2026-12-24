"""``solve_slices.py`` end to end on a synthetic grid, and what its page holds."""

from __future__ import annotations

import csv
import json
import re

import pytest

import tests.scripts.test_visualize_slices as v4
from csnav.causal_model.slice_dag_spec import SLICE_DAG
from csnav.viz.slice_inspector import LAYOUT, SliceInspector, diagram


def _settings(tmp_path, **changes):
    import yaml

    repo = yaml.safe_load((v4.ROOT / "params.yaml").read_text(encoding="utf-8"))["causal_model"]
    path = tmp_path / "params.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    solve = repo["solve_slices"] | {"tracks": [0], "every_n_slices": 4, "max_slices": 2, "imagery_dir": None} | changes
    raw["causal_model"].update(solver=repo["solver"], mechanisms=repo["mechanisms"], solve_slices=solve)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _run(tmp_path, monkeypatch, **changes):
    v4._world(tmp_path, {"tracks": [0], "every_n_slices": 4, "max_slices": 2, "segmenter": "oracle"})
    params = str(_settings(tmp_path, **changes))
    for name, out in (("simulate_flights", "sim/tracks.parquet"), ("build_sim_manifests", "sim/manifests.json")):
        script = v4._script(name)
        monkeypatch.setattr(script, "Navd88ToWgs84", v4._ShiftConverter)
        assert script.main(["--params", params, "--output", str(tmp_path / out)]) == 0
    script = v4._script("solve_slices")
    monkeypatch.setattr(script, "Navd88ToWgs84", v4._ShiftConverter)
    out = tmp_path / "out"
    assert script.main(["--params", params, "--page", str(out / "p.html"), "--errors", str(out / "e.csv"),
                        "--traces", str(out / "t.jsonl"), "--summary", str(out / "s.json")]) == 0  # fmt: skip
    return out


def test_every_slice_can_be_opened_with_its_diagram(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch)
    page = (out / "p.html").read_text(encoding="utf-8")
    assert "{{" not in re.sub(r"<script.*?</script>", "", page, flags=re.S)
    assert not re.search(r"""(src|href)=["']https?://""", page)  # works offline
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S).group(1))
    assert {n["id"] for n in data["dag"]["nodes"]} == set(SLICE_DAG.nodes)
    assert data["modes"] == ["joint", "two_stage"] and len(data["slices"]) == 2
    for s in data["slices"]:
        assert set(s["scores"]) == {"prediction", "joint", "two_stage"}
        for mode in data["modes"]:
            trace = s["traces"][mode]
            assert trace["rows"] and trace["hypotheses"] and set(trace["rows"]) == set(trace["rows"]) & set(s["lines"])
            for detection, d in trace["detections"].items():
                assert (d["status"] == "matched") == (detection in s["truth"]["right"][mode])
    rows = list(csv.DictReader((out / "e.csv").open(newline="")))
    assert len(rows) == 6
    assert sum(1 for _ in (out / "t.jsonl").open()) == 4
    summary = json.loads((out / "s.json").read_text())
    assert summary["segmenter"] == "oracle+occlusion" and summary["sources"]["joint"]["horizontal_m"]["max"] < 2.0


def test_one_solver_only(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, compare_modes=False, max_slices=1, occlusion=None)
    assert set(json.loads((out / "s.json").read_text())["sources"]) == {"prediction", "joint"}


def test_the_layout_places_every_node_once():
    assert set(LAYOUT) == set(SLICE_DAG.nodes)
    boxes = [(n["x"], n["y"]) for n in diagram()["nodes"]]
    for i, (x, y) in enumerate(boxes):
        assert all(x != a or abs(y - b) >= 0.75 for a, b in boxes[i + 1 :])
    with pytest.raises(ValueError, match="no slices"):
        SliceInspector("empty").build()
