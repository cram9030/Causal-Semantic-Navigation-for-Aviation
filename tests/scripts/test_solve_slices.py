"""``solve_slices.py`` end to end on a synthetic grid, and what its page holds."""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess

import pytest

import tests.scripts.test_visualize_slices as v4
from csnav.causal_model.config import Mechanisms
from csnav.causal_model.slice_dag_spec import SLICE_DAG
from csnav.viz.slice_inspector import LAYOUT, SliceInspector, diagram


def _settings(tmp_path, **changes):
    import yaml

    repo = yaml.safe_load((v4.ROOT / "params.yaml").read_text(encoding="utf-8"))["causal_model"]
    path = tmp_path / "params.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    solve = repo["solve_slices"] | {"tracks": [0], "every_n_slices": 4, "max_slices": 2, "imagery_dir": None} | changes
    sets = repo["noise_sets"] | {"measured": str(v4.ROOT / repo["noise_sets"]["measured"])}
    raw["causal_model"].update(solver=repo["solver"], mechanisms=repo["mechanisms"], noise_sets=sets, solve_slices=solve)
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
    out = _run(tmp_path, monkeypatch, compare_modes=True, every_n_slices=2)
    page = (out / "p.html").read_text(encoding="utf-8")
    assert "{{" not in re.sub(r"<script.*?</script>", "", page, flags=re.S)
    assert not re.search(r"""(src|href)=["']https?://""", page)  # works offline
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S).group(1))
    assert {n["id"] for n in data["dag"]["nodes"]} == set(SLICE_DAG.nodes)
    runs = [f"{noise}/{mode}" for mode in ("joint", "two_stage") for noise in ("expert", "measured")]
    assert data["runs"] == runs and list(data["noise"]) == ["expert", "measured"] and len(data["slices"]) == 2
    first, second = data["slices"]
    for s in data["slices"]:
        for run in runs:
            view = s["runs"][run]
            trace = view["trace"]
            assert set(view["scores"]) == {"prediction", "updated"}
            assert trace["rows"] and trace["hypotheses"] and set(trace["rows"]) == set(view["lines"])
            for detection, d in trace["detections"].items():
                assert (d["status"] == "matched") == (detection in view["truth"]["right"])
    for run in runs:  # the chain: what one slice ends with is what the next starts from
        ended, started = (s["runs"][run]["trace"]["nodes"] for s in data["slices"])
        assert "prev" not in ended
        assert [started["prev"][k] for k in ("lat_deg", "lon_deg")] == [ended["upd"][k] for k in ("lat_deg", "lon_deg")]
    assert (first["index"], second["index"]) == (0, 2)
    rows = list(csv.DictReader((out / "e.csv").open(newline="")))
    assert len(rows) == 2 * 4 * 2
    assert sum(1 for _ in (out / "t.jsonl").open()) == 2 * 4
    summary = json.loads((out / "s.json").read_text())
    assert summary["segmenter"] == "oracle+occlusion" and summary["runs"]["expert/joint"]["updated"]["horizontal_m"]["max"] < 2.0


@pytest.mark.skipif(shutil.which("node") is None or subprocess.run(
    ["node", "-e", "require('playwright')"], capture_output=True, cwd=v4.ROOT, check=False).returncode != 0,
    reason="playwright is not installed for node")  # fmt: skip
def test_the_chain_can_be_followed_in_a_browser(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, every_n_slices=2)
    result = subprocess.run(["node", str(v4.ROOT / "tests/viz/slice_inspector_browser.js"), str(out / "p.html")],
                            capture_output=True, text=True, timeout=120)  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr


def test_slices_solved_separately(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, chain=False, occlusion=None)
    summary = json.loads((out / "s.json").read_text())
    assert summary["chain"] is False and set(summary["runs"]) == {"expert/joint", "measured/joint"}
    assert not any("prev" in json.loads(line)["nodes"] for line in (out / "t.jsonl").open())


def test_the_layout_places_every_node_once():
    assert set(LAYOUT) == set(SLICE_DAG.nodes)
    boxes = [(n["x"], n["y"]) for n in diagram()["nodes"]]
    for i, (x, y) in enumerate(boxes):
        assert all(x != a or abs(y - b) >= 0.75 for a, b in boxes[i + 1 :])
    with pytest.raises(ValueError, match="no slices"):
        SliceInspector("empty", {}).build()
    with pytest.raises(ValueError, match="at most 3"):
        SliceInspector("many", {n: Mechanisms() for n in "abcd"})
