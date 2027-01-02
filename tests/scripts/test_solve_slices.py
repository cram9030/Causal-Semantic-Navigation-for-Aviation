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
from csnav.data.arcgis.streets import segments_from_geojson
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.data.street_topology import StreetRules
from csnav.sim import setup
from csnav.sim.flight_masks import FrameMasks, SliceSelection
from csnav.sim.frames import StreetIndex, camera_view, render_label_frame
from csnav.sim.segmenters import OracleSource
from csnav.trajectory.config import load_scenario
from csnav.viz.slice_inspector import LAYOUT, SliceInspector, diagram
from tests.helpers import ShiftConverter, load_script
from tests.sim.occluded import OccludedSource


def _settings(tmp_path, **changes):
    import yaml

    repo = yaml.safe_load((v4.ROOT / "params.yaml").read_text(encoding="utf-8"))["causal_model"]
    path = tmp_path / "params.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    solve = repo["solve_slices"] | {"tracks": [0], "every_n_slices": 4, "max_slices": 2, "imagery_dir": None} | changes
    sets = repo["noise_sets"] | {"measured": str(v4.ROOT / repo["noise_sets"]["measured"])}
    raw["causal_model"]["output"]["flight_masks_dir"] = "masks"
    raw["causal_model"]["calibration"] = repo["calibration"]
    raw["segmentation"] = {"eval": {"iou_thresh": 0.5}}
    raw["causal_model"].update(solver=repo["solver"], mechanisms=repo["mechanisms"], noise_sets=sets, solve_slices=solve)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _save_broken_masks(params):
    """Stands in for ``predict_flight_masks``: the true masks with holes in half the roads."""
    import yaml

    raw = yaml.safe_load(params.read_text(encoding="utf-8"))
    cm, streets = raw["causal_model"], json.loads((params.parent / raw["streets"]["output"]).read_text(encoding="utf-8"))
    camera = load_scenario(cm["sim"]["scenario"]).conops.camera
    streets, builder = StreetIndex(segments_from_geojson(streets)), GroundTruthBuilder(**StreetRules.from_params(raw["ground_truth"]).builder_kwargs())
    source = OccludedSource(OracleSource(), 0.5, 5, 30.0)
    for stored in SliceSelection.from_params(cm["solve_slices"]).read(params.parent / "sim/tracks.parquet"):
        view = camera_view(camera, stored.truth.state, stored.truth.attitude, stored.ground_height_m)
        seg = source.segment(render_label_frame(builder, streets, view))
        FrameMasks(seg.semantic, seg.instance, seg.scores, 0.9, 0.25).save(FrameMasks.path(params.parent / "masks", stored), view)


def _run(tmp_path, monkeypatch, **changes):
    v4._world(tmp_path, {"tracks": [0], "every_n_slices": 4, "max_slices": 2, "segmenter": "oracle"})
    params = str(_settings(tmp_path, **changes))
    monkeypatch.setattr(setup, "Navd88ToWgs84", ShiftConverter)
    for name, out in (("simulate_flights", "sim/tracks.parquet"), ("build_sim_manifests", "sim/manifests.json")):
        script = load_script(name)
        assert script.main(["--params", params, "--output", str(tmp_path / out)]) == 0
    if changes.get("segmenter") is None:
        _save_broken_masks(tmp_path / "params.yaml")
    script = load_script("solve_slices")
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
    assert summary["segmenter"] == "mask2former" and summary["trained_ground_share_mean"] == 0.25
    assert 0.02 < summary["road_outside_mask_median"] < 0.5 and "SYNTHETIC" not in page and "25% of this ground" in first["facts"]
    assert any(t["presence"]["status"] == "in pieces" or not t["presence"]["detections"] for t in first["runs"][runs[0]]["trace"]["rows"].values())
    assert summary["runs"]["expert/joint"]["updated"]["horizontal_m"]["max"] < 2.0


@pytest.mark.skipif(shutil.which("node") is None or subprocess.run(
    ["node", "-e", "require('playwright')"], capture_output=True, cwd=v4.ROOT, check=False).returncode != 0,
    reason="playwright is not installed for node")  # fmt: skip
def test_the_chain_can_be_followed_in_a_browser(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, every_n_slices=2)
    result = subprocess.run(["node", str(v4.ROOT / "tests/viz/slice_inspector_browser.js"), str(out / "p.html")],
                            capture_output=True, text=True, timeout=120)  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr


def test_slices_solved_separately(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, chain=False, segmenter="oracle")
    summary = json.loads((out / "s.json").read_text())
    assert "SYNTHETIC MASKS" in (out / "p.html").read_text(encoding="utf-8")  # never mistaken for the network's
    assert summary["road_outside_mask_median"] == 0.0 and summary["trained_ground_share_mean"] is None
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
