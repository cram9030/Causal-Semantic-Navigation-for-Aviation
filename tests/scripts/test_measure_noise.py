"""predict_labeled_windows -> measure_noise on the real San Jose window, with a stand-in for the network."""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.data.imagery import read_tile
from csnav.occlusion_labels.project import LabelingProject
from csnav.segmentation.window_prediction import WindowMasks
from csnav.segmentation.windows import WindowGroundTruth, window_grid
from tests.occlusion_labels.san_jose import ROOT, label_window, write_project

sys.path.insert(0, str(ROOT / "scripts"))

import measure_noise as mn  # noqa: E402
import predict_labeled_windows as plw  # noqa: E402

SHIFT_PX = 8


class _Blank:
    """Sees nothing; remembers how often it was asked."""

    crops = 0

    def infer(self, images, *thresholds):
        _Blank.crops += len(images)
        zero = np.zeros(images[0].shape[:2], dtype=np.int32)
        return [types.SimpleNamespace(semantic=zero, instance=zero, scores={}) for _ in images]


@pytest.fixture()
def fake_model(monkeypatch):
    fake = types.ModuleType("csnav.segmentation.model")
    fake.Mask2FormerModel = type("Mask2FormerModel", (), {"load": staticmethod(lambda path: (_Blank(), {}))})
    monkeypatch.setitem(sys.modules, "csnav.segmentation.model", fake)
    _Blank.crops = 0


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _run(params: Path, root: Path) -> dict:
    argv = ["--params", str(params), "--predictions", str(root / "masks"), "--out-dir", str(root / "noise")]
    assert mn.main(argv) == 0
    return json.loads((root / "noise/noise_summary.json").read_text())


def test_masks_survive_their_file(tmp_path):
    rng = np.random.default_rng(0)
    masks = WindowMasks(rng.integers(0, 3, (13, 21)).astype(np.uint8), rng.integers(0, 900, (13, 21)), {7: 0.5, 2: 0.75},
                        rng.random((13, 21)) > 0.5)  # fmt: skip
    masks.save(tmp_path / "w.npz")
    back = WindowMasks.load(tmp_path / "w.npz")
    for name in ("semantic", "instance", "covered"):
        np.testing.assert_array_equal(getattr(back, name), getattr(masks, name))
    assert back.scores == masks.scores


def test_a_blind_network_misses_every_road(tmp_path, fake_model):
    params = write_project(tmp_path)
    project = LabelingProject.load(params)
    argv = ["--params", str(params), "--checkpoint", "x.pt", "--out-dir", str(tmp_path / "masks")]
    with pytest.raises(SystemExit, match="no finished"):
        plw.main(argv)
    label_window(project, "v2026", share=0.3)
    assert plw.main(argv) == 0
    assert 19 * 19 <= _Blank.crops <= 20 * 20  # half-tile steps over 10 x 10 tiles that do not divide the window evenly
    summary = _run(params, tmp_path)
    assert summary["windows"] == {"all": 1, "v2026": 1} and summary["labeled_windows_not_used"] == 0
    assert set(summary["features"]["pred"]["v2026"]["roads"]["status"]) <= {"missed", "not_measurable"}
    pred = [r for r in _rows(tmp_path / "noise/rows.csv") if r["source"] == "pred"]
    assert pred and all(r["instance_id"] == "0" and float(r["covered_m"]) == 0.0 for r in pred)

    # A second labeled window without imagery here stops the run instead of shrinking the sample.
    label_window(project, "v2016", share=0.3)
    with pytest.raises(SystemExit, match="v2016/block_.*fetch_occlusion_imagery"):
        plw.main(argv)
    assert _run(params, tmp_path)["labeled_windows_not_used"] == 1


@pytest.fixture()
def shifted(tmp_path) -> tuple[Path, float]:
    """The true masks moved ``SHIFT_PX`` columns east, plus one blob on no road; and the shift in meters."""
    params = write_project(tmp_path)
    project = LabelingProject.load(params)
    label_window(project, "v2026", share=0.3, mismatch={"35357": "wrong shape"})
    ((window, _),) = project.finished()
    grid = window_grid(window.bounds, [(t.a, t.e) for _, t in
                                       map(read_tile, project.imagery["v2026"].window(window).paths[:1])])  # fmt: skip
    truth = WindowGroundTruth({"v2026": project.streets_path}, GroundTruthBuilder(**project.rules.builder_kwargs()))
    label = truth.label(window, grid, 21)
    semantic, instance = (np.roll(a, SHIFT_PX, axis=1).astype(np.int32) for a in (label.semantic, label.instance))
    semantic[:, :SHIFT_PX] = instance[:, :SHIFT_PX] = 0
    free = np.argwhere((label.instance == 0) & (instance == 0))
    clear = next(p for p in free if p.min() > 60 and not instance[p[0] - 50 : p[0] + 50, p[1] - 50 : p[1] + 50].any())
    blob = (slice(clear[0] - 20, clear[0] + 20), slice(clear[1] - 40, clear[1] + 40))
    semantic[blob], instance[blob] = 1, 900
    path = tmp_path / "masks" / f"{window.key}.npz"
    path.parent.mkdir(parents=True)
    WindowMasks(semantic, instance, {900: 0.6}, np.ones(grid.shape, dtype=bool)).save(path)
    shift = truth.reference(window).frame.to_enu(window.bounds[1], window.bounds[0] + SHIFT_PX * grid.transform.a)
    return params, shift.east - truth.reference(window).frame.to_enu(window.bounds[1], window.bounds[0]).east


def test_a_known_shift_comes_back_as_the_noise(shifted, tmp_path):
    params, east_m = shifted
    summary = _run(params, tmp_path)
    assert summary["scale"] == "native_6cm" and 0.4 < east_m < 0.8

    roads = _rows(tmp_path / "noise/roads.csv")
    own, moved = ({r["segment_id"]: r for r in roads if (r["source"], r["status"]) == (source, "scored")}
                  for source in ("gt", "pred"))  # fmt: skip
    assert len(own) >= 8 and all(abs(float(r["offset_m"])) < 0.15 for r in own.values())
    # Without the sliver at the window's edge, which the shift clips. A road's normal points left of its
    # bearing, so a shift east is -cos(bearing) of it along the normal.
    unclipped = {k: r for k, r in moved.items() if float(r["width_iqr_m"]) < 1.0}
    assert len(unclipped) >= len(own) - 1
    for k, r in unclipped.items():
        shift = float(r["offset_m"]) - float(own[k]["offset_m"])
        assert shift == pytest.approx(-east_m * np.cos(np.radians(float(r["bearing_deg"]))), abs=0.05), r
        assert float(r["bearing_error_deg"]) == pytest.approx(float(own[k]["bearing_error_deg"]), abs=0.05), r
        assert abs(float(r["width_p75_rel_error"])) < 0.01 and int(r["n_width_samples"]) >= 5, r

    whole = [j for j in _rows(tmp_path / "noise/junctions.csv") if j["source"] == "pred" and j["status"] == "scored"]
    assert whole and all(j["state"] for j in whole)
    for j in whole:
        assert float(j["east_error_m"]) == pytest.approx(east_m, abs=0.1) and abs(float(j["north_error_m"])) < 0.1

    # The blob is the one false road, over the area looked at.
    (window,) = _rows(tmp_path / "noise/windows.csv")
    assert 15_000 < float(window["area_m2"]) < 30_000
    assert summary["false_per_km2"]["v2026"]["roads"] == pytest.approx(1e6 / float(window["area_m2"]), rel=1e-3)
    (false,) = [r for r in roads if r["status"] == "false_positive"]
    assert (false["segment_id"], false["score"]) == ("", "0.6")


def test_every_csj_row_is_listed_with_its_labeled_state(shifted, tmp_path):
    params, _ = shifted
    _run(params, tmp_path)
    project = LabelingProject.load(params)
    (block,) = project.windows
    labeled = {s.key: s for s in project.labeled("v2026", block).rows}
    rows = [r for r in _rows(tmp_path / "noise/rows.csv") if r["source"] == "pred"]
    assert {r["segment_id"] for r in rows} == {r.object_id for r in project.rows(block).rows}
    for r in rows:
        seen = labeled[r["segment_id"]]
        assert r["state"] == seen.state and float(r["covered_share"]) == pytest.approx(seen.share, abs=1e-4)
        assert float(r["clear_m"]) == pytest.approx(seen.visible_m, abs=0.1)
        assert (r["mismatch"] == "wrong shape") == (r["segment_id"] == "35357") == (r["map_error"] == "True")
    # The masks are whole, so a row in plain view is covered end to end by the detection of its road.
    long = [r for r in rows if float(r["clear_m"]) > 25 and float(r["edge_in_view_m"]) > 15]
    assert long and all(float(r["covered_m"]) > 0.8 * float(r["clear_m"]) for r in long)
