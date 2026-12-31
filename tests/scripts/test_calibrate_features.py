"""End-to-end ``scripts/calibrate_features.py`` on stitched windows (no torch: a fake per-tile segmenter)."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests.segmentation.test_windows import make_grid_dataset

ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location("calibrate_features", ROOT / "scripts" / "calibrate_features.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _params(tmp: Path, vintages: dict[str, str], **calibration) -> Path:
    if "train" not in vintages.values():  # the params loader needs one; it has no tiles in the manifest
        vintages = {**vintages, "v2025": "train"}
    params = {
        "ground_truth": {
            "output_dir": "gt",
            "default_width_m": 6.0,
            "intersection_radius_m": 3.0,
            "intersection_snap_m": 2.0,
            "label_sets": {"streets": {"streets_geojson": "streets.geojson", "level": 21}},
            "vintages": {v: {"imagery_dir": f"imagery/{v}", "label_set": "streets", "year": 2000 + i}
                         for i, v in enumerate(vintages)},
        },
        "segmentation": {
            "train_vintages": [v for v, r in vintages.items() if r == "train"],
            "holdout_vintages": [v for v, r in vintages.items() if r == "holdout"],
        },
        "causal_model": {
            "features": {"max_degree": 3},
            "calibration": {"map_windows_per_vintage": 1, "map_imagery_px": 64, "max_windows_per_vintage": 3,
                            **calibration},
        },
    }  # fmt: skip
    path = tmp / "params.yaml"
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    return path


def _run(tmp: Path, params: Path, manifest: Path, *extra: str) -> dict:
    out = tmp / "out"
    args = ["--params", str(params), "--manifest", str(manifest), "--out-dir", str(out), *extra]
    assert _load_script().main(args) == 0
    return json.loads((out / "width_summary.json").read_text())


def _rows(tmp: Path) -> list[dict[str, str]]:
    with (tmp / "out" / "width_records.csv").open() as fh:
        return list(csv.DictReader(fh))


def test_gt_pass_measures_whole_roads_on_stitched_windows(tmp_path):
    vintages = {"current": "train", "v2026": "holdout"}
    manifest, _, info = make_grid_dataset(tmp_path, vintages=vintages)
    summary = _run(tmp_path, _params(tmp_path, vintages), manifest)

    # One window per vintage (the only test block), 100 tiles each; GT only.
    assert summary["windows"] == 2 and summary["windows_per_vintage"] == {"current": 1, "v2026": 1}
    assert summary["tiles"] == 200 and summary["predictions"] is False
    rows = _rows(tmp_path)
    keys = {r["key"] for r in rows}
    assert keys == {f"{v}/block_{info['block'][0]}_{info['block'][1]}" for v in vintages}
    assert {r["role"] for r in rows} == {"test", "holdout"} and {r["source"] for r in rows} == {"gt"}
    # Each window: both roads measured whole (the long one spans ten tiles), not cut per tile.
    assert len(rows) == 4 and summary["accepted"] == 4
    long_st = [r for r in rows if r["name"] == "Long St"]
    assert all(float(r["length_px"]) > 250 and int(r["n_width_samples"]) > 50 for r in long_st)
    overall = next(g for g in summary["groups"] if g["vintage"] == "all" and g["statistic"] == "median")
    assert abs(overall["bias"]) < 0.05 and overall["rmse"] < 0.08

    # Both feature error tables, and their summary, against the CSJ geometry.
    with (tmp_path / "out" / "road_errors.csv").open() as fh:
        errors = list(csv.DictReader(fh))
    assert len(errors) == 4 and {e["status"] for e in errors} == {"scored"}
    assert all(float(e["offset_p95_m"]) < 0.5 and float(e["coverage"]) > 0.95 for e in errors)
    assert summary["features"]["gt"]["all"]["roads"]["status"] == {"scored": 4}
    assert (tmp_path / "out" / "intersection_errors.csv").read_text().startswith("key,vintage,source,status")

    assert summary["map_windows"] == 2
    page = (tmp_path / "out" / "feature_map.html").read_text()
    assert "leaflet" in page.lower() and "GT Stage A (2 roads" in page
    assert page.count("data:image/jpeg;base64,") == 2 and "window footprints" in page


class _FakePanoptic:
    def __init__(self, semantic, instance, scores):
        self.semantic, self.instance, self.scores = semantic, instance, scores


class _FakeModel:
    """An ideal per-tile segmenter on the synthetic imagery: class from red, instance from green, per tile only."""

    tiles_seen = 0

    def infer(self, images, score_thresh, mask_thresh, overlap_thresh):
        out = []
        for im in images:
            _FakeModel.tiles_seen += 1
            semantic = np.select([im[..., 0] > 175, im[..., 0] > 100], [1, 2], 0).astype(np.uint8)
            values, instance = np.unique(np.where(semantic > 0, im[..., 1].astype(np.int32), 0), return_inverse=True)
            instance = instance.reshape(semantic.shape).astype(np.int32) + (values[0] != 0)  # 1..n, 0 = background
            n = int(instance.max())
            out.append(_FakePanoptic(semantic, instance, {k: 0.9 for k in range(1, n + 1)}))
        return out


def test_prediction_pass_joins_instances_cut_by_tile_seams(tmp_path, monkeypatch):
    vintages = {"v2026": "holdout"}
    manifest, _, _ = make_grid_dataset(tmp_path, vintages=vintages)
    fake = types.ModuleType("csnav.segmentation.model")
    fake.Mask2FormerModel = type("Mask2FormerModel", (), {"load": staticmethod(lambda path: (_FakeModel(), {}))})
    monkeypatch.setitem(sys.modules, "csnav.segmentation.model", fake)
    _FakeModel.tiles_seen = 0

    summary = _run(tmp_path, _params(tmp_path, vintages), manifest, "--checkpoint", "fake.pt")
    assert summary["predictions"] is True and _FakeModel.tiles_seen == 100  # inference per tile, as trained
    pred = [r for r in _rows(tmp_path) if r["source"] == "pred"]
    # Without the seam join each road would be ~10 per-tile fragments, none with IoU > 0.5.
    assert sorted(r["name"] for r in pred) == ["Long St", "Short Ave"]
    assert all(float(r["iou"]) > 0.9 for r in pred)
    page = (tmp_path / "out" / "feature_map.html").read_text()
    assert "prediction Stage A (2 roads, 0 FP, 0 missed)" in page


class _ForgetfulModel(_FakeModel):
    """Misses everything in one fixed crop out of every 7."""

    def infer(self, images, *thresholds):
        start, out = _FakeModel.tiles_seen, super().infer(images, *thresholds)
        return [_FakePanoptic(p.semantic * 0, p.instance * 0, {}) if (start + i) % 7 == 3 else p for i, p in enumerate(out)]


@pytest.mark.parametrize("overlap", [0.0, 0.5])
def test_tile_overlap_setting_removes_breaks_at_tile_seams(tmp_path, monkeypatch, overlap):
    vintages = {"v2026": "holdout"}
    manifest, _, _ = make_grid_dataset(tmp_path, vintages=vintages)
    fake = types.ModuleType("csnav.segmentation.model")
    fake.Mask2FormerModel = type("Mask2FormerModel", (), {"load": staticmethod(lambda path: (_ForgetfulModel(), {}))})
    monkeypatch.setitem(sys.modules, "csnav.segmentation.model", fake)
    _FakeModel.tiles_seen = 0
    summary = _run(tmp_path, _params(tmp_path, vintages, tile_overlap=overlap), manifest, "--checkpoint", "fake.pt")
    assert _FakeModel.tiles_seen == (100 if overlap == 0 else 19 * 19)
    seams, roads = summary["tile_seams"], summary["features"]["pred"]["all"]["roads"]["status"]
    assert seams["tile_overlap"] == overlap and seams["seam_crossings"] > 0
    assert seams["inside_break_rate"] < 0.02
    if overlap == 0:
        assert seams["seam_break_rate"] > 0.1 and roads.get("piece", 0) >= 1 and "false_positive" not in roads
    else:
        assert seams["seam_break_rate"] < 0.02 and roads == {"scored": 2}


def test_incomplete_windows_are_skipped_and_an_empty_run_fails(tmp_path):
    vintages = {"v2026": "holdout"}
    manifest, _, _ = make_grid_dataset(tmp_path, vintages=vintages, drop=10)  # 10 % of the window missing
    with pytest.raises(SystemExit, match="skipped_incomplete"):
        _run(tmp_path, _params(tmp_path, vintages), manifest)
    summary = json.loads((tmp_path / "out" / "width_summary.json").read_text())
    assert summary["windows"] == 0 and summary["windows_skipped"] == {"skipped_incomplete": 1}

    # A lower coverage bar accepts it; the missing tiles are blanked in the label too.
    summary = _run(tmp_path, _params(tmp_path, vintages, min_window_coverage=0.85), manifest)
    assert summary["windows"] == 1


def test_a_window_holding_a_training_tile_is_never_used(tmp_path):
    vintages = {"v2026": "holdout"}
    manifest, _, _ = make_grid_dataset(tmp_path, vintages=vintages)
    lines = manifest.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["role"] = "train"  # corrupt one ring tile: the window must be rejected, not used
    manifest.write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")
    with pytest.raises(SystemExit, match="skipped_training_tiles"):
        _run(tmp_path, _params(tmp_path, vintages), manifest)
