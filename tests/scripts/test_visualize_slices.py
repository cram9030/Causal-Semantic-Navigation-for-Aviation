"""``build_sim_manifests.py`` and ``visualize_slices.py`` (V4, step-5 scope) end to end on a synthetic grid."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from csnav.sim.streets import GridSpec, synthetic_streets
from csnav.trajectory.manifest import ManifestBundle

ROOT = Path(__file__).resolve().parents[2]
SCENARIO = ROOT / "configs" / "scenarios" / "san_jose_dev_block.yaml"
BBOX = (-121.9, 37.33, -121.88, 37.347)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ShiftConverter:
    """Stands in for Navd88ToWgs84 (no GEOID18 grid needed): ellipsoidal = NAVD88 - 33 m."""

    target_name = "test ellipsoid"

    def __init__(self, config=None):
        self.config = config

    def ellipsoidal_height(self, lon, lat, h):
        return h - 33.0


def _world(tmp_path: Path, view: dict) -> Path:
    from tests.scripts.test_simulate_flights import _write_dem

    _write_dem(tmp_path / "dem.tif", BBOX)
    streets = synthetic_streets(37.3385, -121.89, GridSpec(half_extent_m=700.0, block_m=110.0, rotation_deg=8.0))
    fc = {"type": "FeatureCollection", "features": [s.to_geojson_feature() | {"id": s.object_id} for s in streets]}
    for feature, s in zip(fc["features"], streets):
        feature["properties"] = dict(feature["properties"], OBJECTID=s.object_id)
    (tmp_path / "streets.geojson").write_text(json.dumps(fc))
    params = {
        "lidar": {"output": "dem.tif"},
        "streets": {"output": "streets.geojson"},
        "vertical_datum": {"target_crs": "EPSG:10605", "epoch": 2026.0},
        "ground_truth": {"default_width_m": 6.0, "intersection_radius_m": 3.0, "intersection_snap_m": 2.0},
        "causal_model": {
            "sim": {"scenario": str(SCENARIO), "seed": 3, "n_tracks": 2, "dt_s": 2.0, "tube_radius_m": None,
                    "wander": {"cross_track_sigma_m": 10.0}},
            "slice_view": view,
            "calibration": {"min_width_samples": 5},
            "output": {"sim_dir": "sim", "features_dir": "out"},
        },
    }  # fmt: skip
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params))
    return tmp_path / "params.yaml"


@pytest.fixture
def run(tmp_path, monkeypatch):
    def go(view: dict):
        params = _world(tmp_path, view)
        for name in ("simulate_flights", "build_sim_manifests", "visualize_slices"):
            module = _script(name)
            monkeypatch.setattr(module, "Navd88ToWgs84", _ShiftConverter)
            argv = ["--params", str(params)]
            if name == "simulate_flights":
                argv += ["--output", str(tmp_path / "sim" / "tracks.parquet")]
            elif name == "build_sim_manifests":
                argv += ["--output", str(tmp_path / "sim" / "manifests.json")]
            else:
                argv += ["--map", str(tmp_path / "out" / "v4.html"), "--records", str(tmp_path / "out" / "v4.csv"),
                         "--summary", str(tmp_path / "out" / "v4.json")]  # fmt: skip
            assert module.main(argv) == 0
        return tmp_path

    return go


def test_manifest_is_pinned_at_the_simulated_tube_radius(run):
    out = run({"tracks": [0], "every_n_slices": 25, "max_slices": 2})
    bundle = ManifestBundle.load(out / "sim" / "manifests.json")
    assert bundle.manifests and {m.tube_radius for m in bundle.manifests} == {60.0}  # the dev scenario's radius
    assert all(m.candidate_roads for m in bundle.manifests)


def test_v4_page_records_and_summary_on_oracle_frames(run):
    out = run({"tracks": [0, 1], "every_n_slices": 5, "max_slices": 4, "segmenter": "oracle", "image_px": 320})
    summary = json.loads((out / "out" / "v4.json").read_text())
    assert summary["slices"] == 4 and summary["segmenter"] == "oracle"
    # Oracle frames, tracks wandering ~10 m inside a 60 m tube: N2 returns every road the camera sees.
    assert summary["n2_recall"] == {"roads": 1.0, "intersections": 1.0}
    assert summary["false_positives"] == 0
    # After removing the exact flat-ground effect of x̂_t's error, what is left is Stage A's own error.
    assert abs(summary["road_width_error"]["median"]) < 0.05
    assert summary["road_offset_residual_m"]["rms"] < 0.5
    assert summary["road_bearing_error_deg"]["p90_abs"] < 2.0
    assert summary["intersection_position_residual_m"]["median"] < 0.5
    rows = list(csv.DictReader((out / "out" / "v4.csv").open()))
    assert len(rows) == summary["roads_observed"] + summary["intersections_observed"]
    assert {r["status"] for r in rows} == {"matched"}
    page = (out / "out" / "v4.html").read_text()
    assert "csnavWindowSelector" in page and "data:image/jpeg;base64," in page
    assert "N2 candidate road" in page and "N3 through x_t" in page  # (x̂ is JSON-escaped in the page)
    assert "openstreetmap" not in page.lower()


#: Two manifest junctions closer than this (meters) are treated as one place on the ground. The grid's
#: diagonal crosses a few grid streets 4-7 m from a junction: the labels draw two overlapping discs there,
#: and Stage A measures a fragment of each, so their leg counts are not a test of either side.
NEAR_COINCIDENT_M = 10.0


def _near_coincident(manifests_path: Path) -> set[str]:
    """Space-joined segment ids of every manifest junction within NEAR_COINCIDENT_M of another one."""
    import numpy as np

    from csnav.geometry.local_frame import LocalFrame

    frame = LocalFrame(37.3385, -121.89)
    junctions = {}
    for manifest in ManifestBundle.load(manifests_path).manifests:
        for j in manifest.intersections:
            p = frame.to_enu(j.lat, j.lon)
            junctions[" ".join(j.segment_ids)] = np.array([p.east, p.north])
    return {a for a, pa in junctions.items()
            if any(a != b and np.linalg.norm(pa - pb) < NEAR_COINCIDENT_M for b, pb in junctions.items())}  # fmt: skip


def test_whole_junctions_show_the_manifest_leg_count(run):
    """N3 Stage A's leg count equals the manifest's L_j at every junction the frame shows whole.

    Six slices, so track 1 slice 5 is included: the diagonal runs straight through a grid junction there,
    unsplit, making six legs from five segment ids - the case `len(segment_ids)` got wrong.
    """
    out = run({"tracks": [0, 1], "every_n_slices": 5, "max_slices": 6, "segmenter": "oracle", "image_px": 320})
    rows = [r for r in csv.DictReader((out / "out" / "v4.csv").open()) if r["kind"] == "intersection"]
    near = _near_coincident(out / "sim" / "manifests.json")
    whole = [r for r in rows if r["status"] == "matched" and r["cut"] == "False"]
    compared = [r for r in whole if r["landmark_id"] not in near]

    six = [r for r in compared if (r["track"], r["index"]) == ("1", "5") and r["landmark_id"] == "273 274 367 91 92"]
    assert [(r["legs"], r["expected_legs"]) for r in six] == [("6", "6")]
    mismatched = [(r["track"], r["index"], r["landmark_id"], r["legs"], r["expected_legs"])
                  for r in compared if r["legs"] != r["expected_legs"]]  # fmt: skip
    assert not mismatched
    assert len(compared) >= 10
    # The exemption stays narrow: only the near-coincident junctions, and fewer of them than compared ones.
    exempt = {r["landmark_id"] for r in whole} & near
    assert exempt and len(exempt) < len({r["landmark_id"] for r in compared})


def test_unknown_view_keys_are_rejected(tmp_path, monkeypatch):
    params = _world(tmp_path, {"slices": 3})
    module = _script("visualize_slices")
    with pytest.raises(ValueError, match="slice_view"):
        module.main(["--params", str(params), "--map", str(tmp_path / "x.html")])
