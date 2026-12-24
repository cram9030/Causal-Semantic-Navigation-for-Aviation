"""``scripts/simulate_flights.py`` end to end, and the Parquet track round trip."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from csnav.sim.track_io import read_tracks
from csnav.sim.tracks import WanderConfig, sample_track
from csnav.trajectory.config import load_scenario

ROOT = Path(__file__).resolve().parents[2]
SCENARIO = ROOT / "configs" / "scenarios" / "san_jose_dev_block.yaml"


def _script():
    spec = importlib.util.spec_from_file_location("simulate_flights", ROOT / "scripts" / "simulate_flights.py")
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


def _write_dem(path, bbox, value=25.0):
    from rasterio.transform import from_bounds

    from csnav.data.arcgis.reproject import ReprojectedTile
    from csnav.data.lidar import write_dem

    arr = np.full((1, 16, 16), value, dtype="float32")
    write_dem(ReprojectedTile(data=arr, transform=from_bounds(*bbox, 16, 16), crs="EPSG:4326", width=16, height=16), path)


def _params(tmp_path, dem_bbox):
    _write_dem(tmp_path / "dem.tif", dem_bbox)
    params = {
        "lidar": {"output": "dem.tif"},
        "vertical_datum": {"target_crs": "EPSG:10605", "epoch": 2026.0},
        "causal_model": {"sim": {
            "scenario": str(SCENARIO), "seed": 5, "n_tracks": 3, "dt_s": 2.0, "tube_radius_m": 45.0,
            "wander": {"cross_track_sigma_m": 8.0},
        }},
    }  # fmt: skip
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params))
    return tmp_path / "params.yaml"


def test_simulate_flights_round_trip(tmp_path, monkeypatch):
    params = _params(tmp_path, (-121.895, 37.335, -121.885, 37.342))
    out = tmp_path / "sim" / "tracks.parquet"
    summary = tmp_path / "sim" / "summary.json"
    script = _script()
    monkeypatch.setattr(script, "Navd88ToWgs84", _ShiftConverter)
    assert script.main(["--params", str(params), "--output", str(out), "--summary", str(summary)]) == 0

    info = json.loads(summary.read_text())
    assert info["tracks"] == 3 and info["tube_radius_m"] == 45.0

    stored = list(read_tracks(out, batch_size=7))
    assert len(stored) == info["slices"]
    assert info["vertical_crs"] == "test ellipsoid"
    # Flat 25 m NAVD88 DEM, converted to ellipsoidal heights before storage.
    assert all(s.ground_height_m == pytest.approx(-8.0) for s in stored)
    assert sorted({s.track for s in stored}) == [0, 1, 2]
    # Track 1 is exactly what the sampler yields for seed 5 + 1.
    sc = load_scenario(SCENARIO).with_tube_radius(45.0)
    direct = list(sample_track(sc.trajectory_set.primary, 2.0, WanderConfig(cross_track_sigma_m=8.0),
                               45.0, sc.conops.vertical_containment, 6))  # fmt: skip
    back = [s.truth for s in stored if s.track == 1]
    assert len(back) == len(direct)
    for a, b in zip(back, direct):
        assert a.state == b.state and a.attitude == b.attitude and a.arc_length_m == b.arc_length_m
        assert a.prediction.arc_length_m == b.prediction.arc_length_m
        assert np.allclose(a.prediction.covariance_enu, b.prediction.covariance_enu)
        assert a.prediction.sigma_lat_m == pytest.approx(45.0 / 2.4477, rel=1e-4)


def test_a_slice_outside_the_dem_fails_loudly(tmp_path, monkeypatch):
    params = _params(tmp_path, (-121.895, 37.335, -121.890, 37.342))  # west half only
    script = _script()
    monkeypatch.setattr(script, "Navd88ToWgs84", _ShiftConverter)
    with pytest.raises(ValueError, match="no ground elevation"):
        script.main(["--params", str(params), "--output", str(tmp_path / "t.parquet")])


def test_unknown_sim_keys_are_rejected(tmp_path):
    (tmp_path / "params.yaml").write_text(yaml.safe_dump({"causal_model": {"sim": {"scenario": "x", "bogus": 1}}}))
    with pytest.raises(ValueError):
        _script().main(["--params", str(tmp_path / "params.yaml"), "--output", str(tmp_path / "t.parquet")])
