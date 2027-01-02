"""The fetch scripts against the real servers, on a few tiles (on request; ``uv run pytest -m live``).

Catches what recorded responses cannot: a moved service, a changed field, or a
re-tiled cache.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from csnav.data.arcgis.streets import segments_from_geojson
from csnav.data.imagery import read_tile
from csnav.data.lidar import DemRaster
from tests.integration.conftest import IMAGERY, run_script

pytestmark = pytest.mark.live

#: Inside four neighbouring level-21 tiles of the committed imagery (WGS84 degrees: min lon, min lat, max lon, max lat).
BBOX = (-121.88990, 37.33570, -121.88980, 37.33580)

#: The whole ~150 m fixture window, so that streets cross it.
WINDOW = (-121.8907, 37.3351, -121.8890, 37.3364)


def test_imagery_matches_the_committed_tiles(tmp_path, monkeypatch):
    run_script(monkeypatch, "fetch_historic_imagery", "--bbox", *BBOX, "--output-dir", tmp_path,
               "--name-contains", "DPW_ImageryCached2025", "--level", 21)  # fmt: skip
    tiles = list((tmp_path / "DPW_ImageryCached2025").glob("21_*"))
    assert tiles
    for path in tiles:
        (live, live_grid), (stored, stored_grid) = read_tile(path), read_tile(IMAGERY / "v2025" / f"{path.stem}.tif")
        assert live.shape == stored.shape and live_grid == stored_grid
        assert np.abs(live.astype(int) - stored).mean() < 8  # JPEG loss is ~2-3 grey levels


def test_streets_still_carry_the_fields_the_labels_read(tmp_path, monkeypatch):
    out = tmp_path / "streets.geojson"
    run_script(monkeypatch, "fetch_csj_streets", "--bbox", *WINDOW, "--output", out)
    raw = json.loads(out.read_text(encoding="utf-8"))
    segments = segments_from_geojson(raw)
    assert segments
    assert any(s.attributes.get("FOCWIDTH") for s in segments)
    assert all("FULLNAME" in s.attributes for s in segments)


def test_elevation_is_navd88_and_plausible(tmp_path, monkeypatch):
    out = tmp_path / "dem.tif"
    run_script(monkeypatch, "fetch_lidar_elevation", "--bbox", *BBOX, "--output", out, "--width", 32, "--height", 32)
    lon, lat = (BBOX[0] + BBOX[2]) / 2, (BBOX[1] + BBOX[3]) / 2
    live = DemRaster.open(out).orthometric_height_m(lon, lat)  # refuses a DEM without its vertical datum
    stored = DemRaster.open(IMAGERY / "dem.tif").orthometric_height_m(lon, lat)
    assert live == pytest.approx(stored, abs=0.5)  # meters
