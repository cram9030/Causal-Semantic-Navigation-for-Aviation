"""NAVD88 -> WGS84 ellipsoidal height conversion (csnav.geometry.vertical).

Tests that need the GEOID18 grid skip when it is not installed
(``uv run pyproj sync --file us_noaa_g2018u0``); the guards that must fire
*without* it run everywhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import datadir

from csnav.geometry import vertical
from csnav.geometry.vertical import (
    GEOID18_GRID,
    Navd88ToWgs84,
    OrthometricGround,
    VerticalDatumConfig,
    VerticalDatumError,
)

# AOI centre and its 3DEP (NAVD88) value, as read from the live service.
LON, LAT, H_NAVD88 = -121.89, 37.3385, 24.7839


def _grid_path() -> Path | None:
    for d in [datadir.get_user_data_dir(), *datadir.get_data_dir().split(":")]:
        p = Path(d) / GEOID18_GRID
        if p.exists():
            return p
    return None


needs_grid = pytest.mark.skipif(_grid_path() is None, reason=f"{GEOID18_GRID} not installed (pyproj sync)")


@needs_grid
def test_geoid_step_matches_the_ngs_grid_value():
    """h_NAD83 = H + N, with N read straight from the GEOID18 grid file (nearest node)."""
    conv = Navd88ToWgs84()
    _, _, h_nad83 = conv._geoid.transform(LON, LAT, H_NAVD88)
    with rasterio.open(_grid_path()) as grid:  # longitudes stored 0..360
        n = float(next(grid.sample([(LON + 360.0, LAT)]))[0])
    assert n == pytest.approx(-32.6, abs=0.1)
    assert h_nad83 == pytest.approx(H_NAVD88 + n, abs=0.05)


@needs_grid
def test_aoi_centre_converts_to_about_minus_8_m_ellipsoidal():
    conv = Navd88ToWgs84()
    h = conv.ellipsoidal_height(LON, LAT, H_NAVD88)
    assert isinstance(h, float)
    # GEOID18 (-32.62 m) plus NAD83(2011) -> WGS 84 (G2296) (~-0.52 m).
    assert h == pytest.approx(-8.36, abs=0.05)
    assert conv.target_name == "WGS 84 (G2296)"


@needs_grid
def test_arrays_match_scalars():
    conv = Navd88ToWgs84()
    lons, lats, hs = np.array([LON, -121.88]), np.array([LAT, 37.34]), np.array([H_NAVD88, 0.0])
    out = conv.ellipsoidal_height(lons, lats, hs)
    assert out.shape == (2,)
    for i in range(2):
        assert out[i] == pytest.approx(conv.ellipsoidal_height(lons[i], lats[i], hs[i]), abs=1e-9)


@needs_grid
def test_outside_geoid_coverage_raises():
    with pytest.raises(VerticalDatumError):
        Navd88ToWgs84().ellipsoidal_height(0.0, 0.0, 1.0)


def test_missing_grid_raises_instead_of_a_ballpark_passthrough(monkeypatch):
    """Without the required grid PROJ would silently return the height unchanged; we refuse."""
    monkeypatch.setattr(vertical, "GEOID18_GRID", "us_noaa_not_a_real_grid.tif")
    with pytest.raises(VerticalDatumError, match="pyproj sync"):
        Navd88ToWgs84()


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:6319", "EPSG:9755"])
def test_target_must_be_a_wgs84_geographic_3d_crs(crs):
    # EPSG:4326 / 9755 are 2D (no height axis); EPSG:6319 is NAD83(2011) on GRS80.
    with pytest.raises(VerticalDatumError):
        Navd88ToWgs84(VerticalDatumConfig(target_crs=crs))


def test_wgs84_datum_ensemble_is_refused():
    """EPSG:4979 passes the 3D and ellipsoid checks, but PROJ reaches it with a null 2 m transform."""
    with pytest.raises(VerticalDatumError, match="datum ensemble"):
        Navd88ToWgs84(VerticalDatumConfig(target_crs="EPSG:4979"))


@needs_grid
def test_frame_step_worse_than_the_accuracy_limit_is_refused(monkeypatch):
    # The G2296 Helmert chain is rated 0.01 m; a tighter limit must reject it rather than pass it through.
    monkeypatch.setattr(vertical, "MAX_FRAME_ACCURACY_M", 0.001)
    with pytest.raises(VerticalDatumError, match="accuracy"):
        Navd88ToWgs84()


@needs_grid
def test_another_wgs84_realization_keeps_the_frame_shift():
    """G2139 and G2296 agree to a centimetre; both differ from the plain NAD83(2011) height by ~0.5 m."""
    g2296 = Navd88ToWgs84().ellipsoidal_height(LON, LAT, H_NAVD88)
    g2139 = Navd88ToWgs84(VerticalDatumConfig(target_crs="EPSG:9754")).ellipsoidal_height(LON, LAT, H_NAVD88)
    _, _, h_nad83 = Navd88ToWgs84()._geoid.transform(LON, LAT, H_NAVD88)
    assert g2139 == pytest.approx(g2296, abs=0.01)
    assert g2296 - h_nad83 == pytest.approx(-0.52, abs=0.1)


def test_config_from_dict():
    assert VerticalDatumConfig.from_dict(None) == VerticalDatumConfig()
    cfg = VerticalDatumConfig.from_dict({"target_crs": "EPSG:10605", "epoch": "2025.5"})
    assert cfg.epoch == 2025.5
    with pytest.raises(ValueError):
        VerticalDatumConfig.from_dict({"geoid": "x"})


class _ShiftConverter:
    def ellipsoidal_height(self, lon, lat, h):
        return h - 33.0


def test_orthometric_ground_converts_and_passes_none_through():
    lookup = {(1.0, 2.0): 25.0}
    ground = OrthometricGround(lambda lon, lat: lookup.get((lon, lat)), _ShiftConverter())
    assert ground.ellipsoidal_height_m(1.0, 2.0) == pytest.approx(-8.0)
    assert ground.ellipsoidal_height_m(0.0, 0.0) is None
    assert isinstance(ground, vertical.EllipsoidalGround)
