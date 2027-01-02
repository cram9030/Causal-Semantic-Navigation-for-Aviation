"""The tile grid rule against real stored tiles: every other raster test relies on it."""

from __future__ import annotations

from pathlib import Path

import pytest
import rasterio

from csnav.geometry.tile_grid import TILE_PX, resolution_3857, tile_bounds_3857, tile_grid

IMAGERY = Path(__file__).resolve().parents[1] / "fixtures" / "san_jose_imagery"


def test_grid_is_bit_exact_for_every_real_tile():
    """The fixtures were reprojected from the server's own ``tileInfo``; ``==`` on floats is deliberate."""
    paths = sorted(IMAGERY.glob("v20*/*.tif"))
    assert len(paths) == 200
    for path in paths:
        grid = tile_grid(*map(int, path.stem.split("_")))
        with rasterio.open(path) as src:
            assert (grid.width, grid.height) == (src.width, src.height), path
            assert tuple(grid.transform) == tuple(src.transform), path
            assert grid.bounds == tuple(src.bounds), path


def test_levels_are_exact_doublings():
    assert resolution_3857(21) == 0.07464553541190416
    assert resolution_3857(19) == 0.29858214164761665
    xmin, ymin, xmax, ymax = tile_bounds_3857(0, 0, 0)  # EPSG:3857 meters: one tile covers the world
    assert (xmax - xmin, ymax - ymin) == pytest.approx((2 * 20037508.342787,) * 2, abs=1.0)
    assert xmax - xmin == TILE_PX * resolution_3857(0)


@pytest.mark.parametrize("tile", [(-1, 0, 0), (2, 4, 0), (2, 0, 4), (2, -1, 0)])
def test_a_tile_outside_the_scheme_is_refused(tile):
    with pytest.raises(ValueError, match="no tile"):
        tile_grid(*tile)
