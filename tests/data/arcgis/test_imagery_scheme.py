"""Finding an area's imagery tiles without asking a server."""

from __future__ import annotations

from itertools import islice

from csnav.data.arcgis.imagery_scheme import imagery_tile_info, imagery_tiles_covering
from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.tiles import tile_bounds
from csnav.geometry.tile_grid import tile_bounds_3857, tile_grid


def test_the_scheme_places_tiles_exactly_where_the_grid_rule_does():
    for tile in [(21, 813815, 338511), (21, 813824, 338520), (19, 203453, 84627)]:
        b = tile_bounds(imagery_tile_info(tile[0]), *tile)
        assert (b.xmin, b.ymin, b.xmax, b.ymax) == tile_bounds_3857(*tile)


def test_tiles_covering_an_aoi_row_by_row():
    west, south, _, _ = tile_grid(21, 813816, 338511).bounds  # WGS84 degrees
    _, _, east, north = tile_grid(21, 813815, 338513).bounds
    inset = 1e-7
    aoi = Extent(west + inset, south + inset, east - inset, north - inset)
    assert list(imagery_tiles_covering(aoi, 21)) == [(21, r, c) for r in (813815, 813816) for c in (338511, 338512, 338513)]


def test_a_large_aoi_is_not_listed_up_front():
    assert len(list(islice(imagery_tiles_covering(Extent(-125.0, 32.0, -114.0, 42.0), 21), 3))) == 3
