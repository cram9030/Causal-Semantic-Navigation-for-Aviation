"""The tile scheme of San Jose's imagery services, built from the constants that `csnav.geometry.tile_grid` owns.

For finding which tiles cover an area without asking a server. The tile math
itself is `csnav.data.arcgis.tiles`, the same code that a service's own
``tileInfo`` goes through when imagery is fetched.
"""

from __future__ import annotations

from collections.abc import Iterator

from csnav.data.arcgis.models import Extent, LevelOfDetail, TileInfo
from csnav.data.arcgis.projections import extent_4326_to_3857
from csnav.data.arcgis.tiles import tiles_covering_extent
from csnav.geometry.tile_grid import ORIGIN_X, ORIGIN_Y, TILE_PX, resolution_3857


def imagery_tile_info(level: int) -> TileInfo:
    """The services' `TileInfo` with ``level`` as its only level (EPSG:3857 meters)."""
    resolution = resolution_3857(level)
    lod = LevelOfDetail(level=level, resolution=resolution, scale=resolution * 96.0 / 0.0254)
    return TileInfo(rows=TILE_PX, cols=TILE_PX, image_format="MIXED", origin_x=ORIGIN_X, origin_y=ORIGIN_Y,
                    wkid=3857, lods=(lod,))  # fmt: skip


def imagery_tiles_covering(aoi: Extent, level: int) -> Iterator[tuple[int, int, int]]:
    """Every ``(level, row, col)`` touching ``aoi`` (WGS84 degrees), row by row, one at a time."""
    for row, col in tiles_covering_extent(imagery_tile_info(level), level, extent_4326_to_3857(aoi)):
        yield level, row, col
