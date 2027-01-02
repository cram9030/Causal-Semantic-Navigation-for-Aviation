"""The pixel grid of an imagery tile, computed from its ``(level, row, col)``.

One rule for every raster of a tile: the reprojected imagery
(`csnav.data.arcgis.reproject`, `csnav.data.imagery`) and the ground-truth
labels (``scripts/build_ground_truth.py``) both take their size and transform
from here, so they line up pixel for pixel without one being read from the
other.

**Frames.** A tile is a square in Web Mercator (EPSG:3857). Its raster is in
WGS84 (EPSG:4326, degrees), on the grid GDAL chooses for that square. EPSG:3857
"meters" are stretched by 1 / cos(latitude); they are not ground distances, so
nothing here measures anything.

**The constants are the ones San Jose's imagery services publish** in their
``tileInfo``. For level 21 the result is bit-exact against stored tiles. The
2011 vintage (level 19) publishes 0.298582141647617, which moves its grid by
6e-8 px. Other tile schemes in this repository use slightly different
constants, up to 0.06 px away: never use those for a raster grid
(``docs/INTEGRATION_PLAN.md`` §7.0).
"""

from __future__ import annotations

from dataclasses import dataclass

from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform

#: Tile edge in pixels, as served (EPSG:3857).
TILE_PX = 256
#: North-west corner of tile (0, 0) at every level, EPSG:3857 meters.
ORIGIN_X, ORIGIN_Y = -20037508.342787, 20037508.342787
#: EPSG:3857 meters per pixel at level 21. Each level down doubles it exactly.
LEVEL_21_RESOLUTION = 0.07464553541190416

SRC_CRS, DST_CRS = "EPSG:3857", "EPSG:4326"

Bounds = tuple[float, float, float, float]


@dataclass(frozen=True)
class RasterGrid:
    """A north-up WGS84 pixel grid. ``transform`` maps pixel (col, row) corners to (lon, lat) degrees."""

    width: int  # pixels
    height: int  # pixels
    transform: Affine

    @property
    def bounds(self) -> Bounds:
        """``(min_lon, min_lat, max_lon, max_lat)`` in degrees: the same numbers rasterio gives for the raster."""
        t = self.transform
        return t.c, t.f + t.e * self.height, t.c + t.a * self.width, t.f


def resolution_3857(level: int) -> float:
    """EPSG:3857 meters per pixel at ``level``."""
    return LEVEL_21_RESOLUTION * 2.0 ** (21 - level)


def tile_bounds_3857(level: int, row: int, col: int) -> Bounds:
    """``(xmin, ymin, xmax, ymax)`` of a tile in EPSG:3857 meters; row 0 is the northernmost.

    The arithmetic follows `csnav.data.arcgis.tiles.tile_bounds` step by step:
    another order of operations rounds differently, and the grid would no
    longer be bit-exact.
    """
    if level < 0 or not (0 <= row < 2**level and 0 <= col < 2**level):
        raise ValueError(f"no tile {level}/{row}/{col} in the Web Mercator scheme")
    size = TILE_PX * resolution_3857(level)
    xmin = ORIGIN_X + col * size
    ymax = ORIGIN_Y - row * size
    return xmin, ymax - size, xmin + size, ymax


def wgs84_grid(bounds_3857: Bounds, width: int, height: int) -> RasterGrid:
    """The WGS84 grid that a ``width`` x ``height`` pixel image of ``bounds_3857`` (meters) is warped onto."""
    transform, dst_width, dst_height = calculate_default_transform(SRC_CRS, DST_CRS, width, height, *bounds_3857)
    return RasterGrid(dst_width, dst_height, transform)


def tile_grid(level: int, row: int, col: int) -> RasterGrid:
    """The WGS84 grid of one imagery tile and of its label."""
    return wgs84_grid(tile_bounds_3857(level, row, col), TILE_PX, TILE_PX)
