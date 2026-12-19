"""Georeferenced raster pixels -> WGS84 and local ENU.

Rasters here are in WGS84 (EPSG:4326): ``transform`` is a rasterio affine from
pixel ``(col, row)`` corners to ``(lon, lat)`` degrees. Points are image
``(u, v)`` = (column, row) with integer pixel centres, so half a pixel is added
before the transform. Pixels are not square on the ground (cos(latitude)), so
metric work needs the 2x2 Jacobian, not one scale.

For camera images, which have no such transform, see `csnav.geometry.camera`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from rasterio.transform import Affine

from csnav.geometry.local_frame import LocalFrame


def pixels_to_lonlat(transform: Affine, points_px: Any) -> list[list[float]]:
    """``(N, 2)`` image ``(u, v)`` pixel centres -> ``[[lon, lat], ...]`` (WGS84 degrees) via ``transform``."""
    pts = np.asarray(points_px, dtype=float).reshape(-1, 2)
    x, y = pts[:, 0] + 0.5, pts[:, 1] + 0.5
    lon = transform.a * x + transform.b * y + transform.c
    lat = transform.d * x + transform.e * y + transform.f
    return np.column_stack([lon, lat]).tolist()


def pixels_to_enu(points_px: np.ndarray, transform: Affine, frame: LocalFrame) -> np.ndarray:
    """``(N, 2)`` image ``(u, v)`` pixel centres -> ``(N, 2)`` ENU meters in ``frame`` (``transform`` gives WGS84)."""
    out = []
    for u, v in np.asarray(points_px, dtype=float).reshape(-1, 2):
        lon, lat = transform @ (u + 0.5, v + 0.5)
        p = frame.to_enu(lat, lon)
        out.append((p.east, p.north))
    return np.array(out).reshape(-1, 2)


def pixel_jacobian_enu(transform: Affine, shape: tuple[int, int]) -> np.ndarray:
    """2x2 Jacobian d(east, north)/d(u, v) in meters per pixel at the raster centre.

    ``transform`` maps pixel (col, row) to WGS84 (lon, lat) degrees
    (rasterio convention); ``shape`` is ``(rows, cols)``. Linearised with
    one-pixel central differences in a `LocalFrame` anchored at the raster
    centre, so the metric math happens in ENU, never on raw degrees. Column 0
    is the image-right (``+u``) direction, column 1 image-down (``+v``).
    """
    rows, cols = shape
    uc, vc = cols / 2.0, rows / 2.0
    lon0, lat0 = transform @ (uc, vc)
    frame = LocalFrame(origin_lat=lat0, origin_lon=lon0)

    def enu(u: float, v: float) -> np.ndarray:
        lon, lat = transform @ (u, v)
        p = frame.to_enu(lat, lon)
        return np.array([p.east, p.north])

    du = (enu(uc + 1.0, vc) - enu(uc - 1.0, vc)) / 2.0
    dv = (enu(uc, vc + 1.0) - enu(uc, vc - 1.0)) / 2.0
    return np.column_stack([du, dv])


def equal_area_scale_m(jacobian: np.ndarray) -> float:
    """Side (m) of the square with one pixel's ground area, for a 2x2 meters-per-pixel ``jacobian``."""
    return float(math.sqrt(abs(np.linalg.det(jacobian))))
