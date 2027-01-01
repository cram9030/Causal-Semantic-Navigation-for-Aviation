"""Reading fetched imagery tiles as RGB arrays, whichever way they are stored.

The one reader for imagery pixels: training, evaluation, simulated frames and
the review pages all use it, so the model sees exactly what a person reviews.

A vintage's directory holds one file per tile, named ``{level}_{row}_{col}``
plus one of these suffixes:

* ``.jpg`` or ``.png`` - *native*: the bytes the server sent, unchanged, in Web
  Mercator (EPSG:3857) and without georeferencing. The tile's name says where
  it is. It is reprojected to WGS84 in memory each time it is read.
* ``.tif`` - a GeoTIFF that was reprojected to WGS84 when it was fetched, read
  as it is.

Either way the pixels are on the grid of `csnav.geometry.tile_grid`, the one
the labels use. If a tile is stored more than once, the first suffix in
`TILE_SUFFIXES` wins: native bytes are the original, a GeoTIFF is derived.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import Affine

from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.reproject import reproject_tile_to_4326
from csnav.geometry.tile_grid import TILE_PX, tile_bounds_3857

#: Suffixes of tiles stored as the server sent them, and the first bytes that identify each format.
NATIVE_SIGNATURES = {".jpg": b"\xff\xd8\xff", ".png": b"\x89PNG\r\n\x1a\n"}
#: Every suffix a tile can have, in the order they are looked for.
TILE_SUFFIXES = (*NATIVE_SIGNATURES, ".tif")


def native_suffix(data: bytes) -> str:
    """``.jpg`` or ``.png``, from the content of a tile the server sent; raises ``ValueError`` for anything else."""
    for suffix, signature in NATIVE_SIGNATURES.items():
        if data.startswith(signature):
            return suffix
    raise ValueError(f"neither a JPEG nor a PNG: starts with {data[:16]!r}")


def check_native(data: bytes) -> str:
    """The suffix to store a tile's bytes under; raises if they are not a whole 256 x 256 pixel image."""
    suffix = native_suffix(data)
    with Image.open(io.BytesIO(data)) as image:
        if image.size != (TILE_PX, TILE_PX):
            raise ValueError(f"expected {TILE_PX} x {TILE_PX} pixels, got {image.size[0]} x {image.size[1]}")
        image.load()  # Pillow, not GDAL: GDAL fills in what a truncated file lacks and only warns
    return suffix


def find_tile(imagery_dir: str | Path, stem: str) -> Path | None:
    """The file of tile ``stem`` (``{level}_{row}_{col}``) in ``imagery_dir``, or ``None`` if it has none."""
    for suffix in TILE_SUFFIXES:
        path = Path(imagery_dir) / f"{stem}{suffix}"
        if path.exists():
            return path
    return None


def read_tile(path: str | Path) -> tuple[np.ndarray, Affine]:
    """An imagery tile's ``(H, W, 3)`` uint8 RGB and its WGS84 transform (degrees), native or GeoTIFF."""
    path = Path(path)
    if path.suffix in NATIVE_SIGNATURES:
        data = path.read_bytes()
        if native_suffix(data) != path.suffix:
            raise ValueError(f"{path} is not a {path.suffix} file")
        bounds = tile_bounds_3857(*map(int, path.stem.split("_")))
        tile = reproject_tile_to_4326(data, Extent(*bounds, wkid=3857))
        return _to_rgb(tile.data[:3]), tile.transform
    with rasterio.open(path) as src:
        if str(src.crs) != "EPSG:4326":
            raise ValueError(f"{path} is {src.crs}, expected EPSG:4326")
        return _to_rgb(src.read(list(range(1, min(src.count, 3) + 1)))), src.transform


def read_stored_tile(imagery_dir: str | Path, stem: str) -> tuple[np.ndarray, Affine]:
    """`read_tile` of tile ``stem`` in ``imagery_dir``; raises ``FileNotFoundError`` if it has none."""
    path = find_tile(imagery_dir, stem)
    if path is None:
        raise FileNotFoundError(f"no imagery for tile {stem} in {imagery_dir} (looked for {', '.join(TILE_SUFFIXES)})")
    return read_tile(path)


def read_imagery_rgb(imagery_path: Path) -> np.ndarray:
    """A GeoTIFF's first up-to-3 bands as an (H, W, 3) uint8 array, on the file's own pixel grid.

    For GeoTIFFs only: a native tile's own grid is Web Mercator, so it has to go through `read_tile`.
    """
    if Path(imagery_path).suffix in NATIVE_SIGNATURES:
        raise ValueError(f"{imagery_path} is not in WGS84: read it with read_tile")
    with rasterio.open(imagery_path) as src:
        return _to_rgb(src.read(list(range(1, min(src.count, 3) + 1))))


def _to_rgb(data: np.ndarray) -> np.ndarray:
    """One to three ``(band, H, W)`` bands as (H, W, 3) uint8."""
    if data.shape[0] == 1:
        data = np.repeat(data, 3, axis=0)
    elif data.shape[0] == 2:
        data = np.concatenate([data, data[:1]], axis=0)
    if data.dtype != np.uint8:
        peak = float(data.max()) or 1.0
        data = (data.astype(np.float64) / peak * 255).astype(np.uint8)
    return np.moveaxis(data, 0, -1)
