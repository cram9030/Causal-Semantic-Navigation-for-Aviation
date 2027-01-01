"""The imagery reader: native JPEG/PNG tiles and GeoTIFFs give the same pixels on the same grid."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_bounds

from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.reproject import reproject_tile_to_4326
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.data.imagery import check_native, find_tile, native_suffix, read_imagery_rgb, read_stored_tile, read_tile
from csnav.geometry.tile_grid import tile_bounds_3857, tile_grid
from csnav.trajectory.coverage import TileRef

TILE = (21, 813815, 338511)
STEM = "_".join(map(str, TILE))


def _bytes(suffix: str, mode: str = "RGB", size: int = 256, seed: int = 0) -> bytes:
    """A tile with structure in every channel, encoded as the server would."""
    rng = np.random.default_rng(seed)
    coarse = Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
    buf = io.BytesIO()
    coarse.resize((size, size), Image.BICUBIC).convert(mode).save(buf, format={".jpg": "JPEG", ".png": "PNG"}[suffix])
    return buf.getvalue()


def _geotiff(data: bytes, directory: Path) -> Path:
    """The tile as the pipeline used to store it."""
    path = directory / f"{STEM}.tif"
    reproject_tile_to_4326(data, Extent(*tile_bounds_3857(*TILE), wkid=3857)).to_geotiff(path)
    return path


@pytest.mark.parametrize(("suffix", "mode"), [(".jpg", "RGB"), (".jpg", "L"), (".png", "RGB"), (".png", "RGBA"), (".png", "L")])
def test_a_native_tile_reads_like_the_geotiff_made_from_it(tmp_path, suffix, mode):
    data = _bytes(suffix, mode)
    (tmp_path / f"{STEM}{suffix}").write_bytes(data)
    (tmp_path / "tif").mkdir()
    tif = _geotiff(data, tmp_path / "tif")
    rgb, transform = read_stored_tile(tmp_path, STEM)
    np.testing.assert_array_equal(rgb, read_imagery_rgb(tif))
    assert rgb.dtype == np.uint8 and rgb.std() > 10
    old, old_transform = read_tile(tif)
    np.testing.assert_array_equal(rgb, old)
    assert transform == old_transform


def test_a_native_tile_and_its_label_share_shape_and_transform(tmp_path):
    (tmp_path / f"{STEM}.jpg").write_bytes(_bytes(".jpg"))
    rgb, transform = read_stored_tile(tmp_path, STEM)
    grid = tile_grid(*TILE)
    label = GroundTruthBuilder().rasterize([], TileRef(*TILE, bounds=Extent(*grid.bounds)), grid.width, grid.height,
                                           grid.transform)  # fmt: skip
    assert rgb.shape[:2] == label.semantic.shape == (225, 283)
    assert transform == label.transform


def test_which_file_wins_when_a_tile_is_stored_more_than_once(tmp_path):
    assert find_tile(tmp_path, STEM) is None
    tif = _geotiff(_bytes(".jpg", seed=1), tmp_path)
    assert find_tile(tmp_path, STEM) == tif
    for suffix in (".png", ".jpg"):  # native before GeoTIFF, .jpg before .png
        path = tmp_path / f"{STEM}{suffix}"
        path.write_bytes(_bytes(suffix, seed=2))
        assert find_tile(tmp_path, STEM) == path
    np.testing.assert_array_equal(read_stored_tile(tmp_path, STEM)[0], read_tile(tmp_path / f"{STEM}.jpg")[0])


def test_a_missing_tile_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match=STEM):
        read_stored_tile(tmp_path, STEM)


def test_a_geotiff_must_be_in_wgs84(tmp_path):
    path = tmp_path / f"{STEM}.tif"
    with rasterio.open(path, "w", driver="GTiff", height=8, width=8, count=3, dtype="uint8", crs="EPSG:3857",
                       transform=from_bounds(0, 0, 1000, 1000, 8, 8)) as dst:  # fmt: skip
        dst.write(np.zeros((3, 8, 8), dtype="uint8"))
    with pytest.raises(ValueError, match="EPSG:3857"):
        read_tile(path)


def test_native_pixels_are_never_handed_out_without_reprojection(tmp_path):
    path = tmp_path / f"{STEM}.png"
    path.write_bytes(_bytes(".png"))
    with pytest.raises(ValueError, match="read_tile"):
        read_imagery_rgb(path)


def test_the_format_comes_from_the_content(tmp_path):
    assert native_suffix(_bytes(".jpg")) == check_native(_bytes(".jpg")) == ".jpg"
    assert native_suffix(_bytes(".png")) == check_native(_bytes(".png")) == ".png"
    for not_a_tile in (b"", b'{"error": {"code": 500}}', b"<html>"):
        with pytest.raises(ValueError, match="neither"):
            check_native(not_a_tile)
    with pytest.raises(ValueError, match="2 x 2"):
        check_native(_bytes(".png", size=2))
    (tmp_path / f"{STEM}.jpg").write_bytes(_bytes(".png"))
    with pytest.raises(ValueError, match="not a .jpg"):
        read_stored_tile(tmp_path, STEM)
