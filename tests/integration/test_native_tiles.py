"""The pipeline on natively stored tiles: the committed San Jose window as the JPEGs the server would send."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

from csnav.data.imagery import read_tile
from csnav.geometry.camera import Attitude, Camera
from csnav.geometry.fov import FieldOfView
from csnav.geometry.tile_grid import TILE_PX, tile_bounds_3857
from csnav.segmentation.config import load_params
from csnav.segmentation.dataset import load_tile
from csnav.segmentation.splits import iter_tile_records
from csnav.segmentation.windows import CalibrationWindow, cells_bounds, iter_window_tiles
from csnav.sim.frames import TileMosaic, camera_view, render_imagery_frame
from csnav.trajectory.waypoints import Waypoint
from tests.integration.conftest import COLS, IMAGERY, ROWS, run_script

pytestmark = pytest.mark.xdist_group("real_imagery")


@pytest.fixture(scope="module")
def native_dir(tmp_path_factory) -> Path:
    """``v2026`` warped back to Web Mercator and saved as JPEG; one tile in five as PNG, like a MIXED cache."""
    out = tmp_path_factory.mktemp("native") / "v2026"
    out.mkdir()
    for k, path in enumerate(sorted((IMAGERY / "v2026").glob("*.tif"))):
        rgb, transform = read_tile(path)
        warped = np.zeros((3, TILE_PX, TILE_PX), dtype=np.uint8)
        bounds = tile_bounds_3857(*map(int, path.stem.split("_")))
        reproject(np.moveaxis(rgb, -1, 0), warped, src_transform=transform, src_crs="EPSG:4326",
                  dst_transform=from_bounds(*bounds, TILE_PX, TILE_PX), dst_crs="EPSG:3857",
                  resampling=Resampling.bilinear)  # fmt: skip
        image = Image.fromarray(np.moveaxis(warped, 0, -1))
        image.save(out / f"{path.stem}.png") if k % 5 == 0 else image.save(out / f"{path.stem}.jpg", quality=95)
    return out


@pytest.fixture(scope="module")
def native_params(real_project, native_dir):
    """The project's parameters with the held-out vintage read from the native tiles."""
    params = load_params(real_project / "params.yaml")
    return replace(params, vintages={**params.vintages, "v2026": replace(params.vintages["v2026"], imagery_dir=native_dir)})


def test_the_split_does_not_depend_on_how_tiles_are_stored(real_project, native_params):
    def records(params):
        return sorted((r.to_dict() for r in iter_tile_records(params)), key=lambda r: (r["vintage"], r["stem"]))

    assert records(native_params) == records(load_params(real_project / "params.yaml"))


def test_training_tiles_and_windows_line_up_with_the_labels(native_params):
    records = [r for r in iter_tile_records(native_params) if r.vintage == "v2026"]
    for record in records[::10]:
        image, label = load_tile(record, native_params.vintages)  # raises when they are not pixel-aligned
        geotiff, transform = read_tile(IMAGERY / "v2026" / f"{record.stem}.tif")
        assert label.transform == transform
        assert np.abs(image.astype(int) - geotiff).mean() < 8  # grey levels: resampled twice and re-encoded

    cells = (ROWS[0], ROWS[-1], COLS[0], COLS[-1])
    window = CalibrationWindow("v2026", (0, 0), cells, cells_bounds(cells, 21), 0.0, tiles=tuple(records))
    tiles = list(iter_window_tiles(window, native_params.vintages["v2026"].imagery_dir))
    assert [rec.stem for rec, _, _ in tiles] == [r.stem for r in records]


def test_camera_frames_read_native_tiles(native_dir, window_bounds):
    b = window_bounds
    camera = Camera(FieldOfView(horizontal_deg=60.0, vertical_deg=45.0), image_width_px=256, image_height_px=184)
    view = camera_view(camera, Waypoint((b.ymin + b.ymax) / 2, (b.xmin + b.xmax) / 2, 52.0), Attitude(0.0, 0.0, 30.0), -8.4)
    native, covered = render_imagery_frame(TileMosaic(native_dir, 21), view)
    geotiff, _ = render_imagery_frame(TileMosaic(IMAGERY / "v2026", 21), view)
    assert covered.all()
    assert np.abs(native.astype(int) - geotiff).mean() < 10


def test_the_review_gallery_shows_native_tiles(real_project, native_dir, tmp_path, monkeypatch):
    run_script(monkeypatch, "visualize_ground_truth", "--labels-dir", real_project / "data/ground_truth/streets_current_l21",
               "--imagery-dir", native_dir, "--gallery-dir", tmp_path / "gallery", "--sample", 4)  # fmt: skip
    assert (tmp_path / "gallery/index.html").read_text(encoding="utf-8").count('"stem":') == 4
