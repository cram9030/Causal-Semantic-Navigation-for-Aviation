"""Real San Jose calibration windows for tests (``tests/fixtures/san_jose_windows.json``).

Street geometry, recorded widths and imagery tile grids are the real ones, so
tests meet what synthetic ribbons never show: tile bounds that miss the window
grid by a fraction of a pixel, non-square WGS84 pixels, streets at ~30 degrees
to the raster, skewed and cut junctions, a curved road, and widths that change
along a street. Rebuilt by ``tests/fixtures/make_san_jose_windows.py``.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rasterio.transform import Affine

from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.streets import StreetSegment
from csnav.data.ground_truth.labels import PanopticLabel
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.segmentation.reference import WindowReference, build_reference
from csnav.segmentation.windows import WindowGrid, window_grid
from csnav.trajectory.coverage import TileRef

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "san_jose_windows.json"
NAMES = ("cut_junction", "skewed_cross", "dense_downtown", "split_widths", "curved_road")


@dataclass(frozen=True)
class RealWindow:
    """One window: its label on the real pixel grid, its reference, and its tiles as ``(transform, rows, cols)``."""

    name: str
    grid: WindowGrid
    tiles: tuple[tuple[Affine, int, int], ...]
    label: PanopticLabel
    reference: WindowReference


@functools.lru_cache(maxsize=None)
def real_window(name: str) -> RealWindow:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))["windows"][name]
    bounds = tuple(raw["bounds"])
    streets = [
        StreetSegment(s["object_id"], tuple(tuple(tuple(p) for p in part) for part in s["parts"]), s["attributes"])
        for s in raw["streets"]
    ]
    tiles = tuple((Affine(a, 0.0, c, 0.0, e, f), rows, cols) for a, c, e, f, cols, rows in raw["tiles"])
    grid = window_grid(bounds, [(t.a, t.e) for t, _, _ in tiles])
    builder = GroundTruthBuilder()
    tile = TileRef(level=21, row=0, col=0, bounds=Extent(*bounds))
    label = builder.rasterize(streets, tile, grid.width, grid.height, grid.transform)
    label.semantic.setflags(write=False)  # cached: shared between tests
    label.instance.setflags(write=False)
    return RealWindow(name, grid, tiles, label, build_reference(builder, streets, bounds))


def pixels_to_enu(window: RealWindow, points_px: np.ndarray) -> np.ndarray:
    """``(N, 2)`` image ``(u, v)`` pixel centres -> ENU meters in the window reference's frame."""
    out = []
    for u, v in np.asarray(points_px, dtype=float).reshape(-1, 2):
        lon, lat = window.grid.transform @ (u + 0.5, v + 0.5)
        p = window.reference.frame.to_enu(lat, lon)
        out.append((p.east, p.north))
    return np.array(out)
