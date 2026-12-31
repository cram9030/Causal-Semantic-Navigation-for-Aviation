"""Every user of a tile's or window's ENU frame gets the origin `LocalFrame.centered_on` owns, on real windows."""

from __future__ import annotations

import json

import pytest
from shapely.geometry import box

from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.streets import StreetSegment
from csnav.data.ground_truth.rasterize import BUFFER_PAD_M, GroundTruthBuilder
from csnav.geometry import shapes
from csnav.geometry.local_frame import LocalFrame
from csnav.occlusion_labels.rows import window_region
from csnav.segmentation.confusion_matrix import tile_area_m2
from csnav.segmentation.reference import build_reference
from csnav.segmentation.windows import QUERY_PAD_SAFETY_FACTOR, query_pad_degrees, window_grid
from csnav.trajectory.coverage import TileRef
from tests.integration.conftest import load_script
from tests.segmentation.san_jose import FIXTURE, NAMES, real_window


@pytest.fixture(params=NAMES)
def window(request):
    """``(name, bounds, frame)``; the frame's midpoint is written out here, independently of `centered_on`."""
    xmin, ymin, xmax, ymax = bounds = tuple(json.loads(FIXTURE.read_text("utf-8"))["windows"][request.param]["bounds"])
    return request.param, bounds, LocalFrame(origin_lat=(ymin + ymax) / 2.0, origin_lon=(xmin + xmax) / 2.0)


def _origin(frame: LocalFrame) -> tuple[float, float, float]:
    return frame.origin_lat, frame.origin_lon, frame.origin_height


def test_labels_and_reference_share_the_window_origin(window, monkeypatch):
    name, bounds, expected = window
    raw = json.loads(FIXTURE.read_text("utf-8"))["windows"][name]
    streets = [StreetSegment(s["object_id"], s["parts"], s["attributes"]) for s in raw["streets"]]
    used = []
    build_shapes = GroundTruthBuilder.build_shapes_enu

    def spy(self, streets, frame, *args, **kwargs):
        used.append(_origin(frame))
        return build_shapes(self, streets, frame, *args, **kwargs)

    monkeypatch.setattr(GroundTruthBuilder, "build_shapes_enu", spy)
    grid = window_grid(bounds, [(a, e) for a, _, e, *_ in raw["tiles"]])
    tile = TileRef(level=21, row=0, col=0, bounds=Extent(*bounds))
    GroundTruthBuilder().rasterize(streets, tile, grid.width, grid.height, grid.transform)
    reference = build_reference(GroundTruthBuilder(), streets, bounds)
    assert used == [_origin(expected)] * 2
    assert _origin(reference.frame) == _origin(real_window(name).reference.frame) == _origin(expected)


def test_tile_area_is_measured_in_the_window_frame(window):
    _, bounds, expected = window
    assert tile_area_m2(bounds) == shapes.to_enu(box(*bounds), expected).area


def test_both_street_query_pads_are_measured_in_the_window_frame(window):
    _, bounds, expected = window
    pad_m = BUFFER_PAD_M * QUERY_PAD_SAFETY_FACTOR
    corner = expected.to_wgs84(pad_m, pad_m)
    pad = max(abs(corner.lat - expected.origin_lat), abs(corner.lon - expected.origin_lon))
    assert query_pad_degrees(bounds) == pad
    tile = TileRef(level=21, row=0, col=0, bounds=Extent(*bounds))
    assert load_script("build_ground_truth")._query_pad_degrees(tile) == pad


def test_occlusion_labels_are_measured_in_the_window_frame(window):
    _, bounds, expected = window
    frame, region = window_region(bounds)
    assert _origin(frame) == _origin(expected)
    assert region.equals(shapes.to_enu(box(*bounds), expected))
