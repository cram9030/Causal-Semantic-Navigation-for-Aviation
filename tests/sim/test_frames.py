"""Camera-frame rendering (Phase 3 plan §7.2): ideal segmentation labels and imagery mosaics."""

from __future__ import annotations

import math

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import Point as ShapelyPoint

from csnav.data.ground_truth.labels import PanopticClass
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.geometry.camera import Attitude, Camera
from csnav.geometry.fov import FieldOfView
from csnav.segmentation.features import extract_frame_features
from csnav.sim.frames import (
    StreetIndex,
    TileMosaic,
    camera_view,
    render_imagery_frame,
    render_label_frame,
    standard_web_mercator_tile_info,
)
from csnav.sim.streets import GridSpec, synthetic_streets
from csnav.trajectory.coverage import tiles_for_footprint
from csnav.trajectory.waypoints import Waypoint

LAT0, LON0 = 37.3382, -121.8863
CAM = Camera(FieldOfView(horizontal_deg=60.0, vertical_deg=45.0), image_width_px=640, image_height_px=459)
GROUND = 10.0
FT = 0.3048


@pytest.fixture(scope="module")
def streets():
    return synthetic_streets(LAT0, LON0, GridSpec(half_extent_m=500.0, block_m=110.0, rotation_deg=0.0, diagonal=False))


def _view(height=260.0, yaw=0.0, roll=0.0, pitch=0.0, d_east=0.0):
    from csnav.geometry.local_frame import LocalFrame

    ll = LocalFrame(LAT0, LON0).to_wgs84(d_east, 0.0)
    return camera_view(CAM, Waypoint(ll.lat, ll.lon, height), Attitude(roll, pitch, yaw), GROUND)


def test_label_frame_matches_ground_truth_shapes_pixel_by_pixel(streets):
    view = _view(roll=3.0, pitch=-2.0, yaw=17.0)
    lab = render_label_frame(GroundTruthBuilder(), StreetIndex(streets), view)
    assert lab.semantic.shape == (459, 640)
    assert {int(PanopticClass.ROAD), int(PanopticClass.INTERSECTION)} <= set(np.unique(lab.semantic).tolist())
    rng = np.random.default_rng(0)
    u = rng.uniform(0, 639, 3000).round()
    v = rng.uniform(0, 458, 3000).round()
    east, north = CAM.pixel_to_ground(u, v, view.position_enu, view.attitude, view.ground_up)
    agree = 0
    for ui, vi, e, n in zip(u.astype(int), v.astype(int), east, north):
        p = ShapelyPoint(e, n)
        expect = 0
        for shape in reversed(lab.shapes):  # later instances burn over earlier ones
            if shape.geometry_enu.contains(p):
                expect = shape.info.instance_id
                break
        agree += int(lab.instance[vi, ui]) == expect
    # Only pixels straddling an edge can disagree.
    assert agree / len(u) > 0.98
    # Every instance in the image has true metadata.
    ids = set(np.unique(lab.instance).tolist()) - {0}
    assert ids == {s.instance_id for s in lab.segments}
    assert all(s.width_m for s in lab.segments if s.class_id == int(PanopticClass.ROAD))


def test_label_frame_width_closes_the_loop_through_the_camera(streets):
    """Ideal label -> Stage A width (px) x nadir GSD = the recorded FOCWIDTH."""
    view = _view(height=200.0)
    lab = render_label_frame(GroundTruthBuilder(), streets, view)
    frame = extract_frame_features(lab.semantic, lab.instance)
    gsd = CAM.gsd_at(np.array([319.5]), np.array([229.0]), view.position_enu, view.attitude, view.ground_up)[0]
    checked = 0
    for road in frame.roads:
        info = lab.segment(road.instance_id)
        if road.n_width_samples < 10:
            continue
        assert road.width_px_median * gsd == pytest.approx(info.width_m, abs=1.5 * gsd), info.name
        checked += 1
    assert checked >= 2  # roads cut by the image border carry no width samples


def test_heading_rotates_the_image(streets):
    """A north-south avenue runs top-to-bottom flying north and left-to-right flying east."""
    for yaw, expect_vertical in ((0.0, True), (90.0, False)):
        lab = render_label_frame(GroundTruthBuilder(), streets, _view(yaw=yaw, d_east=-55.0))
        frame = extract_frame_features(lab.semantic, lab.instance)
        ave = [r for r in frame.roads if "Ave" in (lab.segment(r.instance_id).name or "") and r.length_px > 200]
        assert ave
        _, dv = ave[0].direction_px
        assert (abs(dv) > 0.95) == expect_vertical


def _write_tiles(tmp_path, view, level):
    """Synthetic imagery tiles: R,G = tile row/col (mod 256), B = pixel row - so a sample is traceable."""
    info = standard_web_mercator_tile_info()
    refs = tiles_for_footprint(view.footprint_wgs84().buffer(0.0005), info, level)
    for ref in refs:
        b = ref.bounds
        tr = from_bounds(b.xmin, b.ymin, b.xmax, b.ymax, 256, 256)
        data = np.zeros((3, 256, 256), dtype=np.uint8)
        data[0] = ref.row % 256
        data[1] = ref.col % 256
        data[2] = np.arange(256, dtype=np.uint8)[:, None]
        with rasterio.open(tmp_path / f"{ref.level}_{ref.row}_{ref.col}.tif", "w", driver="GTiff", width=256,
                           height=256, count=3, dtype="uint8", crs="EPSG:4326", transform=tr) as dst:  # fmt: skip
            dst.write(data)
    return refs


def test_imagery_frame_samples_the_tile_under_each_pixel(tmp_path):
    view = _view(height=220.0, yaw=30.0)
    level = 19
    refs = _write_tiles(tmp_path, view, level)
    assert len(refs) > 4
    mosaic = TileMosaic(tmp_path, level, cache_tiles=4)
    rgb, covered = render_imagery_frame(mosaic, view, rows_per_chunk=100)
    assert rgb.shape == (459, 640, 3) and covered.all()
    rng = np.random.default_rng(1)
    for _ in range(200):
        u, v = int(rng.integers(0, 640)), int(rng.integers(0, 459))
        e, n = CAM.pixel_to_ground(np.array([u]), np.array([v]), view.position_enu, view.attitude, view.ground_up)
        ll = view.frame.to_wgs84(float(e[0]), float(n[0]), view.ground_up)
        ref = next(r for r in refs if r.bounds.xmin <= ll.lon < r.bounds.xmax and r.bounds.ymin < ll.lat <= r.bounds.ymax)
        row = math.floor((ref.bounds.ymax - ll.lat) / (ref.bounds.ymax - ref.bounds.ymin) * 256)
        assert tuple(rgb[v, u]) == (ref.row % 256, ref.col % 256, min(row, 255))


def test_missing_tiles_are_reported_as_uncovered(tmp_path):
    view = _view(height=220.0)
    mosaic = TileMosaic(tmp_path, 19)  # empty directory
    rgb, covered = render_imagery_frame(mosaic, view)
    assert not covered.any() and not rgb.any()
