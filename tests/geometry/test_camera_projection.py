"""Pixel <-> ground projection (Phase 3 plan §6.4): conventions and round trips."""

from __future__ import annotations

import math

import numpy as np
import pytest

from csnav.geometry.camera import Attitude, Camera, HorizonError, SensorPose
from csnav.geometry.fov import FieldOfView

FOV = FieldOfView(horizontal_deg=60.0, vertical_deg=45.0)
CAM = Camera(FOV, image_width_px=4096, image_height_px=2938)
POS = (100.0, -50.0, 340.0)
GROUND = 35.0


def test_intrinsics_follow_fov():
    fx, fy, cx, cy = CAM.intrinsics()
    assert fx == pytest.approx(4096 / (2 * math.tan(math.radians(30))))
    assert fy == pytest.approx(2938 / (2 * math.tan(math.radians(22.5))))
    assert (cx, cy) == (pytest.approx(2047.5), pytest.approx(1468.5))
    # Placeholder sensor is chosen so pixels are (nearly) square.
    assert fx == pytest.approx(fy, rel=5e-4)


def test_intrinsics_require_pixels():
    with pytest.raises(ValueError):
        Camera(FOV).intrinsics()


def test_image_centre_is_nadir_and_top_is_forward():
    cx, cy = CAM.intrinsics()[2:]
    east, north = CAM.pixel_to_ground(np.array([cx, cx, 4095.0]), np.array([cy, 0.0, cy]), POS, Attitude(), GROUND)
    assert east[0] == pytest.approx(POS[0]) and north[0] == pytest.approx(POS[1])
    assert north[1] > POS[1] and east[1] == pytest.approx(POS[0])  # top of image = north when heading north
    assert east[2] > POS[0]  # right of image = east when heading north


@pytest.mark.parametrize("heading, expected", [(90.0, (1.0, 0.0)), (180.0, (0.0, -1.0)), (270.0, (-1.0, 0.0))])
def test_heading_rotates_image_top(heading, expected):
    cx = CAM.intrinsics()[2]
    east, north = CAM.pixel_to_ground(np.array([cx]), np.array([0.0]), POS, Attitude(yaw_deg=heading), GROUND)
    direction = np.array([east[0] - POS[0], north[0] - POS[1]])
    direction /= np.linalg.norm(direction)
    assert direction == pytest.approx(np.array(expected), abs=1e-9)


def test_nadir_gsd_matches_formula():
    agl = POS[2] - GROUND
    gsd = CAM.gsd_at(np.array([2047.5]), np.array([1468.5]), POS, Attitude(), GROUND)
    assert gsd[0] == pytest.approx(2 * agl * math.tan(math.radians(30)) / 4096, rel=2e-4)


@pytest.mark.parametrize(
    "attitude, pose",
    [
        (Attitude(), SensorPose()),
        (Attitude(roll_deg=8.0, pitch_deg=-4.0, yaw_deg=37.0), SensorPose()),
        (Attitude(yaw_deg=211.0), SensorPose(pitch_deg=10.0, yaw_deg=5.0)),
    ],
)
def test_round_trip_pixel_ground_pixel(attitude, pose):
    camera = Camera(FOV, pose=pose, image_width_px=640, image_height_px=459)
    rng = np.random.default_rng(0)
    u = rng.uniform(0, 639, 200)
    v = rng.uniform(0, 458, 200)
    east, north = camera.pixel_to_ground(u, v, POS, attitude, GROUND)
    u2, v2 = camera.ground_to_pixel(east, north, POS, attitude, GROUND)
    assert np.allclose(u, u2, atol=1e-7) and np.allclose(v, v2, atol=1e-7)


def test_off_nadir_gsd_grows_away_from_nadir():
    attitude = Attitude(pitch_deg=15.0)
    near = CAM.gsd_at(np.array([2047.5]), np.array([2900.0]), POS, attitude, GROUND)[0]
    far = CAM.gsd_at(np.array([2047.5]), np.array([10.0]), POS, attitude, GROUND)[0]
    assert far > near


def test_footprint_matches_ground_half_extent_at_nadir():
    corners = CAM.footprint_enu(POS, Attitude(), GROUND)
    half_w, half_h = FOV.ground_half_extent(POS[2] - GROUND)
    easts = [c[0] - POS[0] for c in corners]
    norths = [c[1] - POS[1] for c in corners]
    assert max(easts) == pytest.approx(half_w, rel=1e-3)
    assert max(norths) == pytest.approx(half_h, rel=1e-3)


def test_horizon_and_below_ground_are_rejected():
    tilted = Camera(FieldOfView(90.0), pose=SensorPose(pitch_deg=60.0), image_width_px=100, image_height_px=100)
    with pytest.raises(HorizonError):
        tilted.pixel_to_ground(np.array([50.0]), np.array([0.0]), POS, Attitude(), GROUND)
    with pytest.raises(ValueError):
        CAM.pixel_to_ground(np.array([1.0]), np.array([1.0]), (0.0, 0.0, 10.0), Attitude(), 20.0)


def test_invalid_pixel_size_rejected():
    with pytest.raises(ValueError):
        Camera(FOV, image_width_px=0, image_height_px=10)
