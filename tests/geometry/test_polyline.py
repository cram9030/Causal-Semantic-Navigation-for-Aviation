"""Perpendicular foot, offset sign and bearing of a centerline seen from a point (ENU)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from csnav.geometry.frame_change import horizontal_rotation
from csnav.geometry.local_frame import LocalFrame
from csnav.geometry.polyline import (
    aligned_offset,
    axial_bearing_deg,
    axial_difference_deg,
    line_foot,
    perpendicular_distances,
)


def test_north_south_road_west_of_origin_has_positive_offset():
    foot = line_foot([np.array([[-5.0, -10.0], [-5.0, 10.0]])], (0.0, 0.0))
    assert foot.bearing_deg == pytest.approx(0.0)
    assert foot.normal_enu == pytest.approx([-1.0, 0.0])
    assert foot.offset_m == pytest.approx(5.0)
    assert foot.point_enu == pytest.approx([-5.0, 0.0])
    assert not foot.extended


def test_direction_of_digitisation_does_not_change_the_answer():
    a = line_foot([np.array([[0.0, 3.0], [10.0, 3.0]])], (2.0, 0.0))
    b = line_foot([np.array([[10.0, 3.0], [0.0, 3.0]])], (2.0, 0.0))
    assert a.bearing_deg == b.bearing_deg == pytest.approx(90.0)
    assert a.offset_m == b.offset_m == pytest.approx(3.0)  # normal of an eastward tangent points north


def test_foot_past_a_free_end_lies_on_the_extension():
    foot = line_foot([np.array([[10.0, 0.0], [20.0, 0.0]])], (0.0, 4.0))
    assert foot.extended
    assert foot.point_enu == pytest.approx([0.0, 0.0])
    assert foot.offset_m == pytest.approx(-4.0)
    clamped = line_foot([np.array([[10.0, 0.0], [20.0, 0.0]])], (0.0, 4.0), extend=False)
    assert not clamped.extended and clamped.point_enu == pytest.approx([10.0, 0.0])


def test_joined_parts_are_not_extended_at_their_shared_vertex():
    parts = [np.array([[0.0, 0.0], [10.0, 0.0]]), np.array([[10.0, 0.0], [10.0, 10.0]])]
    foot = line_foot(parts, (12.0, -3.0))
    assert not foot.extended
    assert foot.point_enu == pytest.approx([10.0, 0.0])


def test_curved_road_uses_the_local_tangent():
    theta = np.linspace(0.0, math.pi / 2, 200)
    arc = np.column_stack([50.0 * np.cos(theta), 50.0 * np.sin(theta)])
    foot = line_foot([arc], (0.0, 0.0))
    assert foot.distance_m == pytest.approx(50.0, abs=0.01)
    radial = foot.point_enu / np.linalg.norm(foot.point_enu)
    assert abs(foot.tangent_enu @ radial) < 0.02


def test_degenerate_geometry_has_no_foot():
    assert line_foot([np.array([[1.0, 1.0]])], (0.0, 0.0)) is None
    assert line_foot([np.array([[1.0, 1.0], [1.0, 1.0]])], (0.0, 0.0)) is None


def test_axial_helpers():
    assert axial_bearing_deg((0.0, -1.0)) == pytest.approx(0.0)
    assert axial_bearing_deg((-1.0, 1.0)) == pytest.approx(135.0)
    assert axial_difference_deg(179.0, 1.0) == pytest.approx(-2.0)
    assert axial_difference_deg(1.0, 179.0) == pytest.approx(2.0)
    assert aligned_offset(3.0, (1.0, 0.0), (-1.0, 0.01)) == -3.0
    assert aligned_offset(3.0, (1.0, 0.0), (0.9, 0.1)) == 3.0


def test_perpendicular_distances():
    d = perpendicular_distances(np.array([[0.0, 2.0], [15.0, 0.0]]), [np.array([[0.0, 0.0], [10.0, 0.0]])])
    assert d == pytest.approx([2.0, 5.0])


def test_horizontal_rotation_between_frames():
    a = LocalFrame(37.3382, -121.8863)
    assert horizontal_rotation(a, a, 37.34, -121.88) == pytest.approx(np.eye(2), abs=1e-9)
    far = a.to_wgs84(5000.0, 0.0)
    b = LocalFrame(far.lat, far.lon)
    rot = horizontal_rotation(a, b, far.lat, far.lon)
    assert rot @ rot.T == pytest.approx(np.eye(2), abs=1e-6)
    angle = math.atan2(rot[1, 0], rot[0, 0])
    # Meridian convergence 5 km east: d_lon * sin(lat) = d * tan(lat) / N, N the prime-vertical radius.
    assert abs(angle) == pytest.approx(5000.0 * math.tan(math.radians(37.34)) / 6.386e6, rel=0.01)
