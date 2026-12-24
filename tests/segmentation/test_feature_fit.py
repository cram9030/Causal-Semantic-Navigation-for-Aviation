"""Centerline and circle fitting (csnav.segmentation.features) on shapes whose truth is exact."""

from __future__ import annotations

import math

import numpy as np
import pytest

from csnav.segmentation.features import (
    INTERSECTION,
    ROAD,
    FeatureConfig,
    extract_frame_features,
    fit_centerline,
    fit_circle,
)

H, W = 500, 700
#: A WGS84 raster at San Jose: columns 5.4 cm, rows 6.7 cm, north up.
JACOBIAN = np.array([[0.054, 0.0], [0.0, -0.067]])
GSD = math.sqrt(0.054 * 0.067)


def _ground():
    v, u = np.mgrid[0:H, 0:W]
    q = np.stack([u - W / 2, v - H / 2], axis=-1) @ JACOBIAN.T
    return q[..., 0], q[..., 1]


def _road(angle_deg, width_m, half_length_m, quadratic=0.0, cubic=0.0):
    """A band of ``width_m`` about ``c = quadratic s^2 + cubic s^3`` (m) in an axis frame at ``angle_deg``."""
    e, n = _ground()
    t = math.radians(angle_deg)
    s, c = e * math.cos(t) + n * math.sin(t), -e * math.sin(t) + n * math.cos(t)
    offset = c - quadratic * s**2 - cubic * s**3
    slope = 2 * quadratic * s + 3 * cubic * s**2
    inside = (np.abs(offset) / np.sqrt(1 + slope**2) <= width_m / 2) & (np.abs(s) <= half_length_m)
    return np.where(inside, ROAD, 0).astype(np.uint8), inside.astype(np.int32)


@pytest.mark.parametrize("angle_deg", [0.0, 31.0, 59.0, 90.0, 149.0])
@pytest.mark.parametrize("shape, degree", [((0.0, 0.0), 1), ((0.02, 0.0), 2), ((0.0, 0.0025), 3)])
def test_lowest_sufficient_degree_is_used_on_non_square_pixels(angle_deg, shape, degree):
    sem, ins = _road(angle_deg, 4.0, 12.0, *shape)
    (road,) = extract_frame_features(sem, ins, jacobian=JACOBIAN).roads
    if degree < 3:  # a cubic's rotated axis can make a neighbouring degree equally good
        assert road.poly_degree == degree
    q = (road.polyline_px - [W / 2, H / 2]) @ JACOBIAN.T
    t = math.radians(angle_deg)
    s, c = q @ [math.cos(t), math.sin(t)], q @ [-math.sin(t), math.cos(t)]
    assert np.abs(c - shape[0] * s**2 - shape[1] * s**3).max() < 0.2
    assert road.width_px_median * GSD == pytest.approx(4.0, abs=0.08)
    assert not road.poor_fit


def test_a_sharp_corner_is_flagged_as_a_poor_fit():
    e, n = _ground()
    inside = ((np.abs(n + 8) < 1.5) & (e < 9) & (e > -16)) | ((np.abs(e - 7.5) < 1.5) & (n > -9.5) & (n < 14))
    sem, ins = np.where(inside, ROAD, 0).astype(np.uint8), inside.astype(np.int32)
    (road,) = extract_frame_features(sem, ins, jacobian=JACOBIAN).roads
    assert road.poor_fit


def test_road_cut_wider_than_long_is_measured_along_itself():
    """9 m wide, seen for 6 m between a border and the next road: the principal axis points across it."""
    sem, ins = np.zeros((H, W), np.uint8), np.zeros((H, W), np.int32)
    _, n = _ground()
    band = np.abs(n) < 4.5
    sem[band], ins[band] = ROAD, 2
    sem[:, 111:], ins[:, 111:] = ROAD, 3  # another road abutting it
    road = extract_frame_features(sem, ins, jacobian=JACOBIAN).road(2)
    assert abs(road.direction_px[0]) > 0.999
    assert road.width_px_median * GSD == pytest.approx(9.0, abs=0.1)


def test_fit_centerline_prefers_the_lower_degree_unless_it_is_clearly_worse():
    s = np.linspace(-50, 50, 200)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.1, len(s))
    tolerances = {"max_degree": 3, "rel_tol": 0.1, "abs_tol": 0.05, "floor": 0.01, "cap": 3.0}
    assert len(fit_centerline(s, 0.1 * s + 4e-5 * s**2 + noise, **tolerances)[0]) == 2  # 10 cm of bow: a line
    assert len(fit_centerline(s, 2e-3 * s**2 + noise, **tolerances)[0]) == 3
    assert len(fit_centerline(s, 4e-5 * s**3 + noise, **tolerances)[0]) == 4
    # A bend over the last fifth is the road, not outliers.
    bend = np.where(s > 30, 0.02 * (s - 30) ** 2, 0.0)
    assert len(fit_centerline(s, bend + noise, **tolerances)[0]) > 2


@pytest.mark.parametrize("keep_deg, fitted", [(360, True), (200, True), (90, False)])
def test_circle_from_part_of_its_outline(keep_deg, fitted):
    a = np.radians(np.linspace(0, keep_deg, 300, endpoint=False))
    points = np.column_stack([3 + 8 * np.cos(a), -5 + 8 * np.sin(a)])
    result = fit_circle(points, 0.06)
    if not fitted:
        assert result is None
        return
    assert result[0] == pytest.approx((3, -5), abs=1e-3) and result[1] == pytest.approx(8, abs=1e-3)


def test_disc_cut_by_the_border_keeps_its_true_centre_and_radius():
    e, n = _ground()
    disc = np.hypot(e + 15.0, n) <= 6.0  # the raster ends 18.9 m west of its centre: 2.1 m are cut off
    sem, ins = np.where(disc, INTERSECTION, 0).astype(np.uint8), disc.astype(np.int32)
    (junction,) = extract_frame_features(sem, ins, jacobian=JACOBIAN).intersections
    centre = (np.array(junction.centroid_px) - [W / 2, H / 2]) @ JACOBIAN.T
    assert centre == pytest.approx((-15.0, 0.0), abs=0.05)
    assert junction.radius_px * GSD == pytest.approx(6.0, abs=0.05)
    assert junction.touches_border


def test_config_rejects_bad_values_and_unknown_keys():
    with pytest.raises(ValueError):
        FeatureConfig(max_degree=4)
    with pytest.raises(ValueError):
        FeatureConfig.from_dict({"spur_factor": 0.5})  # the skeleton extractor's setting
