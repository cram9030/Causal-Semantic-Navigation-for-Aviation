"""N3 Stage B (Phase 3 plan §6.4, §10 test 4): Stage A pixels in meters through the predicted state."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from csnav.geometry.camera import Attitude
from csnav.geometry.polyline import axial_difference_deg
from csnav.scene_graph.expected import ExpectedFeatures
from csnav.scene_graph.metric import to_metric
from csnav.scene_graph.slice_pose import SlicePose
from csnav.segmentation.features import extract_frame_features

from .conftest import CAM, GROUND_M, WORLD, prediction, render, waypoint

TRUE_EN = (17.0, -9.0)
TRUE_H = 260.0


def _observe(lab, wp, attitude):
    pose = SlicePose.from_prediction(prediction(wp), CAM, attitude, GROUND_M)
    return to_metric(extract_frame_features(lab.semantic, lab.instance), pose)


def _in_world(points_enu, obs):
    """Slice-frame points -> the grid's world frame, through WGS84."""
    out = []
    for lon, lat in obs.pose.to_wgs84(points_enu):
        p = WORLD.to_enu(lat, lon, GROUND_M)
        out.append((p.east, p.north))
    return np.array(out)


@pytest.fixture(scope="module", params=[Attitude(0.0, 0.0, 20.0), Attitude(4.0, -3.0, 63.0)], ids=["nadir", "tilted"])
def scene(request, grid_streets):
    truth = waypoint(*TRUE_EN, TRUE_H)
    lab = render(truth, request.param, grid_streets)
    return truth, request.param, lab


def test_true_state_recovers_recorded_widths_and_manifest_geometry(scene, grid_manifest):
    truth, attitude, lab = scene
    obs = _observe(lab, truth, attitude)
    info = {s.instance_id: s for s in lab.segments}
    roads = {r.segment_id: r for r in grid_manifest.candidate_roads}
    checked = 0
    for road in obs.roads:
        if not road.has_centerline or road.n_width_samples < 10:
            continue
        seg = info[road.instance_id]
        assert road.width_m("median") == pytest.approx(seg.width_m, rel=0.03)
        expected = ExpectedFeatures.for_road(roads[seg.segment_id], obs.pose)
        assert abs(axial_difference_deg(road.bearing_deg, expected.bearing_deg)) < 0.5
        assert road.offset_along(expected.normal_enu) == pytest.approx(expected.offset_m, abs=0.15)
        checked += 1
    assert checked >= 4
    junctions = [ExpectedFeatures.for_intersection(j, obs.pose) for j in grid_manifest.intersections]
    whole = [q for q in obs.intersections if not q.cut]
    assert len(whole) >= 2
    for q in whole:
        nearest = min(junctions, key=lambda j: np.linalg.norm(j.position_enu - q.position_enu))
        assert np.linalg.norm(nearest.position_enu - q.position_enu) < 0.3
        assert q.legs == nearest.legs == 4
        assert len(q.leg_bearings_deg) == 4


def test_height_error_scales_widths_and_positions_by_the_agl_ratio(scene):
    """§10 test 4: x̂_t 10 % too high above ground -> every width and nadir distance 10 % larger."""
    truth, attitude, lab = scene
    agl = TRUE_H - GROUND_M
    high = replace(truth, height=GROUND_M + 1.1 * agl)
    exact, scaled = _observe(lab, truth, attitude), _observe(lab, high, attitude)
    for a, b in zip(exact.roads, scaled.roads):
        if not a.has_centerline:
            continue
        assert b.width_samples_m == pytest.approx(1.1 * a.width_samples_m, rel=1e-9)
        assert b.width_m("p75") == pytest.approx(1.1 * a.width_m("p75"), rel=1e-9)
        assert b.polyline_enu == pytest.approx(1.1 * a.polyline_enu, rel=1e-9)
        assert b.offset_m == pytest.approx(1.1 * a.offset_m, rel=1e-9)
        assert b.bearing_deg == pytest.approx(a.bearing_deg, abs=1e-9)
    for a, b in zip(exact.intersections, scaled.intersections):
        assert b.position_enu == pytest.approx(1.1 * a.position_enu, rel=1e-9)
        assert b.radius_m == pytest.approx(1.1 * a.radius_m, rel=1e-6)


def test_horizontal_error_shifts_every_point_by_exactly_that_vector(scene, grid_manifest):
    """§10 test 4: x̂_t = x_t + Δ moves every projected point by Δ; o_d (from nadir(x̂_t)) does not change,
    and o_d - o_k(x̂_t) = n_k · Δ."""
    truth, attitude, lab = scene
    delta = np.array([23.0, -31.0])
    off = waypoint(TRUE_EN[0] + delta[0], TRUE_EN[1] + delta[1], TRUE_H)
    exact, shifted = _observe(lab, truth, attitude), _observe(lab, off, attitude)
    roads = {r.segment_id: r for r in grid_manifest.candidate_roads}
    info = {s.instance_id: s for s in lab.segments}
    for a, b in zip(exact.roads, shifted.roads):
        if not a.has_centerline:
            continue
        moved = _in_world(b.polyline_enu, shifted) - _in_world(a.polyline_enu, exact)
        assert moved == pytest.approx(np.tile(delta, (len(moved), 1)), abs=2e-3)
        assert b.offset_m == pytest.approx(a.offset_m, abs=2e-3)
        assert b.width_samples_m == pytest.approx(a.width_samples_m, abs=1e-6)
        landmark = roads[info[a.instance_id].segment_id]
        at_truth = ExpectedFeatures.for_road(landmark, exact.pose)
        at_hat = ExpectedFeatures.for_road(landmark, shifted.pose)
        assert at_hat.offset_along(at_truth.normal_enu) - at_truth.offset_m == pytest.approx(
            -float(at_truth.normal_enu @ delta), abs=2e-3
        )
        innovation = b.offset_along(at_hat.normal_enu) - at_hat.offset_m
        assert innovation == pytest.approx(float(at_hat.normal_enu @ delta), abs=0.15)
    for a, b in zip(exact.intersections, shifted.intersections):
        moved = _in_world(b.position_enu, shifted) - _in_world(a.position_enu, exact)
        assert moved[0] == pytest.approx(delta, abs=2e-3)


def test_road_without_a_centerline_is_passed_on_unfilled(scene):
    truth, attitude, lab = scene
    pixels = extract_frame_features(lab.semantic, lab.instance)
    blind = replace(pixels.roads[0], poly_degree=0, centerline_px=np.zeros((0, 2)), polyline_px=np.zeros((0, 2)),
                    width_sections_px=np.zeros((0, 2, 2)))  # fmt: skip
    pixels = replace(pixels, roads=(blind, *pixels.roads[1:]))
    obs = to_metric(pixels, SlicePose.from_prediction(prediction(truth), CAM, attitude, GROUND_M))
    road = obs.road(blind.instance_id)
    assert not road.has_centerline
    assert all(math.isnan(x) for x in (road.width_m(), road.width_m("p75"), road.bearing_deg, road.offset_m))
    assert road.n_width_samples == 0 and road.polyline_enu.shape == (0, 2)
    assert np.isnan(road.normal_enu).all()


def test_intersections_reaching_past_the_border_are_cut(scene):
    truth, attitude, lab = scene
    obs = _observe(lab, truth, attitude)
    rows, cols = obs.pixels.shape
    for q, px in zip(obs.intersections, obs.pixels.intersections):
        u, v = px.centroid_px
        r = px.radius_px
        inside = -0.5 <= u - r and u + r <= cols - 0.5 and -0.5 <= v - r and v + r <= rows - 0.5
        assert q.cut == (px.touches_border or not inside)
    assert any(q.cut for q in obs.intersections)
    assert any(not q.cut for q in obs.intersections)


def test_stage_b_rejects_frames_that_are_not_this_camera(scene):
    truth, attitude, lab = scene
    pixels = extract_frame_features(lab.semantic, lab.instance)
    pose = SlicePose.from_prediction(prediction(truth), CAM, attitude, GROUND_M)
    with pytest.raises(ValueError, match="camera is"):
        to_metric(replace(pixels, shape=(100, 100)), pose)
    with pytest.raises(ValueError, match="jacobian"):
        to_metric(replace(pixels, jacobian=np.diag([0.06, 0.05])), pose)


def test_slice_pose_geometry(grid_streets):
    wp = waypoint(0.0, 0.0, 310.0)
    pose = SlicePose.from_prediction(prediction(wp), CAM, Attitude(), GROUND_M)
    assert pose.agl_m == pytest.approx(300.0)
    fx, fy, _, _ = CAM.intrinsics()
    assert pose.gsd_nadir_m == pytest.approx(300.0 / math.sqrt(fx * fy), rel=1e-6)
    assert pose.tube_radius_m == pytest.approx(60.0)
    lonlat = pose.to_wgs84(np.array([[12.0, -7.0]]))
    assert pose.from_wgs84(lonlat) == pytest.approx(np.array([[12.0, -7.0]]), abs=1e-6)
    with pytest.raises(ValueError, match="not above"):
        SlicePose.from_prediction(prediction(replace(wp, height=5.0)), CAM, Attitude(), GROUND_M)
    p = prediction(wp)
    skewed = replace(p, covariance_enu=np.diag([100.0, 400.0, 9.0]))
    with pytest.raises(ValueError, match="anisotropic"):
        SlicePose.from_prediction(skewed, CAM, Attitude(), GROUND_M)
