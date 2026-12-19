"""N3 Stage A feature extraction on synthetic masks (Phase 3 plan §5, tests §10 item 2)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from skimage.draw import disk, polygon

from csnav.segmentation.features import (
    INTERSECTION,
    ROAD,
    FeatureConfig,
    extract_frame_features,
    match_instances,
)

H, W = 300, 400


def ribbon(semantic, instance, iid, p0, p1, width, cls=ROAD):
    """Burn a straight ribbon of full ``width`` px from p0 to p1 (u, v), flat ends."""
    (u0, v0), (u1, v1) = p0, p1
    d = np.array([u1 - u0, v1 - v0], float)
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]]) * width / 2.0
    corners = np.array([[u0, v0] + n, [u1, v1] + n, [u1, v1] - n, [u0, v0] - n])
    rr, cc = polygon(corners[:, 1], corners[:, 0], semantic.shape)
    semantic[rr, cc] = cls
    instance[rr, cc] = iid


def blob(semantic, instance, iid, centre, radius):
    rr, cc = disk((centre[1], centre[0]), radius, shape=semantic.shape)
    semantic[rr, cc] = INTERSECTION
    instance[rr, cc] = iid


def empty():
    return np.zeros((H, W), np.uint8), np.zeros((H, W), np.int32)


@pytest.mark.parametrize("angle_deg", [0.0, 23.0, 61.0, 90.0, 137.0])
def test_straight_ribbon_recovers_width_direction_centerline(angle_deg):
    sem, ins = empty()
    c = np.array([200.0, 150.0])
    d = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
    ribbon(sem, ins, 1, c - 110 * d, c + 110 * d, width=24)
    frame = extract_frame_features(sem, ins)
    assert len(frame.roads) == 1 and not frame.intersections
    road = frame.roads[0]
    assert road.width_px_median == pytest.approx(24.0, abs=1.5)
    dot = abs(road.direction_px[0] * d[0] + road.direction_px[1] * d[1])
    assert math.degrees(math.acos(min(dot, 1.0))) < 1.0
    # centerline samples lie on the true line (perpendicular distance < 1.5 px)
    rel = road.centerline_px - c
    perp = np.abs(rel @ np.array([-d[1], d[0]]))
    assert perp.max() < 1.5
    assert road.length_px == pytest.approx(220.0, rel=0.15)
    assert not road.touches_border


def test_road_cut_by_border_is_flagged():
    sem, ins = empty()
    ribbon(sem, ins, 1, (-50, 150), (250, 150), width=20)
    road = extract_frame_features(sem, ins).roads[0]
    assert road.touches_border
    assert road.width_px_median == pytest.approx(20.0, abs=1.5)


def _plus_junction():
    sem, ins = empty()
    ribbon(sem, ins, 1, (40, 150), (360, 150), width=20)
    ribbon(sem, ins, 2, (200, 20), (200, 280), width=16)
    blob(sem, ins, 3, (200, 150), 12)
    return sem, ins


def test_plus_junction_four_legs_and_topology():
    sem, ins = _plus_junction()
    frame = extract_frame_features(sem, ins)
    junction = frame.intersection(3)
    assert junction.legs == 4
    angles = sorted(round(math.degrees(math.atan2(dv, du))) % 360 for du, dv in junction.leg_directions_px)
    for got, want in zip(angles, [0, 90, 180, 270]):
        assert abs(got - want) <= 6
    assert junction.centroid_px == pytest.approx((200.0, 150.0), abs=0.6)
    assert frame.road(1).intersection_ids == (3,)
    assert frame.road(2).intersection_ids == (3,)
    # widths are measured away from the junction, so the disc doesn't inflate them
    assert frame.road(1).width_px_median == pytest.approx(20.0, abs=1.5)
    assert frame.road(2).width_px_median == pytest.approx(16.0, abs=1.5)


def test_t_junction_three_legs():
    sem, ins = empty()
    ribbon(sem, ins, 1, (40, 150), (360, 150), width=20)
    ribbon(sem, ins, 2, (200, 150), (200, 280), width=16)
    blob(sem, ins, 3, (200, 150), 12)
    assert extract_frame_features(sem, ins).intersection(3).legs == 3


def test_one_sided_occlusion_narrows_median_not_p75():
    sem, ins = empty()
    ribbon(sem, ins, 1, (40, 150), (360, 150), width=24)
    # occlude the top 8 px of the ribbon along 60 % of its length (a tree line)
    sem[138:146, 60:252] = 0
    ins[138:146, 60:252] = 0
    road = extract_frame_features(sem, ins).roads[0]
    assert road.width_px_median < 21.0
    assert road.width_px_p75 == pytest.approx(24.0, abs=1.5)
    assert road.occlusion_suspected or road.width_px_iqr > 3.0


def test_spurs_from_ragged_edges_are_pruned():
    sem, ins = empty()
    ribbon(sem, ins, 1, (40, 150), (360, 150), width=24)
    # small bumps on the edge create skeleton spurs
    for u in range(70, 330, 40):
        sem[136:138, u : u + 4] = ROAD
        ins[136:138, u : u + 4] = 1
    road = extract_frame_features(sem, ins).roads[0]
    perp = np.abs(road.centerline_px[:, 1] - 150.0)
    assert perp.max() < 2.0
    assert road.width_px_median == pytest.approx(24.0, abs=1.5)


def test_scores_are_carried_and_default_to_one():
    sem, ins = _plus_junction()
    frame = extract_frame_features(sem, ins, scores={1: 0.8})
    assert frame.road(1).score == 0.8 and frame.road(2).score == 1.0


def test_empty_mask_yields_nothing():
    sem, ins = empty()
    frame = extract_frame_features(sem, ins)
    assert frame.roads == () and frame.intersections == ()


def test_tiny_road_is_skipped():
    sem, ins = empty()
    ribbon(sem, ins, 1, (100, 100), (104, 100), width=4)
    assert extract_frame_features(sem, ins, config=FeatureConfig(min_road_area_px=64)).roads == ()


def test_width_statistic_selector():
    sem, ins = _plus_junction()
    road = extract_frame_features(sem, ins).road(1)
    assert road.width_px("median") == road.width_px_median
    assert road.width_px("p75") == road.width_px_p75
    with pytest.raises(ValueError):
        road.width_px("mean")


def test_match_instances_by_iou():
    _, gt = _plus_junction()
    pred = gt.copy()
    pred[gt == 1] = 7
    pred[gt == 2] = 0  # missed
    pred[10:30, 10:30] = 9  # false positive
    matches = match_instances(gt, pred)
    assert matches[7][0] == 1 and matches[3][0] == 3
    assert 9 not in matches
    with pytest.raises(ValueError):
        match_instances(gt, pred, iou_thresh=0.3)


@pytest.mark.parametrize("width", [6, 10, 16, 24, 40])
def test_ribbon_sweep_over_angles_keeps_centerline_and_width(width):
    """Medial-axis artefacts (corner forks, end tapers) vary with angle; sweep them all."""
    c = np.array([200.0, 150.0])
    for angle_deg in range(0, 180, 7):
        sem, ins = empty()
        d = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
        ribbon(sem, ins, 1, c - 110 * d, c + 110 * d, width=width)
        (road,) = extract_frame_features(sem, ins).roads
        perp = np.abs((road.centerline_px - c) @ np.array([-d[1], d[0]]))
        assert perp.max() < 1.5, angle_deg
        assert road.width_px_median == pytest.approx(width, abs=1.5), angle_deg
        assert road.length_px == pytest.approx(220.0, rel=0.02), angle_deg
