"""The reference features (csnav.segmentation.reference) against real San Jose windows and hand-checked values."""

from __future__ import annotations

import numpy as np
import pytest

from csnav.data.ground_truth.labels import PanopticClass
from csnav.geometry.angles import merge_bearings
from tests.segmentation.san_jose import NAMES, pixels_to_enu, real_window


@pytest.mark.parametrize("name", NAMES)
def test_reference_instances_are_the_labels(name):
    w = real_window(name)
    by_class = {c: {s.instance_id for s in w.label.segments if s.class_id == int(c)} for c in PanopticClass}
    assert {r.instance_id for r in w.reference.roads} == by_class[PanopticClass.ROAD]
    assert {j.instance_id for j in w.reference.intersections} == by_class[PanopticClass.INTERSECTION]


@pytest.mark.parametrize("name", NAMES)
def test_label_pixels_lie_within_half_a_width_of_the_true_centerline(name):
    """Ties the reference to what was rasterized, independently of any extractor."""
    w = real_window(name)
    rng = np.random.default_rng(0)
    for road in w.reference.roads:
        vu = np.argwhere(w.label.instance == road.instance_id)
        if not len(vu):
            continue  # fully painted over by junction circles / a later road
        sample = vu[rng.choice(len(vu), min(200, len(vu)), replace=False)][:, ::-1]
        assert road.offset_m(pixels_to_enu(w, sample)).max() <= road.width_m / 2 + 0.1, road.info.name
    for j in w.reference.intersections:
        vu = np.argwhere(w.label.instance == j.instance_id)
        if not len(vu):
            continue
        sample = vu[rng.choice(len(vu), min(200, len(vu)), replace=False)][:, ::-1]
        assert np.linalg.norm(pixels_to_enu(w, sample) - j.center, axis=1).max() <= j.radius_m + 0.1


# (junction's CSJ rows, leg bearings in degrees from north, partial), read off the street map.
HAND_CHECKED = {
    "cut_junction": [({"29442", "30193", "30216", "36361"}, (61, 150, 236, 329), True)],
    # W St John's two sides meet N Market 46 degrees off opposite.
    "skewed_cross": [
        ({"29244", "29260", "31117", "35644"}, (106, 152, 284, 328), False),
        ({"29539", "30207", "30209", "69100"}, (63, 146, 242, 326), False),
    ],
    # Alley and side streets end at S 1st / S 2nd: T junctions; Santa Clara / 1st is a full cross.
    "dense_downtown": [
        ({"29343", "29345", "35507"}, (150, 239, 330), False),
        ({"29343", "35357", "35618"}, (59, 149, 329), False),
        ({"29385", "35562", "35618"}, (149, 237, 329), False),
        ({"30201", "35357", "35621", "35645"}, (58, 148, 239, 329), False),
    ],
}


@pytest.mark.parametrize("name", HAND_CHECKED)
def test_junction_legs_match_the_street_map(name):
    found = {frozenset(j.info.intersection_segment_ids): j for j in real_window(name).reference.intersections}
    assert len(found) == len(HAND_CHECKED[name])
    for ids, bearings, partial in HAND_CHECKED[name]:
        j = found[frozenset(ids)]
        assert j.legs == len(bearings) and j.partial is partial
        assert j.leg_bearings_deg == pytest.approx(bearings, abs=1.0)


@pytest.mark.parametrize("name", NAMES)
def test_width_ticks_are_perpendicular_to_the_local_road_and_one_width_long(name):
    for road in real_window(name).reference.roads:
        for a, b in road.width_ticks(6):
            assert np.linalg.norm(b - a) == pytest.approx(road.width_m)
            assert abs(np.dot(b - a, road.tangent_at((a + b) / 2))) < 1e-6 * road.width_m
            assert road.offset_m([(a + b) / 2])[0] < 1e-6


def test_ticks_turn_with_a_curved_road():
    road = next(r for r in real_window("curved_road").reference.roads if r.info.name == "W St John St"
                and r.in_window.length > 100)  # fmt: skip
    headings = [np.degrees(np.arctan2(*(b - a)[::-1])) % 180 for a, b in road.width_ticks(6)]
    assert max(headings) - min(headings) > 20


def test_merge_bearings_joins_near_duplicates_across_north():
    merged = merge_bearings([355.0, 5.0, 90.0, 180.0], 15.0)
    assert len(merged) == 3 and any(min(b, 360.0 - b) < 1e-6 for b in merged)
    assert merge_bearings([10.0, 60.0], 15.0) == pytest.approx((10.0, 60.0))
    assert merge_bearings([], 15.0) == ()
