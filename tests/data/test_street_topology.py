"""Junctions and leg counts between street centerlines (`csnav.data.street_topology`), local ENU meters."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from csnav.data.arcgis.streets import StreetSegment, segment_geometry
from csnav.data.ground_truth import rasterize
from csnav.data.ground_truth.labels import PanopticClass
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.data.street_topology import (
    DEFAULT_INTERSECTION_RADIUS_M,
    DEFAULT_INTERSECTION_SNAP_M,
    DEFAULT_WIDTH_M,
    StreetRules,
    cluster_points,
    derive_junctions,
    leg_bearings,
    merge_key,
)
from csnav.geometry import shapes
from csnav.geometry.local_frame import LocalFrame
from csnav.sim.streets import GridSpec, synthetic_streets

SNAP = 2.0
RULES = StreetRules()


def _street(name: str, master: int | None = None, width_ft: float = 40.0) -> dict:
    attributes = {"STREETNAME": name, "FOCWIDTH": width_ft}
    if master is not None:
        attributes["STREETMASTERID"] = master
    return attributes


def _junctions(rows: list[tuple[str, list[tuple[float, float]], dict]], within=None):
    ids = [r[0] for r in rows]
    return derive_junctions([LineString(r[1]) for r in rows], ids, [r[2] for r in rows], RULES, within=within)


def test_a_split_with_nothing_crossing_is_not_a_junction():
    main = _street("Main St", master=1)
    rows = [("a", [(-100, 0), (0, 0)], main), ("b", [(0, 0), (100, 0)], main)]
    assert _junctions(rows) == []


def test_a_street_running_straight_through_adds_two_legs():
    # A four-way crossing where the avenue is split at the junction and the diagonal is not.
    ave, diag = _street("1st Ave", master=1), _street("Diagonal", master=2)
    rows = [("n", [(0, 0), (0, 100)], ave), ("s", [(0, -100), (0, 0)], ave),
            ("d", [(-70, -70), (70, 70)], diag)]  # fmt: skip
    (junction,) = _junctions(rows)
    assert junction.segment_ids == ("d", "n", "s")
    assert junction.legs == 4
    assert (junction.east, junction.north) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_two_unsplit_streets_crossing_have_four_legs_and_two_ids():
    rows = [("x", [(-50, 0), (50, 0)], _street("X St", 1)), ("y", [(0, -50), (0, 50)], _street("Y St", 2))]
    (junction,) = _junctions(rows)
    assert (junction.segment_ids, junction.legs) == (("x", "y"), 4)


def test_a_tee_has_three_legs_whether_or_not_the_through_street_is_split():
    through, stem = _street("Through St", 1), _street("Stem St", 2)
    unsplit = [("t", [(-50, 0), (50, 0)], through), ("s", [(0, 0), (0, 50)], stem)]
    split = [("t1", [(-50, 0), (0, 0)], through), ("t2", [(0, 0), (50, 0)], through), ("s", [(0, 0), (0, 50)], stem)]
    assert [j.legs for j in _junctions(unsplit)] == [3]
    assert [j.legs for j in _junctions(split)] == [3]


def test_a_width_change_on_one_street_stays_a_two_leg_junction_as_in_the_labels():
    # Different widths are different runs in the label builder too: it draws a disc here.
    rows = [("a", [(-100, 0), (0, 0)], _street("Main St", 1, 40.0)), ("b", [(0, 0), (100, 0)], _street("Main St", 1, 60.0))]
    assert [(j.segment_ids, j.legs) for j in _junctions(rows)] == [(("a", "b"), 2)]


def test_rows_without_a_master_id_are_never_chained():
    rows = [("a", [(-100, 0), (0, 0)], _street("Main St")), ("b", [(0, 0), (100, 0)], _street("Main St"))]
    assert [j.legs for j in _junctions(rows)] == [2]
    assert merge_key(_street("Main St")) is None


def test_a_missing_and_a_zero_width_share_one_key():
    no_width = {"STREETNAME": "Main St", "STREETMASTERID": 1}
    assert merge_key(no_width) == merge_key({**no_width, "FOCWIDTH": 0})
    assert merge_key(no_width) != merge_key({**no_width, "FOCWIDTH": 40})


def test_nearby_crossing_points_cluster_transitively():
    # Three points in a chain, each within snap of the next but the ends 3.8 m apart: one junction.
    points = np.array([[0.0, 0.0], [1.9, 0.0], [3.8, 0.0], [50.0, 0.0]])
    groups = sorted(sorted(g) for g in cluster_points(points, SNAP))
    assert groups == [[0, 1, 2], [3]]


def test_legs_are_where_roads_cross_the_disc_edge():
    radius = 5.0
    assert leg_bearings([LineString([(0, 0), (4, 0)])], (0.0, 0.0), radius) == ()  # a stub inside the disc
    assert leg_bearings([LineString([(0, 0), (10, 0)])], (0.0, 0.0), radius) == pytest.approx((90.0,))
    assert leg_bearings([LineString([(-10, 0), (10, 0)])], (0.0, 0.0), radius) == pytest.approx((90.0, 270.0))


def test_legs_closer_than_the_merge_angle_are_one():
    # Two centerlines of one physical leg, 10 degrees apart: one leg; 30 degrees apart: two.
    def ray(deg):
        return LineString([(0, 0), (20 * np.sin(np.radians(deg)), 20 * np.cos(np.radians(deg)))])

    assert len(leg_bearings([ray(0), ray(10)], (0.0, 0.0), 5.0)) == 1
    assert len(leg_bearings([ray(0), ray(30)], (0.0, 0.0), 5.0)) == 2


def test_the_disc_grows_with_the_widest_road():
    # 100 ft = 30.48 m wide: radius 15.24 m, so a 10 m stub of the narrow street stays inside it.
    wide, narrow = _street("Wide Blvd", 1, 100.0), _street("Narrow St", 2, 20.0)
    rows = [("w", [(-100, 0), (100, 0)], wide), ("n", [(0, 0), (0, 10)], narrow)]
    (junction,) = _junctions(rows)
    assert junction.radius_m == pytest.approx(30.48 / 2.0)
    assert junction.legs == 2


def test_within_keeps_only_junctions_inside_the_region_but_counts_legs_beyond_it():
    rows = [("x", [(-50, 0), (50, 0)], _street("X St", 1)), ("y", [(0, -50), (0, 50)], _street("Y St", 2)),
            ("z", [(-50, 40), (50, 40)], _street("Z St", 3))]  # fmt: skip
    region = box(-10, -10, 10, 1)  # the x/y crossing sits 1 m from the edge; its north leg runs out of it
    assert [(j.segment_ids, j.legs) for j in _junctions(rows, within=region)] == [(("x", "y"), 4)]


def test_settings_must_be_positive_and_come_from_params():
    with pytest.raises(ValueError, match="intersection_snap_m"):
        StreetRules(intersection_snap_m=0.0)
    params = {"default_width_m": 7.0, "intersection_radius_m": 4.0, "intersection_snap_m": 1.5, "other": 1}
    rules = StreetRules.from_params(params)
    assert rules == StreetRules(7.0, 4.0, 1.5)
    assert rasterize.GroundTruthBuilder(**rules.builder_kwargs()).default_width_m == 7.0


def test_the_defaults_are_the_label_builders():
    assert (DEFAULT_WIDTH_M, DEFAULT_INTERSECTION_RADIUS_M, DEFAULT_INTERSECTION_SNAP_M) == (
        rasterize.DEFAULT_WIDTH_M, rasterize.DEFAULT_INTERSECTION_RADIUS_M, rasterize.DEFAULT_INTERSECTION_SNAP_M)


def test_the_junctions_are_the_ones_the_labels_draw():
    """Same CSJ-like rows, same frame: the junction segment sets match the label builder's intersection instances.

    The grid's diagonal is split at only three points, so it runs unsplit across
    streets and junctions, and is split end to end at the origin: the cases where
    the old manifest rule (any touching rows) disagreed with the labels.
    """
    lat0, lon0 = 37.3385, -121.89
    streets = synthetic_streets(lat0, lon0, GridSpec(half_extent_m=400.0, block_m=110.0, rotation_deg=8.0))
    frame = LocalFrame(lat0, lon0)
    clip = box(-250.0, -250.0, 250.0, 250.0)

    labels = GroundTruthBuilder().build_shapes_enu(streets, frame, clip)
    drawn = {}
    inner = clip.buffer(-40.0)  # wholly drawn discs only, so a disc's centroid is its junction
    for shape in labels:
        if shape.info.class_id == int(PanopticClass.INTERSECTION) and inner.contains(shape.geometry_enu.centroid):
            drawn[tuple(sorted(shape.info.intersection_segment_ids))] = shape.info.radius_m

    lines = [shapes.to_enu(segment_geometry(s), frame) for s in streets]
    ids = [str(s.object_id) for s in streets]
    attributes = [s.attributes for s in streets]
    derived = {j.segment_ids: j.radius_m for j in derive_junctions(lines, ids, attributes, RULES, within=inner)}

    assert derived.keys() == drawn.keys()
    assert derived == pytest.approx(drawn)
    assert len(drawn) > 10
    # The origin, where the diagonal is split and nothing crosses, is in neither.
    assert not any(Point(0, 0).distance(Point(j.east, j.north)) < 1.0
                   for j in derive_junctions(lines, ids, attributes, RULES))  # fmt: skip


def test_segments_from_the_label_side_carry_master_ids():
    # Guards the equivalence test above: without master ids nothing would chain on either side.
    row = synthetic_streets(37.3385, -121.89, GridSpec(half_extent_m=200.0))[0]
    assert isinstance(row, StreetSegment) and merge_key(row.attributes) is not None


def test_the_legs_are_the_calibration_references_on_real_windows():
    """On the real San Jose fixture windows, the manifest rule and the reference Stage A is scored against agree."""
    import json

    from tests.segmentation.san_jose import FIXTURE, real_window

    compared = 0
    for name, raw in json.loads(FIXTURE.read_text(encoding="utf-8"))["windows"].items():
        window = real_window(name)
        streets = [StreetSegment(s["object_id"], tuple(tuple(tuple(p) for p in part) for part in s["parts"]),
                                 s["attributes"]) for s in raw["streets"]]  # fmt: skip
        lines = [shapes.to_enu(segment_geometry(s), window.reference.frame) for s in streets]
        ids = [str(s.object_id) for s in streets]
        attributes = [s.attributes for s in streets]
        derived = {frozenset(j.segment_ids): j for j in derive_junctions(lines, ids, attributes, RULES)}
        for truth in window.reference.intersections:
            j = derived[frozenset(truth.info.intersection_segment_ids)]
            assert j.radius_m == pytest.approx(truth.radius_m)
            assert j.leg_bearings_deg == pytest.approx(truth.leg_bearings_deg, abs=1e-6), name
            compared += 1
    assert compared >= 10  # 11 junctions in the five windows
