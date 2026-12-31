"""The feature catalog (plan §4) extracted from real masks, feature by feature, against the reference.

Extraction on the ground-truth mask has no segmentation error in it, so any
distance from `csnav.segmentation.reference` is the extractor's own. One test
per catalog feature and window: a change that breaks, say, leg bearings fails
``test_f6_leg_bearings[skewed_cross]`` and names what broke. The same windows
with damaged masks then stand in for predictions, with looser limits.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from scipy import ndimage
from shapely.geometry import LineString

from csnav.geometry.raster import pixel_jacobian_enu
from csnav.segmentation.feature_calibration import drop_cut_intersections
from csnav.segmentation.feature_errors import MIN_EDGE_IN_VIEW_M, compare_to_reference
from csnav.segmentation.features import (
    INTERSECTION,
    ROAD,
    containing_instances,
    extract_frame_features,
    match_instances,
)
from tests.segmentation.san_jose import NAMES, pixels_to_enu, real_window

every_window = pytest.mark.parametrize("name", NAMES)

#: Roads that bend by more than this fraction of their length are held to the looser curved limit:
#: a cubic follows straight-arc-straight only approximately.
CURVED = 0.01
STRAIGHT_LIMIT_M, CURVED_LIMIT_M = 0.25, 0.60


@functools.lru_cache(maxsize=None)
def _extracted(name):
    w = real_window(name)
    return extract_frame_features(w.label.semantic, w.label.instance, jacobian=_jacobian(w))


def _jacobian(w):
    return pixel_jacobian_enu(w.grid.transform, w.grid.shape)


def _gsd(w):
    return float(np.sqrt(abs(np.linalg.det(_jacobian(w)))))


def _label(road):
    return f"{road.instance_id} {road.info.name}"


def _roads(name):
    """``(reference, observation)`` for every road showing both its edges in the window."""
    by_id = {r.instance_id: r for r in _extracted(name).roads}
    pairs = [(r, by_id[r.instance_id]) for r in real_window(name).reference.roads
             if min(r.edges_in_view_m) >= MIN_EDGE_IN_VIEW_M]  # fmt: skip
    assert pairs
    return pairs


def _bend(road):
    parts = road.in_window.geoms if hasattr(road.in_window, "geoms") else [road.in_window]
    return max(p.hausdorff_distance(LineString([p.coords[0], p.coords[-1]])) / p.length for p in parts)


def _whole_junctions(name):
    by_id = {j.instance_id: j for j in _extracted(name).intersections}
    return [(j, by_id[j.instance_id]) for j in real_window(name).reference.whole_intersections]


def _angle(a, b, period):
    return abs((a - b + period / 2) % period - period / 2)


def _bearing(window, p0, p1):
    (e0, n0), (e1, n1) = pixels_to_enu(window, np.array([p0, p1]))
    return np.degrees(np.arctan2(e1 - e0, n1 - n0)) % 360


@every_window
def test_f1_centerline_lies_on_the_true_centerline(name):
    w = real_window(name)
    for r, o in _roads(name):
        offsets = r.offset_m(pixels_to_enu(w, o.polyline_px))
        assert offsets.max() < (CURVED_LIMIT_M if _bend(r) > CURVED else STRAIGHT_LIMIT_M), _label(r)
        assert np.median(offsets) < (0.35 if _bend(r) > CURVED else 0.1), _label(r)


@every_window
def test_f1b_bearing(name):
    w = real_window(name)
    for r, o in _roads(name):
        if _bend(r) > CURVED:
            continue  # a curved road has no single bearing; F1 checks its shape
        (e0, n0), (e1, n1) = r.in_window.coords[0], r.in_window.coords[-1]
        c, d = o.polyline_px[0], np.array(o.direction_px)
        true = np.degrees(np.arctan2(e1 - e0, n1 - n0))
        assert _angle(_bearing(w, c, c + 100 * d), true, 180) < 1.0, _label(r)


@every_window
def test_f1c_visible_length(name):
    """The centerline runs from junction (or border) to junction.

    A little may be missing beside a junction, where another road is painted over this one.
    """
    w = real_window(name)
    for r, o in _roads(name):
        through = [j.radius_m * 2 for j in w.reference.intersections
                   if r.in_window.distance(LineString([j.center, j.center])) < 1.0]  # fmt: skip
        assert 0.92 * r.measurable.length - 0.5 < o.length_px * _gsd(w) < r.measurable.length + sum(through) + 1.0, _label(r)


@every_window
def test_f2_width_of_every_road_showing_both_edges(name):
    w = real_window(name)
    for r, o in _roads(name):
        assert o.n_width_samples >= 5, _label(r)
        assert o.width_px_median * _gsd(w) == pytest.approx(r.width_m, rel=0.01), _label(r)
        assert o.width_px_iqr * _gsd(w) < 0.2, _label(r)
        assert not o.poor_fit, _label(r)


@every_window
def test_f2_sections_are_perpendicular_to_the_road_on_the_ground(name):
    w = real_window(name)
    for r, o in _roads(name):
        for section in o.width_sections_px[:: max(len(o.width_sections_px) // 8, 1)]:
            a, b = pixels_to_enu(w, section)
            t = r.tangent_at((a + b) / 2)
            limit = 12.0 if _bend(r) > CURVED else 2.0
            assert abs(np.degrees(np.arcsin(np.dot(b - a, t) / np.linalg.norm(b - a)))) < limit, _label(r)


@every_window
def test_a_road_showing_one_edge_gets_no_invented_centerline(name):
    by_id = {r.instance_id: r for r in _extracted(name).roads}
    for r in real_window(name).reference.roads:
        o = by_id.get(r.instance_id)
        if min(r.edges_in_view_m) < 0.5 and o is not None:
            assert o.poly_degree == 0 and not len(o.polyline_px) and not o.n_width_samples, _label(r)


@every_window
def test_f4_intersection_position_and_radius(name):
    w = real_window(name)
    for j, o in _whole_junctions(name):
        assert np.linalg.norm(pixels_to_enu(w, [o.centroid_px])[0] - j.center) < 0.05
        assert o.radius_px * _gsd(w) == pytest.approx(j.radius_m, abs=0.05)


@every_window
def test_f5_leg_count(name):
    legs = {j.instance_id: (o.legs, j.legs) for j, o in _whole_junctions(name)}
    assert all(got == true for got, true in legs.values()), f"(extracted, true) per junction: {legs}"


@every_window
def test_f6_leg_bearings(name):
    w = real_window(name)
    # A leg whose road shows one edge only is read off that edge, which is looser where the road bends.
    stubs = [r for r in w.reference.roads if min(r.edges_in_view_m) < MIN_EDGE_IN_VIEW_M]
    for j, o in _whole_junctions(name):
        c = np.array(o.centroid_px)
        got = [_bearing(w, c, c + 100 * np.array(d)) for d in o.leg_directions_px]
        loose = any(set(r.info.segment_ids) & set(j.info.intersection_segment_ids) for r in stubs)
        for true in j.leg_bearings_deg:
            assert min(_angle(g, true, 360) for g in got) < (12.0 if loose else 5.0), (j.instance_id, got)


@every_window
def test_f7_topology(name):
    """A road touches exactly the junctions its CSJ rows meet at."""
    w = real_window(name)
    for r, o in _roads(name):
        true = {j.instance_id for j in w.reference.intersections
                if set(j.info.intersection_segment_ids) & set(r.info.segment_ids)}  # fmt: skip
        assert set(o.intersection_ids) == true, _label(r)


# ----------------------------------------------------------------------------- junctions cut by the window edge

CUT = {"cut_junction": {6}, "skewed_cross": set(), "dense_downtown": set(), "split_widths": {10}, "curved_road": set()}


@every_window
def test_intersections_cut_by_the_window_edge_are_left_out(name):
    w = real_window(name)
    frame = _extracted(name)
    kept, n = drop_cut_intersections(frame, w.grid.transform, w.reference)
    assert {j.instance_id for j in frame.intersections} - {j.instance_id for j in kept.intersections} == CUT[name]
    assert n == len(CUT[name])
    assert {j.instance_id for j in kept.intersections} == {j.instance_id for j in w.reference.whole_intersections}
    assert not any(set(r.intersection_ids) & CUT[name] for r in kept.roads)
    assert len(kept.roads) == len(frame.roads)  # the roads themselves stay


def test_a_predicted_disc_stopping_short_of_the_edge_is_left_out_with_its_cut_junction():
    """A prediction need not reach the last pixel row; it must still not be compared with a cut junction."""
    w = real_window("cut_junction")
    semantic, instance = w.label.semantic.copy(), w.label.instance.copy()
    semantic[-12:], instance[-12:] = 0, 0
    frame = extract_frame_features(semantic, instance)
    (junction,) = frame.intersections
    assert not junction.touches_border
    assert drop_cut_intersections(frame, w.grid.transform, w.reference)[0].intersections == ()


# ----------------------------------------------------------------------------- damaged masks (stand-ins for predictions)


def _ragged(semantic, instance, rng):
    """Every outline wobbles by a few pixels (~0.3 m), as a segmenter's does."""
    noise = ndimage.gaussian_filter(rng.standard_normal(semantic.shape), 12)
    noise *= 4.0 / noise.std()
    inside = ndimage.distance_transform_edt(semantic > 0)
    off = (semantic > 0) & (inside < np.clip(noise + 4, 0, None))
    semantic[off], instance[off] = 0, 0


def _tree_occlusion(semantic, instance, rng):
    """Round crowns (2-4 m) bite into road edges, always narrowing."""
    edge = np.argwhere((semantic == ROAD) & (ndimage.distance_transform_edt(semantic > 0) < 2))
    rr, cc = np.ogrid[: semantic.shape[0], : semantic.shape[1]]
    for r, c in edge[rng.choice(len(edge), 14, replace=False)]:
        crown = ((rr - r) ** 2 + (cc - c) ** 2 < rng.uniform(17, 33) ** 2) & (semantic == ROAD)
        semantic[crown], instance[crown] = 0, 0


def _broken(semantic, instance, rng):
    """Each road loses a 2 m band straight across it."""
    rr, cc = np.indices(semantic.shape)
    for i in np.unique(instance[semantic == ROAD]):
        v, u = np.nonzero(instance == i)
        du, dv = np.linalg.eigh(np.cov(np.vstack([u, v])))[1][:, 1]
        at = rng.integers(len(u))
        gap = (instance == i) & (np.abs((cc - u[at]) * du + (rr - v[at]) * dv) < 16)
        semantic[gap], instance[gap] = 0, 0


@pytest.mark.parametrize("damage", [_ragged, _tree_occlusion, _broken], ids=["ragged", "trees", "broken"])
@every_window
def test_features_survive_damaged_masks(name, damage):
    w = real_window(name)
    semantic, instance = w.label.semantic.copy(), w.label.instance.copy()
    damage(semantic, instance, np.random.default_rng(3))
    frame = extract_frame_features(semantic, instance, jacobian=_jacobian(w))
    frame, _ = drop_cut_intersections(frame, w.grid.transform, w.reference)
    matches = {p: g for p, (g, _) in match_instances(w.label.instance, instance).items()}
    roads, junctions = compare_to_reference(name, "v", "pred", frame, w.reference, w.grid.transform, matches)

    long_enough = {r.instance_id for r in w.reference.roads if min(r.edges_in_view_m) > 15}
    scored = [e for e in roads if e.gt_instance_id in long_enough]
    assert scored and {e.status for e in scored} == {"scored"}
    for e in scored:
        assert e.offset_median_m < 0.6, e
        assert e.heading_error_deg < 3.0, e
        assert e.coverage > 0.85, e
        assert abs(e.width_rel_error) < 0.12, e
    assert {e.status for e in junctions} <= {"scored"}
    for e in junctions:
        assert e.position_error_m < 0.4 and abs(e.radius_error_m) < 0.5, e
        assert e.legs == e.true_legs, e


def test_f5_mask_disc_is_an_intersection_class_instance():
    """Guards the fixture itself: class ids used by the damage helpers are the label's."""
    assert set(np.unique(real_window("skewed_cross").label.semantic)) == {0, ROAD, INTERSECTION}


def test_pieces_of_an_occluded_road_are_not_false_positives():
    """N San Pedro St (CSJ 30207) seen only as two short pieces, plus one blob on no road."""
    w = real_window("skewed_cross")
    road = next(r for r in w.reference.roads if r.info.segment_id == "30207")
    semantic, instance = np.zeros_like(w.label.semantic), np.zeros_like(w.label.instance)
    rows, _ = np.nonzero(w.label.instance == road.instance_id)
    rr = np.indices(semantic.shape)[0]
    for pid, (lo, hi) in {1: (0.2, 0.35), 2: (0.6, 0.75)}.items():
        band = (rr >= np.quantile(rows, lo)) & (rr < np.quantile(rows, hi)) & (w.label.instance == road.instance_id)
        semantic[band], instance[band] = ROAD, pid
    free = np.argwhere(ndimage.minimum_filter(w.label.instance == 0, 81, mode="constant", cval=0))[0]
    blob = (slice(free[0] - 20, free[0] + 20), slice(free[1] - 40, free[1] + 40))
    semantic[blob], instance[blob] = ROAD, 3

    assert match_instances(w.label.instance, instance) == {}  # IoU sees nothing of the road
    inside = containing_instances(w.label.instance, instance)
    assert inside == {1: (road.instance_id, 1.0), 2: (road.instance_id, 1.0)}

    frame = extract_frame_features(semantic, instance, jacobian=_jacobian(w))
    args = ("w", "v", "pred", frame, w.reference, w.grid.transform, {})
    old, _ = compare_to_reference(*args)
    new, _ = compare_to_reference(*args, {p: g for p, (g, _) in inside.items()})
    assert [e.status for e in old].count("false_positive") == 3
    # Whatever a detection is taken for, its own fit is recorded: both pieces have one.
    for errors in (old, new):
        assert all(e.poly_degree > 0 and e.length_m > 0 for e in errors if e.instance_id in (1, 2))
    status = {e.instance_id: (e.status, e.gt_instance_id) for e in new if e.instance_id}
    assert status == {1: ("piece", road.instance_id), 2: ("piece", road.instance_id), 3: ("false_positive", 0)}
    assert next(e.status for e in new if e.gt_instance_id == road.instance_id and not e.instance_id) == "in_pieces"
