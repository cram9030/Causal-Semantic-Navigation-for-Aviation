"""The feature catalog (plan §4) extracted from real GT masks, feature by feature, against the reference.

Extraction on the ground-truth mask has no segmentation error in it, so any
distance from `csnav.segmentation.reference` is the extractor's own. One test
per catalog feature and window: a change that breaks, say, leg bearings fails
``test_f6_leg_bearings[skewed_cross]`` and nothing else.

``xfail(strict=True)`` marks what the skeleton extractor is known to get
wrong. Strict means the suite fails once the extractor is fixed and the
marker is still there, so the markers cannot outlive the problem.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from shapely.geometry import LineString

from csnav.segmentation.feature_calibration import drop_cut_intersections, perpendicular_scale_m, pixel_jacobian_enu
from csnav.segmentation.features import extract_frame_features, extract_from_label
from tests.segmentation.san_jose import NAMES, pixels_to_enu, real_window

#: Roads with at least this much centerline (m) clear of junctions and the window edge must be measured.
MIN_MEASURABLE_M = 10.0


def _params(broken: dict[str, str]):
    return pytest.mark.parametrize(
        "name",
        [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=broken[n])) if n in broken else n for n in NAMES],
    )


@functools.lru_cache(maxsize=None)
def _extracted(name):
    return extract_from_label(real_window(name).label)


def _roads(name):
    """``(reference, observation or None)`` for every road with enough centerline to measure."""
    by_id = {r.instance_id: r for r in _extracted(name).roads}
    pairs = [(r, by_id.get(r.instance_id)) for r in real_window(name).reference.roads
             if r.measurable.length >= MIN_MEASURABLE_M]  # fmt: skip
    assert pairs
    return pairs


def _whole_junctions(name):
    by_id = {j.instance_id: j for j in _extracted(name).intersections}
    return [(j, by_id.get(j.instance_id)) for j in real_window(name).reference.intersections if not j.partial]


def _angle(a, b, period):
    return abs((a - b + period / 2) % period - period / 2)


def _bearing(window, p0, p1):
    (e0, n0), (e1, n1) = pixels_to_enu(window, np.array([p0, p1]))
    return np.degrees(np.arctan2(e1 - e0, n1 - n0)) % 360


SKEW = "legs 46 degrees apart merge in the skeleton ring (plan step 5)"
EDGE = "skeleton bends into the corners where the window edge cuts a road (plan step 4)"


@_params(dict.fromkeys(NAMES, EDGE))
def test_f1_centerline_lies_on_the_true_centerline(name):
    w = real_window(name)
    worst = {f"{r.instance_id} {r.info.name}": round(float(r.offset_m(pixels_to_enu(w, o.polyline_px)).max()), 2)
             for r, o in _roads(name) if o is not None}  # fmt: skip
    assert max(worst.values()) < 0.25, worst


@_params(dict.fromkeys(NAMES, EDGE))
def test_f1b_bearing(name):
    w = real_window(name)
    errors = {}
    for r, o in _roads(name):
        if o is None or r.in_window.geom_type != "LineString":
            continue
        (e0, n0), (e1, n1) = r.in_window.coords[0], r.in_window.coords[-1]
        chord = LineString([(e0, n0), (e1, n1)])
        if r.in_window.hausdorff_distance(chord) > 0.01 * chord.length:
            continue  # a curved road has no single bearing; F1 checks its shape
        c, d = o.polyline_px.mean(axis=0), np.array(o.direction_px)
        true = np.degrees(np.arctan2(e1 - e0, n1 - n0))
        errors[f"{r.instance_id} {r.info.name}"] = round(float(_angle(_bearing(w, c, c + 100 * d), true, 180)), 2)
    assert max(errors.values()) < 1.0, errors


@_params({})
def test_f2_width_where_measured(name):
    w = real_window(name)
    jac = pixel_jacobian_enu(w.grid.transform, w.grid.shape)
    errors = {f"{r.instance_id} {r.info.name}":
              round(o.width_px_median * perpendicular_scale_m(jac, o.direction_px) / r.width_m - 1, 4)
              for r, o in _roads(name) if o is not None and o.n_width_samples >= 5}  # fmt: skip
    assert errors and max(map(abs, errors.values())) < 0.02, errors


@_params(dict.fromkeys(NAMES, "width samples near junctions and the window edge are all discarded (plan step 4)"))
def test_f2_every_measurable_road_gets_a_width(name):
    unmeasured = [f"{r.instance_id} {r.info.name} ({r.measurable.length:.0f} m)"
                  for r, o in _roads(name) if o is None or o.n_width_samples < 5]  # fmt: skip
    assert not unmeasured


@_params({})
def test_f4_intersection_position(name):
    w = real_window(name)
    for j, o in _whole_junctions(name):
        assert o is not None
        assert np.linalg.norm(pixels_to_enu(w, [o.centroid_px])[0] - j.center) < 0.1


@_params({"skewed_cross": SKEW, "curved_road": SKEW})
def test_f5_leg_count(name):
    legs = {j.instance_id: (o.legs, j.legs) for j, o in _whole_junctions(name)}
    assert all(got == true for got, true in legs.values()), f"(extracted, true) per junction: {legs}"


@_params({"skewed_cross": SKEW, "curved_road": SKEW})
def test_f6_leg_bearings(name):
    w = real_window(name)
    for j, o in _whole_junctions(name):
        c = np.array(o.centroid_px)
        got = sorted(_bearing(w, c, c + 100 * np.array(d)) for d in o.leg_directions_px)
        for true in j.leg_bearings_deg:
            assert min(_angle(g, true, 360) for g in got) < 5.0, (j.instance_id, got, j.leg_bearings_deg)


@_params({})
def test_f7_topology(name):
    """A road touches exactly the junctions its CSJ rows meet at."""
    w = real_window(name)
    for r, o in _roads(name):
        if o is None:
            continue
        true = {j.instance_id for j in w.reference.intersections
                if set(j.info.intersection_segment_ids) & set(r.info.segment_ids)}  # fmt: skip
        assert set(o.intersection_ids) == true, r.info.name


CUT = {"cut_junction": {6}, "skewed_cross": set(), "dense_downtown": set(), "split_widths": {10}, "curved_road": set()}


@pytest.mark.parametrize("name", NAMES)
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
