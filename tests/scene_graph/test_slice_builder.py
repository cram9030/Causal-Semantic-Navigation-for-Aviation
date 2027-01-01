"""N2 lookup with the dilated footprint, and one whole slice N1 -> N2 -> N3 (Phase 3 plan §6.2-§6.4)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import Point as ShapelyPoint

from csnav.data.street_topology import StreetRules
from csnav.geometry.camera import Attitude
from csnav.geometry.shapes import to_enu
from csnav.scene_graph.slice_builder import SliceBuilder
from csnav.scene_graph.slice_pose import SlicePose
from csnav.trajectory.config import ConopsConfig

from .conftest import (
    CAM,
    GROUND_M,
    SIGMA_V_M,
    TUBE_M,
    FlatGround,
    manifest_from,
    prediction,
    render,
    waypoint,
)


def _builder(tube_m: float = TUBE_M) -> SliceBuilder:
    conops = ConopsConfig(tube_radius=tube_m, window_length=1000.0, camera=CAM, vertical_containment=SIGMA_V_M * 1.96)
    return SliceBuilder(conops, FlatGround(GROUND_M))


def _pose(tube_m: float, east=40.0, north=25.0, height=250.0) -> SlicePose:
    return SlicePose.from_prediction(prediction(waypoint(east, north, height), tube_m), CAM, Attitude(0, 0, 30), GROUND_M)


@pytest.mark.parametrize("tube_m", [25.0, 60.0, 150.0])
def test_candidates_are_exactly_the_roads_within_r_tube_of_the_footprint(grid_streets, tube_m):
    manifest = manifest_from(grid_streets, tube_m)
    pose = _pose(tube_m)
    cands = _builder(tube_m).lookup_candidates(pose, manifest)
    footprint = pose.footprint_enu()
    chosen = {r.segment_id for r in cands.roads}
    checked = 0
    for road in manifest.candidate_roads:
        distance = to_enu(road.geometry(), pose.frame).distance(footprint)
        if abs(distance - tube_m) < 0.5:  # polygonal buffer vs exact: skip the boundary
            continue
        assert (road.segment_id in chosen) == (distance < tube_m), road.segment_id
        checked += 1
    assert checked > 20
    junctions = {(j.junction.lat, j.junction.lon) for j in cands.intersections}
    for j in manifest.intersections:
        q = to_enu(ShapelyPoint(j.lon, j.lat), pose.frame).distance(footprint)
        if abs(q - tube_m) > 0.5:
            assert ((j.lat, j.lon) in junctions) == (q < tube_m)
    assert cands.dilated_footprint_enu.area > footprint.area
    assert cands.tube_radius_m == tube_m and cands.window_id == manifest.window_id


def test_a_wider_tube_only_adds_candidates(grid_streets):
    narrow = _builder(25.0).lookup_candidates(_pose(25.0), manifest_from(grid_streets, 25.0))
    wide = _builder(150.0).lookup_candidates(_pose(150.0), manifest_from(grid_streets, 150.0))
    assert {r.segment_id for r in narrow.roads} < {r.segment_id for r in wide.roads}


def test_manifest_built_at_another_radius_is_refused(grid_streets):
    with pytest.raises(ValueError, match="r_tube"):
        _builder(60.0).lookup_candidates(_pose(60.0), manifest_from(grid_streets, 100.0))


def test_builder_needs_camera_pixels_and_vertical_containment():
    with pytest.raises(ValueError, match="camera"):
        SliceBuilder(ConopsConfig(tube_radius=60.0, window_length=1000.0, vertical_containment=20.0), FlatGround(0.0))
    with pytest.raises(ValueError, match="vertical_containment"):
        SliceBuilder(ConopsConfig(tube_radius=60.0, window_length=1000.0, camera=CAM), FlatGround(0.0))


def test_one_slice_with_a_prediction_error_inside_the_tube(grid_streets, grid_manifest):
    """x̂_t is 35 m off the true state (inside the 60 m tube): every road the camera
    really sees is still a candidate, and its measured offset differs from the
    candidate's expected offset by n_k · Δ."""
    truth = waypoint(17.0, -9.0, 260.0)
    delta = np.array([28.0, -21.0])
    hat = waypoint(17.0 + delta[0], -9.0 + delta[1], 260.0)
    attitude = Attitude(0.0, 0.0, 20.0)
    lab = render(truth, attitude, grid_streets)
    evidence = _builder().build(prediction(hat), attitude, grid_manifest, lab)
    cands, obs = evidence.candidates, evidence.observation
    info = {s.instance_id: s for s in lab.segments}
    chosen = {r.segment_id for r in cands.roads}
    for road in obs.roads:
        assert set(info[road.instance_id].segment_ids) & chosen
        if not road.has_centerline or road.n_width_samples < 10:
            continue
        k = cands.road(info[road.instance_id].segment_id)
        assert road.width_m() == pytest.approx(k.width_m, rel=0.03)
        assert road.offset_along(k.normal_enu) - k.offset_m == pytest.approx(float(k.normal_enu @ delta), abs=0.2)
    seen = {sid for s in lab.segments if s.intersection_segment_ids for sid in s.intersection_segment_ids}
    assert seen <= {sid for j in cands.intersections for sid in j.segment_ids}


def test_manifest_for_picks_the_window_holding_the_arc_length(grid_manifest):
    class Bundle:
        def for_trajectory(self, trajectory_id):
            assert trajectory_id == "synthetic"
            return (grid_manifest,)

    p = prediction(waypoint(0.0, 0.0, 300.0))
    assert SliceBuilder.manifest_for(Bundle(), p) is grid_manifest
    with pytest.raises(KeyError):
        SliceBuilder.manifest_for(Bundle(), replace(p, arc_length_m=5000.0))


def test_disc_radius_is_the_manifest_builders_and_overlap_is_seen(grid_streets):
    """The lookup works the radius out again from the manifest's rows, with the rule and settings that made the junction."""
    manifest = manifest_from(grid_streets, 60.0)
    ids = [r.segment_id for r in manifest.candidate_roads]
    widths = {i: 8.0 + 3.0 * k for k, i in enumerate(ids)}
    roads = tuple(replace(r, width=widths[r.segment_id]) for r in manifest.candidate_roads)
    one = _builder(60.0).lookup_candidates(_pose(60.0), manifest).intersections[0].junction
    beside = replace(one, lon=one.lon + 5e-5)  # about 4 m east
    rules = StreetRules(intersection_radius_m=6.5)
    builder = SliceBuilder(_builder(60.0).conops, FlatGround(GROUND_M), street_rules=rules)
    found = builder.lookup_candidates(_pose(60.0), replace(manifest, candidate_roads=roads, intersections=(one, beside)))
    assert len(found.intersections) == 2
    for j in found.intersections:
        assert j.radius_m == rules.junction_radius_m(widths[i] for i in j.segment_ids)
        assert 0.3 < j.covered_share < 1.0
    assert _builder(60.0).lookup_candidates(_pose(60.0), manifest).intersections[0].covered_share == 0.0
