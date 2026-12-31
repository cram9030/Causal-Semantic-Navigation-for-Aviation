"""Expected candidate features (Phase 3 plan §6.5), from the pinned manifest through x̂_t."""

from __future__ import annotations

import math

import numpy as np
import pytest

from csnav.geometry.camera import Attitude
from csnav.scene_graph.expected import (
    ExpectedFeatures,
    ExpectedIntersection,
    ExpectedRoad,
)
from csnav.scene_graph.slice_pose import SlicePose
from csnav.trajectory.manifest import ManifestIntersection, ManifestLandmark

from .conftest import CAM, GROUND_M, TUBE_M, WORLD, prediction, waypoint


def _lonlat(east: float, north: float) -> tuple[float, float]:
    ll = WORLD.to_wgs84(east, north)
    return (ll.lon, ll.lat)


@pytest.fixture(scope="module")
def pose():
    return SlicePose.from_prediction(prediction(waypoint(0.0, 0.0, 310.0)), CAM, Attitude(), GROUND_M)


def test_road_east_of_nadir(pose):
    landmark = ManifestLandmark("k", ((_lonlat(30.0, -80.0), _lonlat(30.0, 80.0)),), 0.0, 12.192)
    road = ExpectedFeatures.for_candidate(landmark, pose)
    assert isinstance(road, ExpectedRoad)
    assert road.segment_id == "k"
    assert road.width_m == pytest.approx(12.192)
    assert road.bearing_deg == pytest.approx(0.0, abs=1e-3)
    assert road.normal_enu == pytest.approx([-1.0, 0.0], abs=1e-4)
    assert road.offset_m == pytest.approx(-30.0, abs=1e-3)  # east of nadir: negative along a west normal
    assert road.distance_m == pytest.approx(30.0, abs=1e-3)
    # Isotropic prior: n_kᵀ Σ n_k = sigma_lat^2 whatever the road's direction.
    assert road.offset_sigma_m == pytest.approx(TUBE_M / 2.4477, rel=1e-4)
    # o_k at another nadir: 10 m further east brings the road 10 m closer.
    assert road.offset_from(np.array([10.0, 5.0])) == pytest.approx(-20.0, abs=1e-3)
    assert road.offset_along(-road.normal_enu) == pytest.approx(30.0, abs=1e-3)


def test_road_without_a_manifest_width_has_nan_width(pose):
    landmark = ManifestLandmark("w", ((_lonlat(-50.0, 10.0), _lonlat(50.0, 10.0)),), 0.0, None)
    road = ExpectedFeatures.for_road(landmark, pose)
    assert math.isnan(road.width_m)
    assert road.bearing_deg == pytest.approx(90.0, abs=1e-3)
    assert road.offset_m == pytest.approx(10.0, abs=1e-3)


def test_intersection_position_and_legs(pose):
    lon, lat = _lonlat(-12.0, 40.0)
    # Two rows, but one runs straight through: the manifest's geometric count (3), not len(segment_ids).
    junction = ExpectedFeatures.for_candidate(ManifestIntersection(lat, lon, ("a", "b"), legs=3, radius_m=6.0), pose)
    assert isinstance(junction, ExpectedIntersection)
    assert junction.position_enu == pytest.approx([-12.0, 40.0], abs=1e-3)
    assert junction.legs == 3
    assert junction.distance_m == pytest.approx(math.hypot(12.0, 40.0), abs=1e-3)


@pytest.mark.parametrize("known", [{}, {"legs": 3}, {"radius_m": 6.0}])
def test_a_manifest_without_leg_counts_or_radii_is_refused(pose, known):
    lon, lat = _lonlat(-12.0, 40.0)
    with pytest.raises(ValueError, match="rebuild the manifest"):
        ExpectedFeatures.for_candidate(ManifestIntersection(lat, lon, ("a", "b", "c"), **known), pose)


def test_unknown_candidate_type_is_refused(pose):
    with pytest.raises(TypeError):
        ExpectedFeatures.for_candidate("not a landmark", pose)
