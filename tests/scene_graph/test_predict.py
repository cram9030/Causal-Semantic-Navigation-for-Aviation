"""N1 Predict (Phase 3 plan §6.2): deterministic constant-velocity step from the previous estimate."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from csnav.scene_graph.predict import (
    CHI2_2_95_SQRT,
    Z_95,
    predict,
    predict_at,
    prior_sigmas,
)
from csnav.trajectory.config import load_scenario
from csnav.trajectory.waypoints import Waypoint

SCENARIO = Path(__file__).resolve().parents[2] / "configs" / "scenarios" / "san_jose_dev_block.yaml"


@pytest.fixture(scope="module")
def scenario():
    return load_scenario(SCENARIO)


@pytest.fixture(scope="module")
def traj(scenario):
    return scenario.trajectory_set.primary


def test_prior_sigmas_are_95_percent_containment():
    s_lat, s_v = prior_sigmas(60.0, 20.0)
    assert s_lat == pytest.approx(60.0 / 2.4477, rel=1e-4)
    assert s_v == pytest.approx(20.0 / 1.95996, rel=1e-4)
    # 95 % of a 2-D isotropic Gaussian lies inside r_tube.
    assert 1 - math.exp(-0.5 * (60.0 / s_lat) ** 2) == pytest.approx(0.95, abs=1e-9)
    assert CHI2_2_95_SQRT == pytest.approx(2.4477, abs=1e-4) and Z_95 == pytest.approx(1.96, abs=1e-3)
    with pytest.raises(ValueError):
        prior_sigmas(0.0, 20.0)


def _aside(traj, s, east_m, north_m, up_m):
    """A state ``(east, north, up)`` meters off the trajectory point at arc length ``s``."""
    on = traj.point_at(s)
    enu = traj.local_frame.to_enu(on.lat, on.lon, on.height)
    ll = traj.local_frame.to_wgs84(enu.east + east_m, enu.north + north_m, enu.up + up_m)
    return Waypoint(ll.lat, ll.lon, ll.height, 0.0)


def test_predict_advances_by_scheduled_speed(traj, scenario):
    conops = scenario.conops
    p = predict(traj, traj.point_at(100.0), 2.0, conops.tube_radius, conops.vertical_containment)
    assert p.arc_length_m == pytest.approx(100.0 + traj.speed_at(100.0) * 2.0, abs=0.05)
    assert p.trajectory_id == traj.id
    on = traj.point_at(p.arc_length_m)
    assert (p.waypoint.lat, p.waypoint.lon) == pytest.approx((on.lat, on.lon), abs=1e-7)
    assert p.waypoint.height == pytest.approx(on.height, abs=0.01)
    assert np.allclose(np.diag(p.covariance_enu), [p.sigma_lat_m**2, p.sigma_lat_m**2, p.sigma_v_m**2])
    assert p.heading_deg == pytest.approx(traj.heading_at(p.arc_length_m))


@pytest.mark.parametrize("dt", [0.0, 1.0, 3.0])
def test_predict_is_velocity_times_time_and_keeps_the_offset(traj, scenario, dt):
    """An aircraft beside or above the route stays there: the estimate is never pulled onto the trajectory."""
    conops, frame = scenario.conops, traj.local_frame
    east, north, _ = traj.tangent_at(150.0)
    before = _aside(traj, 150.0, -25 * north, 25 * east, 7.0)
    p = predict(traj, before, dt, conops.tube_radius, conops.vertical_containment)
    start = frame.to_enu(before.lat, before.lon, before.height)
    moved = np.array([p.enu.east - start.east, p.enu.north - start.north, p.enu.up - start.up])
    velocity = traj.speed_at(150.0) * np.array(traj.tangent_at(150.0))
    np.testing.assert_allclose(moved, velocity * dt, atol=0.05)
    assert p.arc_length_m == pytest.approx(150.0 + traj.speed_at(150.0) * dt, abs=0.1)
    again = frame.to_enu(p.waypoint.lat, p.waypoint.lon, p.waypoint.height)
    assert (again.east, again.north, again.up) == pytest.approx((p.enu.east, p.enu.north, p.enu.up), abs=1e-3)


def test_predict_stops_at_the_end_and_is_deterministic(traj, scenario):
    conops = scenario.conops
    end = traj.point_at(traj.length - 1.0)
    a, b = (predict(traj, end, 60.0, conops.tube_radius, conops.vertical_containment) for _ in range(2))
    assert a.arc_length_m == traj.length and a.waypoint == b.waypoint
    assert predict_at(traj, -5.0, 60.0, 20.0).arc_length_m == 0.0
    with pytest.raises(ValueError):
        predict(traj, end, -1.0, 60.0, 20.0)
