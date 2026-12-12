"""N1 Predict (Phase 3 plan §6.2): deterministic constant-velocity advance along the trajectory."""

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


def test_predict_advances_by_scheduled_speed(traj, scenario):
    conops = scenario.conops
    start = traj.point_at(100.0)
    p = predict(traj, start.lat, start.lon, 2.0, conops.tube_radius, conops.vertical_containment)
    assert p.arc_length_m == pytest.approx(100.0 + traj.speed_at(100.0) * 2.0, abs=0.05)
    assert p.trajectory_id == traj.id
    on = traj.point_at(p.arc_length_m)
    assert (p.waypoint.lat, p.waypoint.lon, p.waypoint.height) == pytest.approx((on.lat, on.lon, on.height))
    assert np.allclose(np.diag(p.covariance_enu), [p.sigma_lat_m**2, p.sigma_lat_m**2, p.sigma_v_m**2])
    assert p.heading_deg == pytest.approx(traj.heading_at(p.arc_length_m))


def test_predict_projects_an_off_track_estimate_back_onto_the_trajectory(traj, scenario):
    conops = scenario.conops
    s0 = 150.0
    base = traj.local_frame.to_enu(traj.point_at(s0).lat, traj.point_at(s0).lon)
    east, north, _ = traj.tangent_at(s0)
    # 25 m to the left of track: projection lands back at s0.
    off = traj.local_frame.to_wgs84(base.east - 25 * north, base.north + 25 * east)
    p = predict(traj, off.lat, off.lon, 0.0, conops.tube_radius, conops.vertical_containment)
    assert p.arc_length_m == pytest.approx(s0, abs=0.1)


def test_predict_clamps_at_trajectory_end_and_is_deterministic(traj, scenario):
    conops = scenario.conops
    end = traj.point_at(traj.length - 1.0)
    a = predict(traj, end.lat, end.lon, 60.0, conops.tube_radius, conops.vertical_containment)
    b = predict(traj, end.lat, end.lon, 60.0, conops.tube_radius, conops.vertical_containment)
    assert a.arc_length_m == traj.length
    assert a.arc_length_m == b.arc_length_m and a.waypoint == b.waypoint
    assert predict_at(traj, -5.0, 60.0, 20.0).arc_length_m == 0.0
    with pytest.raises(ValueError):
        predict(traj, end.lat, end.lon, -1.0, 60.0, 20.0)
