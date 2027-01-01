"""True-track sampler and synthetic street network (Phase 3 plan §7.1)."""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from rasterio.transform import from_bounds

from csnav.data.arcgis.models import Extent
from csnav.data.ground_truth.labels import PanopticClass
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.scene_graph.predict import predict
from csnav.sim.streets import GridSpec, synthetic_streets
from csnav.sim.tracks import WanderConfig, sample_track
from csnav.trajectory.config import load_scenario
from csnav.trajectory.coverage import TileRef

SCENARIO = Path(__file__).resolve().parents[2] / "configs" / "scenarios" / "san_jose_dev_block.yaml"


@pytest.fixture(scope="module")
def scenario():
    return load_scenario(SCENARIO)


def _track(scenario, seed=3, **wander):
    traj = scenario.trajectory_set.primary
    c = scenario.conops
    return traj, list(sample_track(traj, 1.0, WanderConfig(**wander), c.tube_radius, c.vertical_containment, seed))


def test_track_covers_the_trajectory_and_is_deterministic(scenario):
    traj, a = _track(scenario)
    _, b = _track(scenario)
    assert [s.state for s in a] == [s.state for s in b]
    s = [x.arc_length_m for x in a]
    assert s[0] == 0.0 and s[-1] == pytest.approx(traj.length)
    assert all(q > p for p, q in pairwise(s))
    # ~ length / speed slices at 1 s.
    assert len(a) == pytest.approx(traj.duration, rel=0.15)
    assert [x.index for x in a] == list(range(len(a)))


def test_true_state_sits_at_its_recorded_offsets(scenario):
    traj, slices = _track(scenario, cross_track_sigma_m=15.0, vertical_sigma_m=6.0)
    frame = traj.local_frame
    for sl in slices[::5]:
        base_wp = traj.point_at(sl.arc_length_m)
        base = frame.to_enu(base_wp.lat, base_wp.lon, base_wp.height)
        e, n, _ = traj.tangent_at(sl.arc_length_m)
        d = np.array([sl.state_enu.east - base.east, sl.state_enu.north - base.north])
        h = math.hypot(e, n)
        assert d @ np.array([-n / h, e / h]) == pytest.approx(sl.cross_track_m, abs=1e-6)  # left of track
        assert d @ np.array([e / h, n / h]) == pytest.approx(0.0, abs=1e-6)
        assert sl.state_enu.up - base.up == pytest.approx(sl.vertical_m, abs=1e-6)
        back = frame.to_enu(sl.state.lat, sl.state.lon, sl.state.height)
        assert (back.east, back.north, back.up) == pytest.approx((sl.state_enu.east, sl.state_enu.north, sl.state_enu.up), abs=1e-4)


def test_prediction_is_n1_from_the_previous_true_state(scenario):
    traj, slices = _track(scenario)
    c, straight = scenario.conops, 0
    for prev, cur in zip(slices[:-1:7], slices[1::7]):
        expected = predict(traj, prev.state, 1.0, c.tube_radius, c.vertical_containment)
        assert cur.prediction.arc_length_m == pytest.approx(expected.arc_length_m)
        err = cur.prediction_error_enu
        # The previous offset from the route is kept, so only its change since then is an error.
        assert err[2] == pytest.approx(cur.vertical_m - prev.vertical_m, abs=0.5)
        heading = math.radians(cur.prediction.heading_deg)
        if abs(traj.heading_at(prev.arc_length_m) - cur.prediction.heading_deg) < 1e-3:
            left = -err[0] * math.cos(heading) + err[1] * math.sin(heading)
            assert left == pytest.approx(cur.cross_track_m - prev.cross_track_m, abs=0.05)
            straight += 1
    assert straight >= 3


def test_wander_statistics_match_the_configured_scales(scenario):
    """Pool many seeds: OU offsets are stationary with the configured standard deviation."""
    cross, vert = [], []
    for seed in range(40):
        _, slices = _track(scenario, seed=seed, cross_track_sigma_m=12.0, vertical_sigma_m=4.0, correlation_time_s=5.0)
        cross += [s.cross_track_m for s in slices]
        vert += [s.vertical_m for s in slices]
    assert np.std(cross) == pytest.approx(12.0, rel=0.15)
    assert np.std(vert) == pytest.approx(4.0, rel=0.15)
    assert abs(np.mean(cross)) < 2.0


def test_attitude_heading_follows_the_trajectory(scenario):
    traj, slices = _track(scenario, yaw_sigma_deg=0.0, roll_sigma_deg=0.0, pitch_sigma_deg=0.0)
    for sl in slices[::4]:
        assert sl.attitude.yaw_deg == pytest.approx(traj.heading_at(sl.arc_length_m))
        assert sl.attitude.roll_deg == 0.0 and sl.attitude.pitch_deg == 0.0


def test_wander_config_validation():
    with pytest.raises(ValueError):
        WanderConfig(cross_track_sigma_m=-1.0)
    with pytest.raises(ValueError):
        WanderConfig.from_dict({"bogus": 1})
    assert WanderConfig.from_dict({"vertical_sigma_m": 3}).vertical_sigma_m == 3.0


def test_synthetic_streets_rasterize_as_chained_streets():
    lat0, lon0 = 37.3382, -121.8863
    spec = GridSpec(half_extent_m=300.0, block_m=100.0, diagonal=True)
    streets = synthetic_streets(lat0, lon0, spec)
    # 6 avenues + 6 streets, each split into 7 blocks, plus a 4-piece diagonal.
    assert len(streets) == 12 * 7 + 4
    masters = {s.attributes["STREETMASTERID"] for s in streets}
    assert len(masters) == 13
    assert all(s.attributes["FOCWIDTH"] in (*spec.widths_ft, spec.diagonal_width_ft) for s in streets)

    half = 0.0012
    b = Extent(xmin=lon0 - half, ymin=lat0 - half, xmax=lon0 + half, ymax=lat0 + half)
    label = GroundTruthBuilder().rasterize(streets, TileRef(21, 0, 0, b), 400, 400,
                                           from_bounds(b.xmin, b.ymin, b.xmax, b.ymax, 400, 400))  # fmt: skip
    roads = [s for s in label.segments if s.class_id == int(PanopticClass.ROAD)]
    # Block splits chain back into one instance per logical street.
    names = [s.name for s in roads]
    assert len(names) == len(set(names))
    assert any(len(s.segment_ids) > 1 for s in roads)
    assert sum(s.class_id == int(PanopticClass.INTERSECTION) for s in label.segments) >= 9
