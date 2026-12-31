"""The filter loop: slices touch each other only through the state between them (testing priority 3)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import yaml

import tests.scripts.test_visualize_slices as v4
from csnav.causal_model.config import Mechanisms, SolverConfig
from csnav.causal_model.filter_loop import FilterLoop, Frame
from csnav.data.arcgis.streets import segments_from_geojson
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.scene_graph.slice_builder import SliceBuilder
from csnav.sim.frames import StreetIndex
from csnav.sim.segmenters import OracleSource
from csnav.sim.track_io import read_tracks
from csnav.trajectory.config import load_scenario
from csnav.trajectory.manifest import ManifestBundle
from csnav.viz.slice_view import render_slice
from tests.scene_graph.conftest import FlatGround


@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    """``(loop, start, frames, truth)``: five slices of the dev scenario over a synthetic grid of streets."""
    import json

    root = tmp_path_factory.mktemp("flight")
    params = v4._world(root, {})
    with pytest.MonkeyPatch.context() as mp:
        for name, out in (("simulate_flights", "tracks.parquet"), ("build_sim_manifests", "manifests.json")):
            script = v4._script(name)
            mp.setattr(script, "Navd88ToWgs84", v4._ShiftConverter)
            assert script.main(["--params", str(params), "--output", str(root / "sim" / out)]) == 0
    stored = [s for s in read_tracks(root / "sim/tracks.parquet") if s.track == 0][:5]
    scenario = load_scenario(yaml.safe_load(params.read_text())["causal_model"]["sim"]["scenario"])
    builder = SliceBuilder(scenario.conops, FlatGround(stored[0].ground_height_m))
    streets = StreetIndex(segments_from_geojson(json.loads((root / "streets.geojson").read_text())))
    frames = [Frame(s.truth.time_s, s.truth.attitude,
                    render_slice(s, streets, OracleSource(), builder.camera, GroundTruthBuilder()).segmentation) for s in stored]  # fmt: skip
    loop = FilterLoop(builder, ManifestBundle.load(root / "sim/manifests.json"), scenario.trajectory_set.primary,
                      Mechanisms(), SolverConfig())  # fmt: skip
    return loop, stored[0].truth.prediction, frames, [s.truth for s in stored]


def _answer(step):
    w = step.posterior.waypoint
    return w.lat, w.lon, w.height, step.solution.best.roads, step.posterior.occlusion


def test_the_chain_follows_the_aircraft(flight):
    loop, start, frames, truth = flight
    steps = list(loop.run(start, frames))
    assert steps[0].previous is None and steps[0].evidence.prediction is start
    for before, step in zip(steps, steps[1:]):
        assert step.previous is before.posterior
        assert step.evidence.prediction.arc_length_m > before.evidence.prediction.arc_length_m
    frame = loop.trajectory.local_frame
    for step, t in zip(steps, truth):
        p = frame.to_enu(step.posterior.waypoint.lat, step.posterior.waypoint.lon, step.posterior.waypoint.height)
        assert np.hypot(p.east - t.state_enu.east, p.north - t.state_enu.north) < 1.5
        assert step.posterior.waypoint.time == t.time_s


def test_a_later_slice_cannot_change_an_earlier_one(flight):
    loop, start, frames, _ = flight
    blank = type(frames[3].panoptic)(**{**vars(frames[3].panoptic), "semantic": np.zeros_like(frames[3].panoptic.semantic),
                                        "instance": np.zeros_like(frames[3].panoptic.instance)})  # fmt: skip
    changed = [*frames[:3], replace(frames[3], panoptic=blank), frames[4]]
    a, b = list(loop.run(start, frames)), list(loop.run(start, changed))
    assert [_answer(s) for s in a[:3]] == [_answer(s) for s in b[:3]]
    assert _answer(a[3]) != _answer(b[3])


def test_a_slice_depends_on_the_past_only_through_the_state_before_it(flight):
    """The Markov property: hand slice 3 the same state, and how it was reached does not matter."""
    loop, start, frames, _ = flight
    steps = list(loop.run(start, frames))
    before = steps[2].posterior
    alone = loop.step(loop.predict(before, frames[3].time_s), frames[3], before)
    assert _answer(alone) == _answer(steps[3])


def test_occlusion_is_handed_on_and_can_be_forgotten(flight):
    """A row keeps what the slice before found of it, faded by the time between; with no memory each starts from the prior."""
    loop, start, frames, _ = flight
    first, second = list(loop.run(start, frames[:2]))
    assert first.occlusion_prior == {} and second.occlusion_prior
    for row, now in second.occlusion_prior.items():
        width = next(k.width_m for k in second.evidence.candidates.roads if k.segment_id == row)
        change = np.array(loop.mechanisms.occlusion_transition(width, frames[1].time_s - frames[0].time_s))
        assert now == pytest.approx(np.array(first.posterior.occlusion[row]) @ change)
        assert sum(second.posterior.occlusion[row]) == pytest.approx(1.0)
    forgetful = FilterLoop(loop.builder, loop.manifests, loop.trajectory, replace(loop.mechanisms, occlusion_change_per_s=1.0), loop.config)
    _, again = list(forgetful.run(start, frames[:2]))
    for row, now in again.occlusion_prior.items():
        width = next(k.width_m for k in again.evidence.candidates.roads if k.segment_id == row)
        assert now == pytest.approx(loop.mechanisms.occlusion_rates(width))
