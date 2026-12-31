"""Error decomposition, the rule for right CSJ rows, and occluded segmentations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from csnav.geometry.centerline_match import rows_under
from csnav.sim.segmenters import OracleSource
from csnav.sim.slice_scoring import (
    SliceScore,
    rows_right,
    score_prediction,
    summarize,
)
from tests.causal_model.scenes import make_scene
from tests.scene_graph.conftest import CAM, GROUND_M, render, waypoint
from tests.scene_graph.conftest import grid_manifest, grid_streets  # noqa: F401  (fixtures)
from tests.sim.occluded import OccludedSource


def test_rows_under_measures_overlap_along_the_detection():
    track = np.array([[0.0, 0.0], [100.0, 0.0]])
    rows = {"a": [np.array([[-50.0, 1.0], [30.0, 1.0]])], "b": [np.array([[30.0, 1.0], [95.0, 1.0]])],
            "c": [np.array([[95.0, 1.0], [200.0, 1.0]])], "d": [np.array([[100.0, 1.0], [150.0, 1.0]])]}  # fmt: skip
    got = rows_under(track, rows)
    assert got == pytest.approx({"a": 30.0, "b": 65.0, "c": 5.0, "d": 0.0})
    assert rows_right(("a", "b"), got) and rows_right(("a", "b", "c"), got)  # c is optional: only 5 m of it
    assert not rows_right(("a",), got) and not rows_right(("a", "b", "d"), got) and not rows_right((), got)


def test_errors_split_along_and_across_the_flight(grid_streets, grid_manifest):  # noqa: F811
    scene = make_scene(grid_streets, grid_manifest, np.random.default_rng(3))
    pose = scene.evidence.pose
    # The truth is 30 m north-east of the prediction and 5 m above it; the flight heads north-east.
    truth = np.array(pose.position_enu) + [30 / math.sqrt(2), 30 / math.sqrt(2), 5.0]
    score = score_prediction(scene.evidence, truth, 45.0, 0, 0, "r")
    assert (score.horizontal_m, score.along_m, score.cross_m, score.height_m) == pytest.approx((30, -30, 0, -5), abs=1e-6)
    assert score.nees == pytest.approx(900 / pose.covariance_enu[0, 0])
    assert score_prediction(scene.evidence, truth, 135.0, 0, 0, "r").cross_m == pytest.approx(30, abs=1e-6)


def test_summary_leaves_unmatched_slices_out_of_the_claimed_probability():
    base = dict(track=0, along_m=0.0, cross_m=0.0, height_m=0.0, nees=1.0, run="r", source="updated")
    scores = [SliceScore(index=0, horizontal_m=1.0, ids_right=1, ids_given=2, p_ca=0.6, **base),
              SliceScore(index=1, horizontal_m=3.0, p_ca=1.0, **base)]  # fmt: skip
    out = summarize(iter(scores))["r"]["updated"]
    assert out["horizontal_m"]["median"] == 2.0 and out["horizontal_m"]["max"] == 3.0
    assert (out["ids_right"], out["all_ids_right"], out["p_ca_mean"], out["slices_without_a_match"]) == (0.5, 0.0, 0.6, 1)


def test_occlusion_breaks_roads_up_and_keeps_their_identity(grid_streets):  # noqa: F811
    from csnav.geometry.camera import Attitude

    label = render(waypoint(0.0, 0.0, 260.0), Attitude(0, 0, 0), grid_streets)
    assert label.semantic.shape == (CAM.image_height_px, CAM.image_width_px) and GROUND_M == 10.0
    roads = {s.instance_id for s in label.segments if not s.intersection_segment_ids}
    seg = OccludedSource(OracleSource(), 1.0, 6, 28.0, seed=1).segment(label)
    pieces = {i: t for i, t in seg.true_instance.items() if t in roads}
    assert len(pieces) > len(roads)
    for i, true_id in pieces.items():
        assert (label.instance[seg.instance == i] == true_id).all()
    assert ((seg.semantic > 0) == (seg.instance > 0)).all() and set(seg.scores) == set(seg.true_instance)
    untouched = OccludedSource(OracleSource(), 0.0, 6, 28.0).segment(label)
    assert (untouched.instance == label.instance).all()
