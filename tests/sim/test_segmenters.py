"""Simulated segmentation sources (Phase 3 plan §7.4): identities, detection noise, width noise."""

from __future__ import annotations

import numpy as np
import pytest

from csnav.data.ground_truth.labels import PanopticClass
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.segmentation.features import extract_frame_features
from csnav.sim.frames import StreetIndex, render_label_frame
from csnav.sim.segmenters import FixedKernel, NoisyOracleSource, OracleSource
from tests.segmentation.test_confusion_priors import priors_from_counts
from tests.sim.test_frames import _view, streets  # noqa: F401  (fixture)

ROAD, INT = int(PanopticClass.ROAD), int(PanopticClass.INTERSECTION)


@pytest.fixture(scope="module")
def label(streets):  # noqa: F811
    return render_label_frame(GroundTruthBuilder(), StreetIndex(streets), _view(height=200.0, yaw=10.0))


def _noisy(p_road=1.0, p_int=1.0, swap=0.0, fp=0.0, **kw):
    return NoisyOracleSource(
        kernels={
            "road": FixedKernel("road", p_road, swap, fp),
            "intersection": FixedKernel("intersection", p_int, 0.0, 0.0),
        },
        **kw,
    )


def test_oracle_is_the_label_with_identity_truth(label):
    seg = OracleSource().segment(label)
    assert np.array_equal(seg.instance, label.instance)
    assert seg.true_instance == {i: i for i in seg.scores}
    assert set(seg.scores) == {s.instance_id for s in label.segments}


def test_noise_free_kernel_reproduces_the_oracle(label):
    seg = _noisy(width_sigma_px=0.0).segment(label)
    assert np.array_equal(seg.instance, label.instance) and np.array_equal(seg.semantic, label.semantic)


def test_missed_swapped_and_false_positive_instances(label):
    assert not _noisy(p_road=0.0, p_int=0.0).segment(label).instance.any()
    seg = _noisy(swap=1.0, width_sigma_px=0.0).segment(label)
    roads = [s.instance_id for s in label.segments if s.class_id == ROAD]
    for rid in roads:
        assert set(np.unique(seg.semantic[seg.instance == rid]).tolist()) == {INT}
    seg = _noisy(fp=2000.0, width_sigma_px=0.0, seed=4).segment(label)
    fps = [i for i, t in seg.true_instance.items() if t == 0]
    assert fps and all(seg.scores[i] == 0.6 for i in fps)
    assert all(i > label.instance.max() for i in fps)
    # FPs never overwrite true instances.
    for s in label.segments:
        assert np.array_equal(seg.instance[label.instance == s.instance_id] == s.instance_id,
                              np.ones((label.instance == s.instance_id).sum(), bool))  # fmt: skip


def test_detection_rate_follows_the_kernel(label):
    n_true = n_hit = 0
    src = _noisy(p_road=0.7, width_sigma_px=0.0, seed=1)
    roads = {s.instance_id for s in label.segments if s.class_id == ROAD}
    for _ in range(150):
        seg = src.segment(label)
        n_true += len(roads)
        n_hit += len(roads & set(seg.true_instance))
    assert n_hit / n_true == pytest.approx(0.7, abs=0.05)


def test_width_bias_moves_the_measured_width(label):
    base = {r.instance_id: r.width_px_median for r in extract_frame_features(label.semantic, label.instance).roads
            if r.n_width_samples >= 10}  # fmt: skip
    seg = _noisy(width_bias_px=4.0, width_sigma_px=0.0).segment(label)
    shifted = {r.instance_id: r.width_px_median for r in extract_frame_features(seg.semantic, seg.instance).roads}
    assert base
    for rid, w in base.items():
        assert shifted[rid] - w == pytest.approx(4.0, abs=1.0)


def test_kernels_from_phase2_noise_priors(label):
    priors = priors_from_counts(detected=500, missed=500, fps=0, area_m2=1e9)
    src = NoisyOracleSource.from_noise_priors(priors, propagate_uncertainty=False, width_sigma_px=0.0, seed=2)
    roads = {s.instance_id for s in label.segments if s.class_id == ROAD}
    hits = sum(len(roads & set(src.segment(label).true_instance)) for _ in range(120))
    assert hits / (120 * len(roads)) == pytest.approx(0.5, abs=0.07)
    with pytest.raises(ValueError):
        NoisyOracleSource(kernels={"road": FixedKernel("road", 1.0)})
