"""ConfusionMatrix counts, block bootstrap, NoisePriors round trip and sampling, O(1)-memory streaming."""

from __future__ import annotations

import math
import tracemalloc

import numpy as np
import pytest

from csnav.segmentation.confusion_matrix import MISSED, ConfusionMatrix, Counts, tile_area_m2
from csnav.segmentation.metrics import InstancePair, TileMatch
from csnav.segmentation.noise_priors import NoisePriors

ROAD, INT = 1, 2


def tile(detected=0, missed=0, swapped=0, fps=0):
    m = TileMatch()
    m.pairs = [InstancePair(ROAD, ROAD, 0.8, 0.9)] * detected + [InstancePair(ROAD, INT, 0.6, 0.55)] * swapped
    m.missed = [ROAD] * missed
    m.false_positives = [(INT, 0.3)] * fps
    return m


class Once:
    """An iterable that raises if consumed twice - proves single-pass consumption."""

    def __init__(self, gen):
        self.gen, self.used = gen, False

    def __iter__(self):
        if self.used:
            raise AssertionError("consumed twice")
        self.used = True
        return iter(self.gen)


def test_tile_area_in_enu():
    # 0.001 deg x 0.001 deg at 37.34 N: ~111.0 m (lat) x ~88.4 m (lon)
    area = tile_area_m2((-121.890, 37.3395, -121.889, 37.3405))
    expected = 111_000 * 0.001 * 111_320 * 0.001 * math.cos(math.radians(37.34))
    assert area == pytest.approx(expected, rel=0.01)


def test_counts_and_rates():
    c = Counts()
    c.add_tile(tile(detected=6, missed=2, swapped=2, fps=3), area_m2=1e6)
    assert c.outcome[ROAD, ROAD] == 6 and c.outcome[ROAD, INT] == 2 and c.outcome[ROAD, MISSED] == 2
    assert c.p_detect(ROAD) == pytest.approx(0.8)
    assert c.p_correct_class(ROAD) == pytest.approx(0.75)
    assert c.fp_rate_per_km2(INT) == pytest.approx(3.0)
    assert c.score_tp_hist[ROAD].sum() == 6 and c.score_fp_hist[INT].sum() == 2 + 3


def test_streaming_single_pass_and_bounded_memory():
    n = 20_000

    def gen():
        for i in range(n):
            yield tile(detected=2, missed=i % 2, fps=i % 3 == 0), (i // 100, 0), 225.0

    tracemalloc.start()
    cm = ConfusionMatrix.from_validation(Once(gen()), "big")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total = cm.total()
    assert total.tiles == n and len(cm.blocks) == n // 100
    # 200 blocks of fixed-size counts; nothing grows with tile count beyond that.
    assert peak < 10 * 1024 * 1024


def test_block_bootstrap_brackets_point_estimate_and_is_seeded():
    cm = ConfusionMatrix("s")
    rng = np.random.default_rng(0)
    for b in range(40):
        for _ in range(10):
            cm.update(tile(detected=int(rng.integers(3, 6)), missed=int(rng.integers(0, 3)), fps=int(rng.integers(0, 2))), (b, 0), 225.0)
    ci = cm.bootstrap(200, seed=1, ci=0.9)
    point = cm.total().p_detect(ROAD)
    lo, hi = ci["road"]["p_detect"]
    assert lo < point < hi
    assert ci == cm.bootstrap(200, seed=1, ci=0.9)


def test_block_bootstrap_reflects_spatial_correlation():
    """Blocks that are all-detected or all-missed give a much wider interval than mixed blocks."""
    clustered, mixed = ConfusionMatrix(), ConfusionMatrix()
    for b in range(20):
        clustered.update(tile(detected=10) if b % 2 else tile(missed=10), (b, 0), 1.0)
        mixed.update(tile(detected=5, missed=5), (b, 0), 1.0)
    w_clustered = np.diff(clustered.bootstrap(300)["road"]["p_detect"])[0]
    w_mixed = np.diff(mixed.bootstrap(300)["road"]["p_detect"])[0]
    assert w_clustered > 5 * max(w_mixed, 1e-9)


def test_confusion_round_trip(tmp_path):
    cm = ConfusionMatrix("strict:x")
    cm.update(tile(detected=3, missed=1, fps=2), (5, 6), 100.0)
    path = tmp_path / "cm.json"
    cm.save(path)
    again = ConfusionMatrix.load(path)
    assert again.stratum == "strict:x" and list(again.blocks) == ["5_6"]
    assert np.array_equal(again.total().outcome, cm.total().outcome)


def priors_from_counts(detected=800, missed=200, swapped=0, fps=50, area_m2=2e6):
    cm = ConfusionMatrix()
    cm.update(tile(detected=detected, missed=missed, swapped=swapped, fps=fps), (0, 0), area_m2)
    return NoisePriors(
        scale_stratum="native_6cm", gsd_m=0.06, default_stratum="holdout_strict/pooled",
        strata={"holdout_strict/pooled": {c: cm.noise_prior(c) for c in ("road", "intersection")}},
        ci={"holdout_strict/pooled": cm.bootstrap(10)},
    )


def test_noise_priors_posteriors_and_round_trip(tmp_path):
    priors = priors_from_counts(detected=600, missed=200, swapped=200)
    road = priors.strata["holdout_strict/pooled"]["road"]
    assert road.p_detect_beta == (801.0, 201.0)
    assert road.class_dirichlet == {"road": 601.0, "intersection": 201.0}
    assert road.p_detect_mean == pytest.approx(801 / 1002)
    inter = priors.strata["holdout_strict/pooled"]["intersection"]
    assert inter.fp_rate_mean == pytest.approx(50.5 / 2.0)
    path = tmp_path / "priors.json"
    priors.save(path)
    again = NoisePriors.load(path)
    assert again.to_dict() == priors.to_dict()
    assert any("proxy labels" in c for c in again.caveats)


def test_kernel_sampling_reproduces_stored_rates():
    """The priors must flow into a usable mechanism: sampled rates match the stored counts (CLAUDE.md priority 4)."""
    priors = priors_from_counts(detected=600, missed=200, swapped=200, fps=50, area_m2=2e6)
    rng = np.random.default_rng(0)
    for propagate in (False, True):
        kernel = priors.kernel("road", propagate_uncertainty=propagate)
        totals = {"detected_as/road": 0, "detected_as/intersection": 0, "missed": 0}
        for _ in range(2000):
            out = kernel.sample(rng, n_true=10, area_km2=0.0)
            for k in totals:
                totals[k] += out[k]
        n = 2000 * 10
        assert totals["missed"] / n == pytest.approx(200 / 1000, abs=0.01)
        assert totals["detected_as/intersection"] / (n - totals["missed"]) == pytest.approx(200 / 800, abs=0.015)
    fp_kernel = priors.kernel("intersection", propagate_uncertainty=False)
    fps = [fp_kernel.sample(rng, n_true=0, area_km2=1.0)["false_positives"] for _ in range(4000)]
    assert np.mean(fps) == pytest.approx(25.25, rel=0.05)
    observed = [kernel.observe_instance(rng) for _ in range(5000)]
    assert observed.count(None) / 5000 == pytest.approx(0.2, abs=0.02)
    with pytest.raises(KeyError):
        priors.kernel("road", stratum="nope")
