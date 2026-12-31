"""The credible intervals hold the truth as often as they claim, stopping rule included."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import beta

from csnav.occlusion_labels.config import PrecisionConfig
from csnav.occlusion_labels.statistics import RateModel, agreement, forecast, stopping_point

CONFIG = PrecisionConfig(target_half_width=0.10, ci=0.9, min_windows=8, min_rows_per_state=None, prior_alpha=1.0,
                         rho_prior=(1.0, 3.0), unsure_warn_share=0.1)  # fmt: skip


def simulate(rng, p, rho, rows_per_window, windows):
    n = 1 + rng.poisson(rows_per_window - 1, size=windows)
    theta = rng.dirichlet(np.asarray(p) * (1 / rho - 1), size=windows)
    return np.array([rng.multinomial(a, t) for a, t in zip(n, theta)])


@pytest.mark.parametrize("p, rho", [((0.6, 0.25, 0.15), 0.4), ((0.85, 0.10, 0.05), 0.15)])
def test_intervals_cover_the_truth_under_the_stopping_rule(p, rho):
    """Correlated rows, labeling stopped at the first moment the rule allows it: 90 % must still mean 90 %."""
    model, rng, runs = RateModel(CONFIG, n_p=50, n_rho=10), np.random.default_rng(0), 250
    ours, plain = [], []
    for _ in range(runs):
        counts = simulate(rng, p, rho, 4, 90)
        stop = stopping_point(model, counts)
        assert stop is not None
        post = model.posterior(counts[:stop])
        ours.append([lo <= t <= hi for lo, hi, t in zip(post.low, post.high, p)])
        # The plain model: all rows pooled into one Dirichlet, same rule.
        for n in range(CONFIG.min_windows, len(counts) + 1):
            k = counts[:n].sum(axis=0)
            low, high = beta.ppf([[0.05], [0.95]], 1 + k, 2 + k.sum() - k)
            if (high - low).max() <= 0.2:
                break
        plain.append([lo <= t <= hi for lo, hi, t in zip(low, high, p)])
    assert 0.85 <= np.mean(ours) <= 0.96
    assert np.mean(plain) < np.mean(ours) - 0.03
    if rho == 0.4:
        assert np.mean(plain) < 0.78


def test_posterior_of_one_row_per_window_is_the_plain_dirichlet():
    """With one row per window correlation cannot matter, so the exact Beta marginals must come back."""
    k = np.array([30, 12, 6])
    post = RateModel(CONFIG).posterior(np.repeat(np.eye(3, dtype=int), k, axis=0))
    low, high = beta.ppf([[0.05], [0.95]], 1 + k, 2 + k.sum() - k)
    assert post.low == pytest.approx(low, abs=0.006)
    assert post.high == pytest.approx(high, abs=0.006)
    assert post.mean == pytest.approx((1 + k) / (3 + k.sum()), abs=0.004)
    assert post.rows == (30, 12, 6)


def test_alike_rows_widen_the_interval():
    model = RateModel(CONFIG)
    mixed = model.posterior([[2, 1, 1]] * 20)
    alike = model.posterior([[4, 0, 0]] * 10 + [[0, 4, 0]] * 5 + [[0, 0, 4]] * 5)
    assert alike.rho > 0.6 > 0.2 > mixed.rho
    assert alike.half_width > 1.5 * mixed.half_width


def test_stopping_rule():
    model = RateModel(CONFIG)
    lucky = [[6, 0, 0]] * 30
    assert stopping_point(model, lucky) == 8  # precise long before, held back by min_windows
    assert stopping_point(model, [[0, 0, 0]] * 20 + lucky) == 28  # windows without a usable row don't count
    assert stopping_point(model, lucky[:7]) is None
    wants_hidden = RateModel(replace(CONFIG, min_rows_per_state=2))
    assert stopping_point(wants_hidden, lucky) is None
    assert model.posterior([]).half_width > 0.3


def test_forecast_shrinks_with_labels_and_says_when_windows_run_out():
    model, rng = RateModel(CONFIG), np.random.default_rng(1)
    counts = simulate(rng, (0.6, 0.25, 0.15), 0.2, 4, 60)
    early, late = (forecast(model, counts[:n], [4] * 100) for n in (4, 16))
    assert early.low is not None and late.high is not None
    assert late.high < early.high
    assert late.low <= late.high
    short = forecast(model, counts[:4], [4] * 5)
    assert (short.low, short.high, short.enough) == (None, None, 0.0)
    assert short.half_width_at_end > 0.1
    assert forecast(model, counts[:4], []).available == 0


def test_agreement():
    states = ["clear"] * 5 + ["partial"] * 3 + ["hidden"] * 2
    assert agreement(states, states).kappa == pytest.approx(1.0)
    changed = ["partial", *states[1:]]
    # 9 of 10 alike; by chance 0.5*0.4 + 0.3*0.4 + 0.2*0.2 = 0.36
    result = agreement(states, changed)
    assert (result.same, result.kappa) == (pytest.approx(0.9), pytest.approx(0.54 / 0.64))
    assert agreement([], []).same is None
    assert agreement(["clear"], ["clear"]).kappa is None
