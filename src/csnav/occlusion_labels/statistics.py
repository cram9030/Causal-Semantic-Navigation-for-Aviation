"""How often rows are clear, partial or hidden, how sure that is, and when a group has enough rows.

Plain numbers in and out: no geometry, files, web or viz. Counts are arrays of
shape ``(windows, 3)``, rows per window in `STATES` order; rates are fractions.

Rows in one window share trees and season, so they are not independent. The
model gives each window its own rates (docs/occlusion_labeling.md §5)::

    p ~ Dirichlet(alpha)      rho ~ Beta(a, b)
    theta_w ~ Dirichlet(p (1/rho - 1))      k_w ~ Multinomial(n_w, theta_w)

``theta_w`` is integrated out exactly and ``(p, rho)`` is evaluated on a grid,
so there is no sampling noise. The likelihood splits into one term per state for
fixed ``rho``, which keeps the grid cheap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

from csnav.occlusion_labels.config import STATES, PrecisionConfig

Rates = tuple[float, float, float]


@dataclass(frozen=True)
class RatePosterior:
    """Posterior of one group's rates (`STATES` order): mean and credible interval; ``rho`` the mean correlation."""

    mean: Rates
    low: Rates
    high: Rates
    rho: float
    windows: int
    rows: tuple[int, int, int]

    @property
    def half_width(self) -> float:
        """Half the width of the widest of the three intervals: the number the target is compared with."""
        return max(h - lo for h, lo in zip(self.high, self.low, strict=True)) / 2.0

    def rows_by_state(self) -> dict[str, int]:
        """Counted rows, keyed by state."""
        return dict(zip(STATES, self.rows, strict=True))

    def rates_by_state(self) -> dict[str, dict[str, float]]:
        """Each state's ``mean``, ``low`` and ``high``, as fractions."""
        return {s: {"mean": self.mean[i], "low": self.low[i], "high": self.high[i]} for i, s in enumerate(STATES)}


def _counts(counts: np.ndarray | Sequence[Sequence[int]]) -> np.ndarray:
    """As an ``(n, 3)`` int array without the windows that hold no usable row."""
    array = np.asarray(counts, dtype=np.int64).reshape(-1, len(STATES))
    if (array < 0).any():
        raise ValueError("counts must be >= 0")
    return array[array.sum(axis=1) > 0]


class RateModel:
    """The hierarchical model on a grid of ``n_p`` steps per rate and ``n_rho`` correlations."""

    def __init__(self, config: PrecisionConfig, n_p: int = 100, n_rho: int = 20) -> None:
        self.config = config
        self._n = n_p
        self._p = (np.arange(n_p) + 1.0 / 3.0) / n_p  # i + j + k = n_p - 1, so the three rates sum to 1
        self._rho = (np.arange(n_rho) + 0.5) / n_rho
        self._kappa = 1.0 / self._rho - 1.0
        i, j = np.meshgrid(np.arange(n_p), np.arange(n_p), indexing="ij")
        self._valid = i + j <= n_p - 1
        self._third = np.where(self._valid, n_p - 1 - i - j, 0)
        a, b = config.rho_prior
        self._log_rho_prior = (a - 1.0) * np.log(self._rho) + (b - 1.0) * np.log1p(-self._rho)
        self._state_terms: dict[int, np.ndarray] = {}
        self._total_terms: dict[int, np.ndarray] = {}

    def _state_term(self, k: int) -> np.ndarray:
        """log Gamma(kappa p + k) - log Gamma(kappa p), shape ``(n_p, n_rho)``."""
        if k not in self._state_terms:
            a = self._p[:, None] * self._kappa[None, :]
            self._state_terms[k] = gammaln(a + k) - gammaln(a)
        return self._state_terms[k]

    def _total_term(self, n: int) -> np.ndarray:
        if n not in self._total_terms:
            self._total_terms[n] = gammaln(self._kappa + n) - gammaln(self._kappa)
        return self._total_terms[n]

    def _weights(self, counts: np.ndarray) -> np.ndarray:
        """Posterior weight of every grid cell, shape ``(n_p, n_p, n_rho)``, summing to 1."""
        prior = (self.config.prior_alpha - 1.0) * np.log(self._p)[:, None]
        terms = []
        for state in range(len(STATES)):
            values, times = np.unique(counts[:, state], return_counts=True)
            terms.append(prior + sum((t * self._state_term(int(k)) for k, t in zip(values, times, strict=True)),
                                     np.zeros((self._n, len(self._rho)))))  # fmt: skip
        values, times = np.unique(counts.sum(axis=1), return_counts=True)
        total = sum((t * self._total_term(int(n)) for n, t in zip(values, times, strict=True)), np.zeros(len(self._rho)))
        log = terms[0][:, None, :] + terms[1][None, :, :] + terms[2][self._third] - total + self._log_rho_prior
        log[~self._valid] = -np.inf
        weights = np.exp(log - log.max())
        return weights / weights.sum()

    def posterior(self, counts: np.ndarray | Sequence[Sequence[int]]) -> RatePosterior:
        """Rates of one group. With no rows it is the prior. Windows without a usable row are ignored."""
        used = _counts(counts)
        weights = self._weights(used)
        over_p = weights.sum(axis=2)
        marginals = (over_p.sum(axis=1), over_p.sum(axis=0),
                     np.bincount(self._third[self._valid], over_p[self._valid], self._n))  # fmt: skip
        tail = (1.0 - self.config.ci) / 2.0
        edges = np.arange(self._n + 1) / self._n
        mean, low, high = [], [], []
        for marginal in marginals:
            cumulative = np.concatenate([[0.0], np.cumsum(marginal)])
            mean.append(float(marginal @ self._p))
            low.append(float(np.interp(tail, cumulative, edges)))
            high.append(float(np.interp(1.0 - tail, cumulative, edges)))
        return RatePosterior(tuple(mean), tuple(low), tuple(high), float(weights.sum(axis=(0, 1)) @ self._rho),
                             len(used), tuple(int(v) for v in used.sum(axis=0)))  # fmt: skip

    def is_done(self, posterior: RatePosterior) -> bool:
        """The stopping rule: precise enough, enough windows and, if asked for, enough rows of every state."""
        c = self.config
        return (posterior.windows >= c.min_windows and posterior.half_width <= c.target_half_width
                and (c.min_rows_per_state is None or min(posterior.rows) >= c.min_rows_per_state))  # fmt: skip

    def draw(self, counts: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """``n`` posterior draws: rates ``(n, 3)`` and correlations ``(n,)``."""
        weights = self._weights(_counts(counts))
        i, j, r = np.unravel_index(rng.choice(weights.size, size=n, p=weights.ravel()), weights.shape)
        return np.stack([self._p[i], self._p[j], self._p[self._third[i, j]]], axis=1), self._rho[r]


def stopping_point(model: RateModel, counts: Sequence[Sequence[int]]) -> int | None:
    """How many of the group's windows, in sampling order, first satisfy the stopping rule; ``None`` if none do.

    Replaying the prefixes is what makes the stopping point a function of the labels alone.
    """
    array = np.asarray(counts, dtype=np.int64).reshape(-1, len(STATES))
    usable = np.cumsum(array.sum(axis=1) > 0)
    for n in range(1, len(array) + 1):
        if usable[n - 1] >= model.config.min_windows and model.is_done(model.posterior(array[:n])):
            return n
    return None


@dataclass(frozen=True)
class Forecast:
    """How many more windows an unfinished group needs.

    ``low``/``high`` bound the count with 80 % predictive probability, ``None``
    where the windows run out first. ``enough`` is the probability that they do
    not; ``half_width_at_end`` the median precision if every window is labeled.
    """

    low: int | None
    high: int | None
    available: int
    enough: float
    half_width_at_end: float


def forecast(
    model: RateModel, counts: Sequence[Sequence[int]], upcoming_rows: Sequence[int], draws: int = 100, seed: int = 0
) -> Forecast:
    """Simulate the next windows, which hold ``upcoming_rows`` counted rows each, from the posterior predictive.

    Searches by bisection, as precision improves almost steadily with windows.
    """
    past = np.asarray(counts, dtype=np.int64).reshape(-1, len(STATES))
    coarse = RateModel(model.config, n_p=50, n_rho=10)
    if not len(upcoming_rows):
        return Forecast(None, None, 0, 0.0, model.posterior(past).half_width)
    rng = np.random.default_rng(seed)
    needed, at_end = [], []
    for p, rho in zip(*coarse.draw(past, draws, rng), strict=True):
        theta = rng.dirichlet(p * (1.0 / rho - 1.0) + 1e-9, size=len(upcoming_rows))
        future = np.array([rng.multinomial(n, t / t.sum()) for n, t in zip(upcoming_rows, theta, strict=True)])
        every = np.concatenate([past, future])
        final = coarse.posterior(every)
        at_end.append(final.half_width)
        if not coarse.is_done(final):
            needed.append(np.inf)
            continue
        low, high = 0, len(future)  # not done after `low`, done after `high`
        while high - low > 1:
            middle = (low + high) // 2
            if coarse.is_done(coarse.posterior(every[: len(past) + middle])):
                high = middle
            else:
                low = middle
        needed.append(high)
    ordered = np.sort(needed)
    bounds = [ordered[int(q * (draws - 1))] for q in (0.1, 0.9)]
    low, high = (None if np.isinf(b) else int(b) for b in bounds)
    return Forecast(low, high, len(upcoming_rows), float(np.isfinite(ordered).mean()), float(np.median(at_end)))


@dataclass(frozen=True)
class Agreement:
    """Two labelings of the same rows: share given the same state, and Cohen's kappa (``None`` if undefined)."""

    rows: int
    same: float | None
    kappa: float | None


def agreement(first: Sequence[str], second: Sequence[str]) -> Agreement:
    """Agreement between two lists of states, row by row."""
    if len(first) != len(second):
        raise ValueError("both labelings must cover the same rows")
    if not first:
        return Agreement(0, None, None)
    table = np.zeros((len(STATES), len(STATES)))
    for a, b in zip(first, second, strict=True):
        table[STATES.index(a), STATES.index(b)] += 1
    table /= table.sum()
    same = float(np.trace(table))
    chance = float(table.sum(axis=1) @ table.sum(axis=0))
    return Agreement(len(first), same, None if chance >= 1.0 else (same - chance) / (1.0 - chance))
