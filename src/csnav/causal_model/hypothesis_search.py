"""Which sets of CSJ IDs are worth scoring: a beam search over the detections, intersections first.

The scores here are cheap stand-ins for the model's probability
(`csnav.causal_model.hypothesis_score`); they decide only what is looked at.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, norm

from csnav.causal_model.config import LEG_CHOICES
from csnav.causal_model.localization import StateBelief, fuse, update
from csnav.causal_model.slice_problem import (
    FLOOR,
    NONE,
    PART,
    Fit,
    Match,
    SliceProblem,
)

#: Softness of a row boundary along the road, meters.
EDGE_M = 2.0


@dataclass(frozen=True)
class PartialSet:
    """A partly built set of IDs during the search."""

    score: float
    belief: StateBelief
    matches: tuple[Match, ...] = ()
    junctions: tuple[tuple[int, int], ...] = ()


def _along(fit: Fit, window: tuple[float, float], belief: StateBelief) -> float:
    """P(the slide along the run falls in ``window``) under ``belief``."""
    h = np.array([*fit.tangent, fit.tangent @ fit.middle])
    sd = math.hypot(math.sqrt(max(float(h @ belief.cov @ h), 0.0)), EDGE_M)
    mean = float(fit.shift(belief.mean)[0])
    low, high = ((w - mean) / (sd * math.sqrt(2.0)) for w in window)
    return max(0.5 * (math.erf(high) - math.erf(low)), FLOOR)


def _overlaps(p: SliceProblem, fits: dict[tuple[int, int], Fit], new: Match, old: tuple[Match, ...]) -> bool:
    a, b = fits[new.det, new.run].span
    for m in old:
        if m.run == new.run:
            c, d = fits[m.det, m.run].span
            if min(b, d) - max(a, c) > p.mech.end_tolerance_m:
                return True
    return False


def _road_options(p: SliceProblem) -> tuple[list[list[Match]], dict[tuple[int, int], Fit]]:
    """Per road detection, the chains of rows it could show, gated against the prediction; and the fits behind them."""
    gate = math.sqrt(chi2.ppf(p.config.gate_probability, 1))
    fits: dict[tuple[int, int], Fit] = {}
    options: list[list[Match]] = []
    for i, det in enumerate(p.dets):
        found = []
        may_match = p.clean[det.instance_id] or p.config.occluded_roads == "localize"
        for r, run in enumerate(p.runs if may_match else ()):
            fit = p.fit(i, run, p.prior.mean) if p.width_ok(i, run) else None
            if fit is None:
                continue
            m = fit.measurements[0]
            sd = math.sqrt(float((m.H @ p.prior.cov @ m.H.T + m.R)[0, 0]))
            if abs(m.z[0]) > gate * sd or abs(fit.bearing_error_deg) > gate * p.mech.bearing_sigma_deg:
                continue
            fits[i, r] = fit
            for first in range(len(run.rows)):
                for last in range(first, len(run.rows)):
                    match = Match(i, r, first, last)
                    low, high = p.window(match, fit)
                    if low < high and _along(fit, (low, high), p.prior) > 1e-4:
                        found.append(match)
        options.append(found)
    return options, fits


def search(p: SliceProblem) -> list[PartialSet]:
    """The most promising complete sets of IDs (a beam search; the scores here only decide what to look at)."""
    joint, mech = p.config.mode == "joint", p.mech
    options, fits = _road_options(p)
    p_none = p.state_prior @ p.outcomes[:, NONE]
    shown = np.log((1.0 - p_none) / p_none)  # per row: seen against not seen
    beam = [PartialSet(0.0, p.prior)]
    gate2 = chi2.ppf(p.config.gate_probability, 2)
    for q in range(len(p.obs_junctions)):
        grown = [PartialSet(b.score + math.log(mech.fp_junction_per_m2 / LEG_CHOICES), b.belief, b.matches, b.junctions) for b in beam]
        for j in range(len(p.junctions)):
            m, legs = p.junction_fit(q, j, PART), p.log_legs(q, j)
            S = m.H @ p.prior.cov @ m.H.T + m.R
            if float(m.z @ np.linalg.solve(S, m.z)) > gate2:
                continue
            for b in beam:
                if any(used == j for _, used in b.junctions):
                    continue
                prior = p.junction_prior[j]
                log_p, belief = max(
                    ((lp + math.log(prior[x] / prior[NONE]), after) for x in p.seen_as(q)
                     for after, lp in [update(b.belief if joint else p.prior, p.junction_fit(q, j, x))]),
                    key=lambda c: c[0],
                )  # fmt: skip
                score = b.score + log_p + legs
                grown.append(PartialSet(score, belief if joint else p.prior, b.matches, (*b.junctions, (q, j))))
        beam = sorted(grown, key=lambda b: -b.score)[: p.config.beam_width]

    nodes, weights = p.nodes
    row_length = p.sample_weight.sum(axis=0)
    mean_rate = p.state_prior @ p.rates
    for i, det in enumerate(p.dets):
        near = norm.pdf(p.row_distance(i, nodes), 0.0, mech.piece_sigma_m) if p.roads else np.zeros((len(nodes), 0))
        pool = math.log(mech.fp_road_per_m2 + float(weights @ (near / np.maximum(row_length, 1.0)) @ mean_rate))
        grown = [PartialSet(b.score + pool + p.log_uniform, b.belief, b.matches, b.junctions) for b in beam]
        for match in options[i]:
            fit, run = fits[i, match.run], p.runs[match.run]
            rows = run.rows[match.first : match.last + 1]
            window = p.window(match, fit)
            size = max(run.edges[match.last, 1] - run.edges[match.first, 0], det.length_m)
            fixed = fit.log_fixed - math.log(size) + float(shown[list(rows)].sum())
            for b in beam:
                if _overlaps(p, fits, match, b.matches):
                    continue
                belief, log_p = fuse(b.belief if joint else p.prior, fit.measurements)
                score = b.score + log_p + fixed + math.log(_along(fit, window, belief)) + p.log_topology(det, rows, b.junctions)
                grown.append(PartialSet(score, belief if joint else p.prior, (*b.matches, match), b.junctions))
        beam = sorted(grown, key=lambda b: -b.score)[: p.config.beam_width]
    return beam[: p.config.max_hypotheses]
