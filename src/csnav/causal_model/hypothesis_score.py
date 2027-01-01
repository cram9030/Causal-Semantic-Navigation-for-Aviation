"""The model's probability of one complete set of CSJ IDs, and what it implies for the state and the hidden states.

`score` sums the true position out on a grid and the hidden states of rows,
streets and intersections out exactly or by message passing
(`csnav.causal_model.streets`). The formulas are in `docs/phase3_n4_math.md`.

In ``joint`` mode the grid covers the position given this set of IDs, and every
factor is multiplied at each position. In ``two_stage`` mode it covers the
prediction, and each factor is averaged over it on its own; that grid is the
same for every set, so the caller makes it once (`PositionGrid.of_prediction`).

Frame: slice ENU, meters. In array shapes, ``Q`` is the number of grid positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from csnav.causal_model.config import JUNCTION_OUTCOMES, LEG_CHOICES
from csnav.causal_model.hypothesis_search import EDGE_M, PartialSet
from csnav.causal_model.localization import StateBelief, belief_nodes, fuse, update
from csnav.causal_model.slice_problem import FLOOR, NONE, WHOLE, Fit, SliceProblem
from csnav.causal_model.solution import Hypothesis
from csnav.causal_model.streets import Factor, RowStates

_SWEEPS = 2  # times evidence is passed on between rows through intersections and pieces
_MAX_VARIANTS = 8  # ways of seeing the matched discs whole or in part, kept per set of IDs
_VARIANT_NATS = 7.0  # ... if at most this much less likely than the best one
_MIN_PIECE_SHARE = 1e-4  # rows less likely than this to be a piece's source are not listed


class PositionGrid:
    """State errors to average over, ``nodes`` ``(Q, 3)`` with ``weights`` ``(Q,)``, and what the camera sees at each.

    ``visible`` ``(Q, rows)`` is meters of each row in the footprint, ``seen``
    whether that counts as in view, ``junctions_in_view`` ``(Q, junctions)`` 0 or 1.
    """

    def __init__(self, p: SliceProblem, nodes: np.ndarray, weights: np.ndarray) -> None:
        self.nodes, self.weights = nodes, weights
        self.visible = p.visible_length(nodes)
        self.seen = self.visible >= p.mech.min_visible_m
        self.junctions_in_view = p.junctions_in_view(nodes).astype(float)
        self._problem, self._near = p, {}

    @classmethod
    def of_prediction(cls, p: SliceProblem) -> PositionGrid:
        """The grid over the prediction's own uncertainty."""
        return cls(p, *p.nodes)

    def near(self, i: int) -> np.ndarray:
        """``(Q, rows)``: density (per m^2) of detection ``i`` lying where it does if it is a piece of each row."""
        if i not in self._near:
            across = norm.pdf(self._problem.row_distance(i, self.nodes), 0.0, self._problem.mech.piece_sigma_m)
            self._near[i] = across * self.seen / np.maximum(self.visible, 1.0)
        return self._near[i]


@dataclass(frozen=True)
class _Variant:
    """One way of having seen the matched discs, whole or in part, and the position it implies."""

    log_position: float  # ln p of the measurements
    belief: StateBelief
    outcomes: tuple[int, ...]  # one per matched junction


@dataclass(frozen=True)
class _Located:
    """Position from one set of IDs. ``variants`` are most probable first; ``variant_of`` ``(Q,)`` is ``None`` in two stages."""

    variants: list[_Variant]
    fits: dict[int, Fit]  # by detection index
    log_position: float
    grid: PositionGrid
    variant_of: np.ndarray | None


def _variants(p: SliceProblem, belief: StateBelief, log_p: float, junctions: tuple[tuple[int, int], ...]) -> list[_Variant]:
    """Adds the junction centers to a position that the roads gave. Most probable first."""
    kept = [(log_p, _Variant(log_p, belief, ()))]
    for q, j in junctions:
        grown = []
        for score, v in kept:
            for x in p.seen_as(q):
                after, lp = update(v.belief, p.junction_fit(q, j, x))
                grown.append((score + lp + math.log(p.junction_prior[j][x]), _Variant(v.log_position + lp, after, (*v.outcomes, x))))
        grown.sort(key=lambda c: -c[0])
        kept = [c for c in grown[:_MAX_VARIANTS] if c[0] > grown[0][0] - _VARIANT_NATS]
    return [v for _, v in kept]


def _locate(p: SliceProblem, h: PartialSet, prediction: PositionGrid | None) -> _Located:
    """Position from one set of IDs, relinearized once where the roads curve, and the grid to sum over."""
    at, fits, variants = p.prior.mean, {}, []
    for _ in range(2):
        fits = {m.det: p.fit(m.det, p.runs[m.run], at) for m in h.matches}
        belief, log_p = fuse(p.prior, [x for f in fits.values() for x in f.measurements])
        variants = _variants(p, belief, log_p, h.junctions)
        at = variants[0].belief.mean
    if prediction is not None:  # each detection against the prediction, on its own
        fits = {m.det: p.fit(m.det, p.runs[m.run], p.prior.mean) for m in h.matches}
        return _Located(variants, fits, sum(fuse(p.prior, f.measurements)[1] for f in fits.values()), prediction, None)
    log_position = variants[0].log_position
    grids = [belief_nodes(v.belief, p.mech.piece_sigma_m) for v in variants]
    weights = [w * math.exp(v.log_position - log_position) for (_, w), v in zip(grids, variants, strict=True)]
    grid = PositionGrid(p, np.vstack([nodes for nodes, _ in grids]), np.concatenate(weights))
    return _Located(variants, fits, log_position, grid, np.repeat(np.arange(len(grids)), [len(w) for w in weights]))


def _row_evidence(p: SliceProblem, h: PartialSet, at: _Located) -> tuple[np.ndarray, list[np.ndarray]]:
    """``(P(what was seen of each row | its state) (Q, rows, states), one factor (Q,) per match: where it lies along its run)``."""
    grid, mech = at.grid, p.mech
    visible, covered, count = grid.visible, np.zeros_like(grid.visible), np.zeros(len(p.roads), dtype=int)
    along = []
    for m in h.matches:
        run, fit = p.runs[m.run], at.fits[m.det]
        rows = run.rows[m.first : m.last + 1]
        slide = fit.shift(grid.nodes)
        low, high = p.window(m, fit)
        fits_there = norm.cdf((high - slide) / EDGE_M) - norm.cdf((low - slide) / EDGE_M)
        room = np.maximum(visible[:, list(rows)].sum(axis=1), p.dets[m.det].length_m)
        along.append(np.maximum(fits_there, FLOOR) / room)
        for (a, b), k in zip(run.edges[m.first : m.last + 1], rows, strict=True):
            covered[:, k] += np.clip(np.minimum(b, fit.span[1] + slide) - np.maximum(a, fit.span[0] + slide), 0.0, None)
            count[k] += 1

    of_whole, of_stretch, of_none = p.outcomes.T  # each (states,)
    whole = covered >= mech.whole_coverage * np.maximum(visible, 1e-9)
    like = np.where(count[None, :, None] == 0, of_none, of_stretch ** np.maximum(count, 1)[None, :, None])
    like = np.where((whole & (count == 1))[..., None], of_whole, like) * np.exp(-p.rates)
    return np.where(grid.seen[..., None], like, np.where(count == 0, 1.0, FLOOR)[None, :, None]), along


def _disc_evidence(p: SliceProblem, h: PartialSet, at: _Located) -> np.ndarray:
    """``(Q, junctions, outcomes)``: what was shown of each intersection, as weights on `JUNCTION_OUTCOMES`."""
    shown = np.zeros((len(at.grid.nodes), len(p.junctions), len(JUNCTION_OUTCOMES)))
    shown[:, :, NONE] = 1.0
    for place, (q, j) in enumerate(h.junctions):
        if at.variant_of is not None:
            shown[:, j] = np.eye(len(JUNCTION_OUTCOMES))[[v.outcomes[place] for v in at.variants]][at.variant_of]
        else:
            shown[:, j] = 0.0
            for x in p.seen_as(q):
                shown[:, j, x] = math.exp(update(p.prior, p.junction_fit(q, j, x))[1])
    return shown


def _piece_evidence(p: SliceProblem, h: PartialSet, grid: PositionGrid, pool: list[int]) -> np.ndarray:
    """``(Q, pool, rows)``: density of each unmatched detection lying where it does if it is a piece of each row."""
    near = np.zeros((len(grid.nodes), len(pool), len(p.roads)))
    for column, i in enumerate(pool if p.roads else ()):
        touching = np.exp([p.log_topology(p.dets[i], (k,), h.junctions) for k in range(len(p.roads))])
        near[:, column] = grid.near(i) * touching
    return near


def _junction_factors(p: SliceProblem, shown: np.ndarray, in_view: np.ndarray) -> list[Factor]:
    """One factor per candidate junction. ``shown`` ``(Q, junctions, outcomes)`` weighs what was seen of it."""
    out = []
    for j, (rows, base, gain) in enumerate(zip(p.junction_rows, p.junction_base, p.junction_gain, strict=True)):
        seen = shown[:, j].copy()
        seen[:, NONE] *= in_view[:, j]  # out of view, nothing is always what one sees
        unseen = shown[:, j, NONE] * (1.0 - in_view[:, j])
        out.append(Factor(rows, unseen + seen @ base, np.einsum("qx,ksx->qks", seen, gain)))
    return out


def _piece_factors(p: SliceProblem, near: np.ndarray) -> list[Factor]:
    """One factor per unmatched detection: a piece of some row, or clutter."""
    clutter, out = p.mech.fp_road_per_m2, []
    for g in near.transpose(1, 0, 2):  # (Q, rows) each; rows that hardly matter next to clutter are left out
        rows = np.flatnonzero(g.max(axis=0) * p.rates.max() > 1e-6 * clutter) if p.roads else np.zeros(0, dtype=int)
        out.append(Factor(rows, np.full(len(g), clutter), g[:, rows, None] * p.rates))
    return out


def _junction_states(
    p: SliceProblem, shown: np.ndarray, factors: list[Factor], rows: RowStates, messages: list[np.ndarray], posterior: np.ndarray
) -> np.ndarray:
    """``(junctions, states)``: P(state of each disc | everything measured), if it is in view."""
    table = p.mech.junction_table()
    out = np.zeros((len(factors), len(table)))
    for j, (f, message) in enumerate(zip(factors, messages, strict=True)):
        base, gain = p.junction_state[j]
        before = base + np.einsum("qks,st->qt", rows.without(f, message), gain)
        state = before * (shown[:, j] @ table.T)
        out[j] = posterior @ (state / state.sum(axis=1, keepdims=True))
    return out


def _sources(
    p: SliceProblem, pool: list[int], factors: list[Factor], rows: RowStates, messages: list[np.ndarray], posterior: np.ndarray
) -> tuple[dict[int, dict[str, float]], dict[int, float]]:
    """`Hypothesis.pieces` and `Hypothesis.support`: where each unmatched detection comes from, and what it says."""
    pieces, support = {}, {}
    for i, f, message in zip(pool, factors, messages, strict=True):
        total, part = f.expected(rows.without(f, message))
        det = p.dets[i].instance_id
        share = posterior @ (part / total[:, None])
        pieces[det] = {p.row_ids[k]: float(v) for k, v in zip(f.rows, share, strict=True) if v > _MIN_PIECE_SHARE}
        if not p.clean[det]:
            support[det] = -math.log(float(posterior @ (1.0 / total))) + p.log_uniform
    return pieces, support


def _belief(p: SliceProblem, h: PartialSet, at: _Located, shown: np.ndarray, posterior: np.ndarray) -> tuple[StateBelief, dict[int, float]]:
    """The state given this set, and P(seen whole) per matched junction detection."""
    found = [p.obs_junctions[q].instance_id for q, _ in h.junctions]
    if at.variant_of is not None:
        share = np.bincount(at.variant_of, weights=posterior, minlength=len(at.variants))
        whole = [float(sum(w for w, v in zip(share, at.variants, strict=True) if v.outcomes[place] == WHOLE)) for place in range(len(found))]
        return at.variants[int(share.argmax())].belief, dict(zip(found, whole, strict=True))
    weights = [shown[0, j] * p.junction_prior[j] for _, j in h.junctions]
    return at.variants[0].belief, {d: float(w[WHOLE] / w.sum()) for d, w in zip(found, weights, strict=True)}


def _log_sum(values: np.ndarray) -> float:
    return float(values.max() + math.log(np.exp(values - values.max()).sum()))


def score(p: SliceProblem, h: PartialSet, prediction: PositionGrid | None) -> Hypothesis:
    """``h`` with everything measured, true position summed out. Its ``probability`` is left at 0 for the caller.

    ``prediction`` is the shared grid of two-stage mode, ``None`` in joint mode.
    """
    mech, at = p.mech, _locate(p, h, prediction)
    grid, matched = at.grid, {m.det for m in h.matches}
    pool = sorted((i for i in range(len(p.dets)) if i not in matched), key=lambda i: not p.clean[p.dets[i].instance_id])  # clean first
    n_clean = sum(p.clean[p.dets[i].instance_id] for i in pool)
    like, along = _row_evidence(p, h, at)
    shown, near = _disc_evidence(p, h, at), _piece_evidence(p, h, grid, pool)
    in_view_j, log_grid = grid.junctions_in_view, None
    if prediction is None:
        log_grid = np.log(grid.weights)
    else:  # every factor averaged over the prediction separately
        w = grid.weights
        like, near, in_view_j = (np.tensordot(w, x, axes=1)[None] for x in (like, near, in_view_j))
        along, shown, log_grid = [np.array([w @ f]) for f in along], shown[:1], np.zeros(1)

    # Evidence is taken in by kind, so that each kind's share of the log weight can be named.
    rows, discs = RowStates(like, p.streets, p.row_ids), _junction_factors(p, shown, in_view_j)
    factors = discs + _piece_factors(p, near)
    log_nodes = log_grid + sum((np.log(f) for f in along), rows.log_p)
    stages, messages = [_log_sum(log_grid), _log_sum(log_nodes)], []
    edges = (0, len(discs), len(discs) + n_clean, len(factors))
    for first, last in zip(edges[:-1], edges[1:], strict=True):
        log_p, new = rows.absorb(factors[first:last])
        messages += new
        log_nodes = log_nodes + log_p
        stages.append(_log_sum(log_nodes))
    from_rows, from_discs, from_clean, from_partial = np.diff(stages).tolist()
    posterior = np.exp(log_nodes - _log_sum(log_nodes))
    messages = rows.settle(factors, messages, _SWEEPS)

    pieces, support = _sources(p, pool, factors[len(discs) :], rows, messages[len(discs) :], posterior)
    junction_occlusion = _junction_states(p, shown, discs, rows, messages[: len(discs)], posterior)
    row_joint, prob, alone = rows.joint(posterior), rows.prob, rows.alone()
    belief, whole = _belief(p, h, at, shown, posterior)
    if prediction is not None:  # the averaged factors hold at every position alike
        posterior = grid.weights
        prob, alone = (np.repeat(x, len(grid.nodes), axis=0) for x in (prob, alone))
    ids = {p.dets[m.det].instance_id: p.runs[m.run].rows[m.first : m.last + 1] for m in h.matches}
    touching = sum(p.log_topology(p.dets[m.det], ids[p.dets[m.det].instance_id], h.junctions) for m in h.matches)
    false_discs = (len(p.obs_junctions) - len(h.junctions)) * math.log(mech.fp_junction_per_m2 / LEG_CHOICES)
    terms = {
        "position, width": at.log_position,
        "bearing": sum(at.fits[m.det].log_fixed for m in h.matches),
        "rows seen or missed": from_rows,
        "intersections": from_discs + stages[0] + touching + sum(p.log_legs(q, j) for q, j in h.junctions) + false_discs,
        "clean but unmatched": from_clean + n_clean * p.log_uniform,
        "partial detections": from_partial + (len(pool) - n_clean) * p.log_uniform,
    }
    in_view = posterior @ grid.seen
    given_view, alone = (np.einsum("q,qks->ks", posterior, x * grid.seen[..., None]) / np.maximum(in_view, 1e-12)[:, None] for x in (prob, alone))
    junction_in_view = posterior @ grid.junctions_in_view
    junction_in_view[[j for _, j in h.junctions]] = 1.0
    return Hypothesis(
        roads={d: tuple(p.row_ids[k] for k in shown_rows) for d, shown_rows in ids.items()},
        junctions={p.obs_junctions[q].instance_id: j for q, j in h.junctions},
        probability=0.0, log_weight=sum(terms.values()), belief=belief, terms=terms,
        occlusion=given_view, occlusion_alone=alone, row_joint=row_joint, in_view=in_view,
        junction_occlusion=junction_occlusion, junction_in_view=junction_in_view, whole=whole, pieces=pieces, support=support,
    )  # fmt: skip
