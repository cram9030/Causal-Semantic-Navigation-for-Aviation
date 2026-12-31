"""Solves the slice causal model: which CSJ rows were seen (N4), which are occluded, and the state (N5).

The formulas are in `docs/phase3_n4_math.md`. The unknowns are Object Presence
(which detection shows which CSJ rows or intersection), one occlusion state per
row in view, and the true position. An intersection's state follows from those
of the rows meeting there, which is how evidence about one row reaches the
others. `solve_slice` returns their posterior in either
`SolverConfig.mode`:

* ``joint``: P(IDs | evidence) with one true position shared by every road;
* ``two_stage``: N4 scores each detection against the prediction on its own
  and commits to the best set; N5 solves position from that set.

Both modes use the same candidates, mechanisms and search, so they differ only
in the algorithm. Every road detection is either matched to a chain of
touching CSJ rows, where it sets position, or left in the pool, where it is a
piece of some row or a false positive and never moves the state. A piece's
probabilities are still worked out and reported (`Hypothesis.pieces`).

Frame: slice ENU, meters. Nothing here knows the truth.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.stats import chi2, norm
from shapely.geometry import LineString, Point

from csnav.causal_model.config import OCCLUSION_STATES, OUTCOMES, Mechanisms, SolverConfig
from csnav.causal_model.localization import (
    Measurement,
    StateBelief,
    belief_nodes,
    fuse,
    prior_belief,
    true_ground,
    update,
)
from csnav.data.street_topology import merge_key, street_runs
from csnav.geometry.centerline_match import line_middle
from csnav.geometry.polyline import (
    axial_difference_deg,
    line_foot,
    perpendicular_distances,
)
from csnav.scene_graph.expected import ExpectedRoad
from csnav.scene_graph.metric import MetricIntersection, MetricRoad
from csnav.scene_graph.slice_builder import SliceEvidence

_FLOOR = 1e-9  # probability of a match the geometry rules out at one position
_EDGE_M = 2.0  # softness of a row boundary along the road, meters
_SAMPLE_M = 4.0  # spacing of the points that measure a row's visible length, meters
LEG_CHOICES = 5  # leg counts a detection can report (1-5)
_SNAP_M = 0.5  # row ends closer than this touch, meters
_PART, _NONE = 1, 2  # places in JUNCTION_OUTCOMES (whole is 0)
_SWEEPS = 2  # times evidence is passed on between rows that meet at an intersection
_MAX_VARIANTS = 8  # ways of seeing the matched discs whole or in part, kept per set of IDs
_VARIANT_NATS = 7.0  # ... if at most this much less likely than the best one


@dataclass(frozen=True)
class Hypothesis:
    """One complete set of CSJ IDs and its posterior ``probability``.

    ``roads``: detection id -> the CSJ rows it shows. ``junctions``: detection
    id -> index into ``Candidates.intersections``. Detections absent from both
    are pieces or false positives. ``belief`` is the state given this set.
    ``terms`` are named natural-log terms that sum to ``log_weight``.
    ``occlusion`` is P(state | this set) per row, `OCCLUSION_STATES` order, and
    ``junction_occlusion`` per candidate intersection; ``whole`` is P(its disc
    was seen whole) per matched junction detection.

    ``pieces``: unmatched road detection -> P(it is a piece of the row) per CSJ
    row; what is missing to 1 is P(false positive). ``support``: detection that
    is not clean -> ``ln p(detection | everything else, this set)``. Between two
    sets, the difference is what that one detection says about them.
    """

    roads: dict[int, tuple[str, ...]]
    junctions: dict[int, int]
    probability: float
    log_weight: float
    belief: StateBelief
    terms: dict[str, float]
    occlusion: np.ndarray = field(repr=False)
    in_view: np.ndarray = field(repr=False)
    junction_occlusion: np.ndarray = field(repr=False)
    junction_in_view: np.ndarray = field(repr=False)
    whole: dict[int, float]
    pieces: dict[int, dict[str, float]]
    support: dict[int, float]


@dataclass(frozen=True)
class RowOcclusion:
    """The hidden state of a CSJ row or an intersection: P(clear), P(partial), P(hidden) if in view, and P(in view)."""

    clear: float
    partial: float
    hidden: float
    in_view: float


@dataclass(frozen=True)
class SliceSolution:
    """The solved slice.

    ``hypotheses`` are sorted, most probable first, and their probabilities sum
    to 1. ``occlusion`` has every candidate row and ``junction_occlusion`` every
    candidate intersection, in their order. ``pieces`` are the detections the
    best set left unmatched, ``unlocated`` those with no centerline, which
    carry no evidence.
    """

    mode: str
    hypotheses: tuple[Hypothesis, ...]
    occlusion: dict[str, RowOcclusion]
    junction_occlusion: tuple[RowOcclusion, ...]
    pieces: tuple[int, ...]
    unlocated: tuple[int, ...]

    @property
    def best(self) -> Hypothesis:
        """The most probable set of IDs; its ``belief`` is x̂(t|t), its ``probability`` the P_CA."""
        return self.hypotheses[0]

    @property
    def state(self) -> StateBelief:
        """The updated state."""
        return self.best.belief

    def row_probability(self, instance_id: int) -> dict[str, float]:
        """P(road detection ``instance_id`` shows the CSJ row), over every set of IDs, as a match or as a piece.

        A detection matched to several touching rows shows all of them, so the
        values can sum to more than 1. A detection with no centerline has none.
        """
        out: dict[str, float] = {}
        for h in self.hypotheses:
            shown = dict.fromkeys(h.roads[instance_id], 1.0) if instance_id in h.roads else h.pieces.get(instance_id, {})
            for row, p in shown.items():
                out[row] = out.get(row, 0.0) + h.probability * p
        return out

    def false_probability(self, instance_id: int) -> float:
        """P(road detection ``instance_id`` is a false positive), over every set of IDs."""
        return float(sum(h.probability * (1.0 - sum(h.pieces[instance_id].values())) for h in self.hypotheses if instance_id in h.pieces))

    def without(self, detections: Sequence[int] | None = None) -> np.ndarray:
        """The hypotheses' probabilities had these unclean ``detections`` not been made (``None``: all of them together).

        One id is exact given the sets of IDs in ``hypotheses``. For several,
        their supports are added, which ignores that they may explain each other.
        """
        if detections is None:
            log_w = np.array([h.log_weight - h.terms["partial detections"] for h in self.hypotheses])
        else:
            log_w = np.array([h.log_weight - sum(h.support.get(d, 0.0) for d in detections) for h in self.hypotheses])
        w = np.exp(log_w - log_w.max())
        return w / w.sum()


def is_clean(road: MetricRoad, config: SolverConfig) -> bool:
    """Whether a detection's own shape lets it set position (`CleanRule`, except the width check against a row)."""
    return bool(
        road.has_centerline
        and config.clean.shape_ok(road.length_m, road.width_m_median, road.width_m_iqr, road.n_width_samples, road.poor_fit)
    )


@dataclass(frozen=True)
class _Run:
    """Touching CSJ rows of one street and width: ``rows`` (candidate indices) in order, ``edges`` their arc lengths."""

    line: LineString
    rows: tuple[int, ...]
    edges: np.ndarray  # (len(rows), 2) meters along ``line``
    width_m: float


def _runs(roads: tuple[ExpectedRoad, ...]) -> list[_Run]:
    lines = [LineString(max(r.parts_enu, key=len)) for r in roads]
    keys = []
    for r in roads:
        key = merge_key(r.landmark.attributes)
        name = r.landmark.name
        keys.append(key if key is not None else None if name is None else (name, r.landmark.width))
    run_of, merged = street_runs(lines, keys, _SNAP_M)
    out = []
    for i, line in enumerate(merged):
        members = [k for k, run in enumerate(run_of) if run == i]
        spans = {k: sorted(line.project(Point(p)) for p in (lines[k].coords[0], lines[k].coords[-1])) for k in members}
        members.sort(key=lambda k: spans[k])
        out.append(_Run(line, tuple(members), np.array([spans[k] for k in members]), roads[members[0]].width_m))
    return out


def detection_middle(road: MetricRoad) -> np.ndarray:
    """The point halfway along a detection's centerline, slice ENU meters."""
    return line_middle(road.polyline_enu)


@dataclass(frozen=True)
class _Fit:
    """A detection laid on a run, assuming the state error ``at``."""

    measurements: tuple[Measurement, ...]
    log_fixed: float  # bearing density and the width's change of units
    bearing_error_deg: float
    span: tuple[float, float]  # where the detection lies along the run, meters
    tangent: np.ndarray
    middle: np.ndarray
    at: np.ndarray

    def shift(self, nodes: np.ndarray) -> np.ndarray:
        """How far the detection slides along the run if the state error is each of ``nodes`` instead (meters)."""
        nodes = np.atleast_2d(nodes)
        moved = self.middle * (1.0 + nodes[:, 2:3]) + nodes[:, :2]
        return (moved - true_ground(self.middle[None], self.at)[0]) @ self.tangent


@dataclass(frozen=True)
class _Match:
    """Detection ``det`` shows rows ``first..last`` of ``run``."""

    det: int
    run: int
    first: int
    last: int


class _Problem:
    """One slice's evidence arranged for the search and the scoring."""

    def __init__(
        self, evidence: SliceEvidence, mech: Mechanisms, config: SolverConfig, occlusion_prior: Mapping[str, Sequence[float]]
    ) -> None:
        self.mech, self.config = mech, config
        self.roads = evidence.candidates.roads
        self.junctions = evidence.candidates.intersections
        self.row_ids = [r.segment_id for r in self.roads]
        self.runs = _runs(self.roads)
        self.prior = prior_belief(evidence.pose)
        located = [r for r in evidence.observation.roads if r.has_centerline]
        self.unlocated = tuple(r.instance_id for r in evidence.observation.roads if not r.has_centerline)
        self.clean = {r.instance_id: is_clean(r, config) for r in located}
        if config.occluded_roads == "ignore":
            located = [r for r in located if self.clean[r.instance_id]]
        self.dets: list[MetricRoad] = sorted(located, key=lambda r: -r.length_m)
        self.obs_junctions: tuple[MetricIntersection, ...] = evidence.observation.intersections
        self.middles = np.array([detection_middle(r) for r in self.dets]).reshape(-1, 2)
        self.rates = np.array([0.0 if config.occluded_roads == "ignore" else mech.piece_rate[o] for o in OCCLUSION_STATES])
        self.state_prior = np.array(  # (rows, states)
            [occlusion_prior.get(r.segment_id, mech.occlusion_rates(r.width_m)) for r in self.roads]
        ).reshape(-1, 3)
        self.outcomes = np.array([mech.outcomes[o] for o in OCCLUSION_STATES])  # (states, outcomes)
        # An unmatched road detection's bearing (deg) and width (m) are uniform.
        self.log_uniform = -math.log(180.0) - math.log(mech.width_range_m[1] - mech.width_range_m[0])
        self._junction_model()
        self._planes(np.asarray(evidence.candidates.footprint_enu.exterior.coords)[:-1])
        self._samples()
        self.nodes = belief_nodes(self.prior, mech.piece_sigma_m)

    def _junction_model(self) -> None:
        """P(what is shown of junction j | its rows' states) = ``junction_base[j] + sum_k junction_gain[j][k, state of k]``.

        With probability ``junction_follows_rows`` the disc is covered like one
        of its rows, picked at random; else it is clear. Discs that overlap on
        the map raise the state to at least `Mechanisms.overlap_state`.
        """
        mech, table = self.mech, np.array([self.mech.junction_outcomes[o] for o in OCCLUSION_STATES])
        follow = mech.junction_follows_rows
        index = {row: k for k, row in enumerate(self.row_ids)}
        self.junction_rows, self.junction_base, self.junction_gain = [], [], []
        self.junction_state = []  # (rows + 1, states, states): state of the disc if it copies that row, or none (last)
        for j in self.junctions:
            floor = np.maximum(np.arange(3), mech.overlap_state(j.covered_share))
            shown, state = table[floor], np.eye(3)[floor]  # by the state it copies
            known = [index[r] for r in j.segment_ids if r in index]
            share = follow / len(j.segment_ids)
            # A row outside the candidates cannot be solved for: it keeps the prior of an unknown width.
            other = (1.0 - follow) * np.eye(3)[0] + share * (len(j.segment_ids) - len(known)) * np.array(mech.occlusion_rates(math.nan))
            self.junction_rows.append(np.array(known, dtype=int))
            self.junction_base.append(other @ shown)
            self.junction_gain.append(np.tile(share * shown, (len(known), 1, 1)))
            self.junction_state.append((other @ state, share * state))
        prior = [b + np.einsum("ks,ksx->x", self.state_prior[k], g)
                 for k, b, g in zip(self.junction_rows, self.junction_base, self.junction_gain)]  # fmt: skip
        self.junction_prior = np.array(prior).reshape(-1, 3)  # (junctions, outcomes), before anything is seen

    def _planes(self, corners: np.ndarray) -> None:
        """The footprint's edges as inward half-planes ``n . p >= c`` (it is convex)."""
        edge = np.roll(corners, -1, axis=0) - corners
        n = np.column_stack([-edge[:, 1], edge[:, 0]]) / np.linalg.norm(edge, axis=1)[:, None]
        if np.mean(np.sum((corners.mean(axis=0) - corners) * n, axis=1)) < 0:
            n = -n
        self.plane_n, self.plane_c = n, np.sum(corners * n, axis=1)

    def _samples(self) -> None:
        points, owner, weight = [], [], []
        for run in self.runs:
            for k, (a, b) in zip(run.rows, run.edges):
                count = max(int(math.ceil((b - a) / _SAMPLE_M)), 1)
                at = a + (np.arange(count) + 0.5) * (b - a) / count
                points += [run.line.interpolate(s).coords[0] for s in at]
                owner += [k] * count
                weight += [(b - a) / count] * count
        self.sample_xy = np.array(points).reshape(-1, 2)
        self.sample_weight = np.zeros((len(points), len(self.roads)))
        if points:
            self.sample_weight[np.arange(len(points)), owner] = weight

    def _depth(self, points: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        """``(Q, N)``: how far inside the true footprint each ground point is at each state error, meters."""
        scale = 1.0 + nodes[:, 2:3]
        inside = np.full((len(nodes), len(points)), np.inf)
        for n, c in zip(self.plane_n, self.plane_c):
            inside = np.minimum(inside, (points @ n)[None] - (nodes[:, :2] @ n)[:, None] - scale * c)
        return inside

    def visible_length(self, nodes: np.ndarray) -> np.ndarray:
        """``(Q, rows)`` meters of each row inside the camera footprint at each state error."""
        if not len(self.sample_xy):
            return np.zeros((len(nodes), len(self.roads)))
        return (self._depth(self.sample_xy, nodes) > 0.0).astype(float) @ self.sample_weight

    def junctions_in_view(self, nodes: np.ndarray) -> np.ndarray:
        """``(Q, junctions)``: whether each candidate junction is well inside the footprint."""
        if not self.junctions:
            return np.zeros((len(nodes), 0), dtype=bool)
        xy = np.array([j.position_enu for j in self.junctions])
        return self._depth(xy, nodes) > self.mech.min_visible_m

    def row_distance(self, i: int, nodes: np.ndarray) -> np.ndarray:
        """``(Q, rows)`` meters from detection ``i``'s middle to each row at each state error."""
        points = self.middles[i] * (1.0 + nodes[:, 2:3]) + nodes[:, :2]
        return np.column_stack([perpendicular_distances(points, r.parts_enu) for r in self.roads])

    def fit(self, i: int, run: _Run, at: np.ndarray) -> _Fit | None:
        """Detection ``i`` on ``run``, linearized at state error ``at``."""
        det, m, mech = self.dets[i], self.middles[i], self.mech
        here = true_ground(m[None], at)[0]
        coords = np.asarray(run.line.coords)
        foot = line_foot([coords], here)
        if foot is None:
            return None
        n = foot.normal_enu
        z = np.array([n @ (foot.point_enu - m)])
        ms = [Measurement(z, np.array([[n[0], n[1], n @ m]]), np.array([[mech.localization_sigma_m**2]]))]
        own = line_foot([det.polyline_enu], m)
        error = axial_difference_deg(own.bearing_deg, foot.bearing_deg)
        fixed = float(norm.logpdf(error, 0.0, mech.bearing_sigma_deg))
        if math.isfinite(run.width_m) and math.isfinite(det.width_m_median):
            # measured / recorded - 1 = -s + noise: a prediction that is too high reads roads too wide.
            ratio = np.array([det.width_m_median / run.width_m - 1.0])
            ms.append(Measurement(ratio, np.array([[0.0, 0.0, -1.0]]), np.array([[mech.width_rel_sigma**2]])))
            fixed -= math.log(run.width_m)
        else:
            fixed += self.log_uniform + math.log(180.0)
        arc = run.line.project(Point(foot.point_enu))
        if foot.extended:
            past = float(np.linalg.norm(foot.point_enu - np.asarray(run.line.interpolate(arc).coords[0])))
            arc += past if arc > run.line.length / 2.0 else -past
        step = np.asarray(run.line.interpolate(min(arc + 1.0, run.line.length)).coords[0]) - np.asarray(
            run.line.interpolate(max(min(arc, run.line.length) - 1.0, 0.0)).coords[0]
        )
        t = foot.tangent_enu if foot.tangent_enu @ step >= 0 else -foot.tangent_enu
        half = det.length_m / 2.0
        return _Fit(tuple(ms), fixed, error, (arc - half, arc + half), t, m, np.asarray(at, dtype=float))

    def window(self, match: _Match, fit: _Fit) -> tuple[float, float]:
        """The slides along the run (meters) for which the detection covers exactly the rows of ``match``."""
        run = self.runs[match.run]
        a, b = fit.span[0] + self.mech.end_tolerance_m, fit.span[1] - self.mech.end_tolerance_m
        if a > b:
            a = b = (a + b) / 2.0
        (a0, a1), (b0, b1) = run.edges[match.first], run.edges[match.last]
        return max(a0 - a, b0 - b), min(a1 - a, b1 - b)

    def width_ok(self, i: int, run: _Run) -> bool:
        if self.config.occluded_roads == "localize" and not self.clean[self.dets[i].instance_id]:
            return True
        w = self.dets[i].width_m_median
        return self.config.clean.width_ok(w / run.width_m - 1.0)


@dataclass(frozen=True)
class _Partial:
    """A partly built set of IDs during the search."""

    score: float
    belief: StateBelief
    matches: tuple[_Match, ...] = ()
    junctions: tuple[tuple[int, int], ...] = ()


def _along(fit: _Fit, window: tuple[float, float], belief: StateBelief) -> float:
    """P(the slide along the run falls in ``window``) under ``belief``."""
    h = np.array([*fit.tangent, fit.tangent @ fit.middle])
    sd = math.hypot(math.sqrt(max(float(h @ belief.cov @ h), 0.0)), _EDGE_M)
    mean = float(fit.shift(belief.mean)[0])
    low, high = ((w - mean) / (sd * math.sqrt(2.0)) for w in window)
    return max(0.5 * (math.erf(high) - math.erf(low)), _FLOOR)


def _log_topology(p: _Problem, det: MetricRoad, rows: tuple[int, ...], junctions: tuple[tuple[int, int], ...]) -> float:
    """The junctions a road touches in the image must be junctions of its rows on the map."""
    total = 0.0
    for q, j in junctions:
        if p.obs_junctions[q].instance_id in det.intersection_ids:
            if not {p.row_ids[k] for k in rows} & set(p.junctions[j].segment_ids):
                total += math.log(p.mech.topology_penalty)
    return total


def _junction_fit(p: _Problem, q: int, j: int, outcome: int) -> Measurement:
    """The center of detection ``q`` measures the position of junction ``j``: well if the disc was seen whole, else badly."""
    m, sigma = p.obs_junctions[q].position_enu, p.mech.center_part_sigma_m if outcome == _PART else p.mech.center_sigma_m
    return Measurement(p.junctions[j].position_enu - m, np.column_stack([np.eye(2), m]), np.eye(2) * sigma**2)


def _seen_as(p: _Problem, q: int) -> tuple[int, ...]:
    """The outcomes a junction detection can have: a disc cut by the frame edge was seen in part."""
    return (_PART,) if p.obs_junctions[q].cut else (0, _PART)


def _log_legs(p: _Problem, q: int, j: int) -> float:
    """``ln P(legs counted | legs on the map)``; a cut disc's count says nothing."""
    if p.obs_junctions[q].cut:
        return -math.log(LEG_CHOICES)
    exact = p.obs_junctions[q].legs == p.junctions[j].legs
    return math.log(p.mech.legs_exact if exact else (1.0 - p.mech.legs_exact) / (LEG_CHOICES - 1))


def _overlaps(p: _Problem, fits: dict[tuple[int, int], _Fit], new: _Match, old: tuple[_Match, ...]) -> bool:
    a, b = fits[new.det, new.run].span
    for m in old:
        if m.run == new.run:
            c, d = fits[m.det, m.run].span
            if min(b, d) - max(a, c) > p.mech.end_tolerance_m:
                return True
    return False


def _search(p: _Problem) -> list[_Partial]:
    """The most promising complete sets of IDs (a beam search; the scores here only decide what to look at)."""
    joint, mech = p.config.mode == "joint", p.mech
    gate = math.sqrt(chi2.ppf(p.config.gate_probability, 1))
    fits: dict[tuple[int, int], _Fit] = {}
    options: list[list[_Match]] = []
    for i, det in enumerate(p.dets):
        found = []
        may_match = p.clean[det.instance_id] or p.config.occluded_roads == "localize"
        for r, run in enumerate(p.runs if may_match else ()):
            fit = p.fit(i, run, p.prior.mean) if p.width_ok(i, run) else None
            if fit is None:
                continue
            m = fit.measurements[0]
            sd = math.sqrt(float((m.H @ p.prior.cov @ m.H.T + m.R)[0, 0]))
            if abs(m.z[0]) > gate * sd or abs(fit.bearing_error_deg) > gate * mech.bearing_sigma_deg:
                continue
            fits[i, r] = fit
            for first in range(len(run.rows)):
                for last in range(first, len(run.rows)):
                    match = _Match(i, r, first, last)
                    low, high = p.window(match, fit)
                    if low < high and _along(fit, (low, high), p.prior) > 1e-4:
                        found.append(match)
        options.append(found)

    p_none = p.state_prior @ p.outcomes[:, 2]
    shown = np.log((1.0 - p_none) / p_none)  # per row: seen against not seen
    beam = [_Partial(0.0, p.prior)]
    gate2 = chi2.ppf(p.config.gate_probability, 2)
    for q, obs in enumerate(p.obs_junctions):
        grown = [_Partial(b.score + math.log(mech.fp_junction_per_m2 / LEG_CHOICES), b.belief, b.matches, b.junctions) for b in beam]
        for j, target in enumerate(p.junctions):
            m, legs = _junction_fit(p, q, j, _PART), _log_legs(p, q, j)
            S = m.H @ p.prior.cov @ m.H.T + m.R
            if float(m.z @ np.linalg.solve(S, m.z)) > gate2:
                continue
            for b in beam:
                if any(used == j for _, used in b.junctions):
                    continue
                prior = p.junction_prior[j]
                log_p, belief = max(
                    ((lp + math.log(prior[x] / prior[_NONE]), after) for x in _seen_as(p, q)
                     for after, lp in [update(b.belief if joint else p.prior, _junction_fit(p, q, j, x))]),
                    key=lambda c: c[0],
                )  # fmt: skip
                score = b.score + log_p + legs
                grown.append(_Partial(score, belief if joint else p.prior, b.matches, (*b.junctions, (q, j))))
        beam = sorted(grown, key=lambda b: -b.score)[: p.config.beam_width]

    nodes, weights = p.nodes
    for i, det in enumerate(p.dets):
        near = norm.pdf(p.row_distance(i, nodes), 0.0, mech.piece_sigma_m) if p.roads else np.zeros((len(nodes), 0))
        row_length = p.sample_weight.sum(axis=0)
        mean_rate = p.state_prior @ p.rates
        pool = math.log(mech.fp_road_per_m2 + float(weights @ (near / np.maximum(row_length, 1.0)) @ mean_rate))
        grown = [_Partial(b.score + pool + p.log_uniform, b.belief, b.matches, b.junctions) for b in beam]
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
                score = b.score + log_p + fixed + math.log(_along(fit, window, belief)) + _log_topology(p, det, rows, b.junctions)
                grown.append(_Partial(score, belief if joint else p.prior, (*b.matches, match), b.junctions))
        beam = sorted(grown, key=lambda b: -b.score)[: p.config.beam_width]
    return beam[: p.config.max_hypotheses]


@dataclass(frozen=True)
class _Variant:
    """One way of having seen the matched discs, whole or in part, and the position it implies."""

    log_position: float  # ln p of the measurements
    belief: StateBelief
    outcomes: tuple[int, ...]  # one per matched junction


def _variants(p: _Problem, belief: StateBelief, log_p: float, junctions: tuple[tuple[int, int], ...]) -> list[_Variant]:
    """Adds the junction centers to a position that the roads gave. Most probable first."""
    kept = [(log_p, _Variant(log_p, belief, ()))]
    for q, j in junctions:
        grown = []
        for score, v in kept:
            for x in _seen_as(p, q):
                after, lp = update(v.belief, _junction_fit(p, q, j, x))
                grown.append((score + lp + math.log(p.junction_prior[j][x]), _Variant(v.log_position + lp, after, (*v.outcomes, x))))
        grown.sort(key=lambda c: -c[0])
        kept = [c for c in grown[:_MAX_VARIANTS] if c[0] > grown[0][0] - _VARIANT_NATS]
    return [v for _, v in kept]


def _solve_state(p: _Problem, h: _Partial) -> tuple[list[_Variant], dict[int, _Fit]]:
    """Position from one set of IDs, relinearized once where the roads curve."""
    at, fits, variants = p.prior.mean, {}, []
    for _ in range(2):
        fits = {m.det: p.fit(m.det, p.runs[m.run], at) for m in h.matches}
        belief, log_p = fuse(p.prior, [x for f in fits.values() for x in f.measurements])
        variants = _variants(p, belief, log_p, h.junctions)
        at = variants[0].belief.mean
    return variants, fits


@dataclass(frozen=True)
class _Factor:
    """An observation whose probability is linear in the hidden states of a few rows, at each position.

    ``p(observation | states) = base + sum over rows k of gain[k, state of k]``:
    a mixture over which row caused it. ``rows`` are candidate indices, ``base``
    ``(Q,)`` and ``gain`` ``(Q, len(rows), states)``.
    """

    rows: np.ndarray
    base: np.ndarray
    gain: np.ndarray

    def expected(self, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(total (Q,), each row's part (Q, len(rows)))`` under the rows' state probabilities ``prob``."""
        part = (prob * self.gain).sum(axis=2)
        return self.base + part.sum(axis=1), part


def _absorb(prob: np.ndarray, factors: list[_Factor]) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Takes in ``factors`` one at a time: ``(ln p of all of them (Q,), updated prob, each one's message)``.

    ``prob`` ``(Q, rows, states)`` is each row's state distribution. The rows
    are kept independent of each other, which is exact unless they share
    several factors.
    """
    log_p, prob, messages = np.zeros(len(prob)), prob.copy(), []
    for f in factors:
        sub = prob[:, f.rows]
        total, part = f.expected(sub)
        message = ((total[:, None] - part)[..., None] + f.gain) / total[:, None, None]
        prob[:, f.rows] = sub * message
        log_p += np.log(total)
        messages.append(message)
    return log_p, prob, messages


def _without(prob: np.ndarray, factor: _Factor, message: np.ndarray) -> np.ndarray:
    """The state distributions of ``factor``'s rows with its own influence taken out again."""
    sub = prob[:, factor.rows] / np.maximum(message, 1e-300)
    return sub / np.maximum(sub.sum(axis=2, keepdims=True), 1e-300)


def _settle(prob: np.ndarray, factors: list[_Factor], messages: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Passes what the later ``factors`` of `_absorb` said about a row back to the rows it shares earlier ones with.

    Each factor's message is worked out again from everything else known about
    its rows. Without this, a piece would change its own row's state but not
    that of the rows meeting it at an intersection.
    """
    prob, messages = prob.copy(), list(messages)
    for _ in range(_SWEEPS):
        for i, f in enumerate(factors):
            if len(f.rows):
                others = _without(prob, f, messages[i])
                total, part = f.expected(others)
                messages[i] = ((total[:, None] - part)[..., None] + f.gain) / total[:, None, None]
                sub = others * messages[i]
                prob[:, f.rows] = sub / sub.sum(axis=2, keepdims=True)
    return prob, messages


def _junction_factors(p: _Problem, shown: np.ndarray, in_view: np.ndarray) -> list[_Factor]:
    """One factor per candidate junction. ``shown`` ``(Q, junctions, outcomes)`` weighs what was seen of it."""
    out = []
    for j, (rows, base, gain) in enumerate(zip(p.junction_rows, p.junction_base, p.junction_gain)):
        seen = shown[:, j].copy()
        seen[:, _NONE] *= in_view[:, j]  # out of view, nothing is always what one sees
        unseen = shown[:, j, _NONE] * (1.0 - in_view[:, j])
        out.append(_Factor(rows, unseen + seen @ base, np.einsum("qx,ksx->qks", seen, gain)))
    return out


def _junction_states(p: _Problem, shown: np.ndarray, factors: list[_Factor], prob: np.ndarray, messages: list, posterior: np.ndarray) -> np.ndarray:
    """``(junctions, states)``: P(state of each disc | everything measured), if it is in view."""
    table, out = np.array([p.mech.junction_outcomes[o] for o in OCCLUSION_STATES]), np.zeros((len(factors), 3))
    for j, (f, message) in enumerate(zip(factors, messages)):
        base, gain = p.junction_state[j]
        before = base + np.einsum("qks,st->qt", _without(prob, f, message), gain)
        state = before * (shown[:, j] @ table.T)
        out[j] = posterior @ (state / state.sum(axis=1, keepdims=True))
    return out


def _score(p: _Problem, h: _Partial, cache: dict) -> Hypothesis:
    """The model's log probability of one complete set of IDs with everything measured, true position summed out."""
    mech, joint = p.mech, p.config.mode == "joint"
    variants, fits = _solve_state(p, h)
    shown_as = {j: x for x, (_, j) in enumerate(h.junctions)}  # junction -> its place in h.junctions
    if joint:
        grids = [belief_nodes(v.belief, mech.piece_sigma_m) for v in variants]
        nodes, variant_of = np.vstack([g[0] for g in grids]), np.repeat(np.arange(len(grids)), [len(g[1]) for g in grids])
        log_position = variants[0].log_position
        weights = np.concatenate([g[1] * math.exp(v.log_position - log_position) for g, v in zip(grids, variants)])
        near_of: dict[int, np.ndarray] = {}
    else:  # each detection against the prediction, on its own
        nodes, weights = p.nodes
        near_of = cache
        fits = {m.det: p.fit(m.det, p.runs[m.run], p.prior.mean) for m in h.matches}
        log_position = sum(fuse(p.prior, f.measurements)[1] for f in fits.values())
    if joint or "visible" not in cache:
        visible, in_view_j = p.visible_length(nodes), p.junctions_in_view(nodes).astype(float)
        if not joint:
            cache["visible"], cache["junctions"] = visible, in_view_j
    else:
        visible, in_view_j = cache["visible"], cache["junctions"]
    seen = visible >= mech.min_visible_m  # (Q, rows)

    # Matches: where each detection lies along its run, and which outcome that makes for its rows.
    covered, count = np.zeros_like(visible), np.zeros(len(p.roads), dtype=int)
    match_factors, log_match, log_touch = [], 0.0, 0.0
    for m in h.matches:
        run, fit = p.runs[m.run], fits[m.det]
        rows = run.rows[m.first : m.last + 1]
        slide = fit.shift(nodes)
        low, high = p.window(m, fit)
        fits_there = norm.cdf((high - slide) / _EDGE_M) - norm.cdf((low - slide) / _EDGE_M)
        room = np.maximum(visible[:, list(rows)].sum(axis=1), p.dets[m.det].length_m)
        match_factors.append(np.maximum(fits_there, _FLOOR) / room)
        for index, k in zip(range(m.first, m.last + 1), rows):
            a, b = run.edges[index]
            covered[:, k] += np.clip(np.minimum(b, fit.span[1] + slide) - np.maximum(a, fit.span[0] + slide), 0.0, None)
            count[k] += 1
        log_match += fit.log_fixed
        log_touch += _log_topology(p, p.dets[m.det], rows, h.junctions)

    # Rows: P(state) x P(what was seen of the row | state), per row and position.
    out = p.outcomes
    whole = covered >= mech.whole_coverage * np.maximum(visible, 1e-9)
    like = np.where(count[None, :, None] == 0, out[:, 2], out[:, 1] ** np.maximum(count, 1)[None, :, None])
    like = np.where((whole & (count == 1))[..., None], out[:, 0], like) * np.exp(-p.rates)
    like = np.where(seen[..., None], like, np.where(count == 0, 1.0, _FLOOR)[None, :, None])
    rows_joint = like * p.state_prior  # (Q, rows, states), not normalized

    # Intersections: what was shown of each one, as weights on JUNCTION_OUTCOMES.
    shown = np.zeros((len(nodes), len(p.junctions), len(OUTCOMES)))
    shown[:, :, _NONE] = 1.0
    for place, (q, j) in enumerate(h.junctions):
        if joint:
            shown[:, j] = np.eye(3)[[v.outcomes[place] for v in variants]][variant_of]
        else:
            shown[:, j] = 0.0
            for x in _seen_as(p, q):
                shown[:, j, x] = math.exp(update(p.prior, _junction_fit(p, q, j, x))[1])

    # Pieces: every unmatched road detection comes from a row or from clutter.
    matched = {m.det for m in h.matches}
    pool = [i for i in range(len(p.dets)) if i not in matched]
    pool.sort(key=lambda i: not p.clean[p.dets[i].instance_id])  # clean ones first
    n_clean = sum(p.clean[p.dets[i].instance_id] for i in pool)
    near = np.zeros((len(nodes), len(pool), len(p.roads)))
    for column, i in enumerate(pool if p.roads else ()):
        if i not in near_of:
            near_of[i] = norm.pdf(p.row_distance(i, nodes), 0.0, mech.piece_sigma_m) * seen / np.maximum(visible, 1.0)
        near[:, column] = near_of[i] * np.exp([_log_topology(p, p.dets[i], (k,), h.junctions) for k in range(len(p.roads))])

    if not joint:  # every factor averaged over the prediction separately
        rows_joint = np.einsum("q,qks->ks", weights, rows_joint)[None]
        near, in_view_of_junction = np.einsum("q,qdk->dk", weights, near)[None], (weights @ in_view_j)[None]
        match_factors, shown = [np.array([weights @ f]) for f in match_factors], shown[:1]
        log_grid = np.zeros(1)
    else:
        in_view_of_junction, log_grid = in_view_j, np.log(weights)
    norms = rows_joint.sum(axis=2)
    prob = rows_joint / norms[..., None]
    factors = _junction_factors(p, shown, in_view_of_junction)
    n_junctions = len(factors)
    for column in range(len(pool)):
        g = near[:, column]
        columns = np.flatnonzero(g.max(axis=0) * p.rates.max() > 1e-6 * mech.fp_road_per_m2) if p.roads else np.zeros(0, dtype=int)
        factors.append(_Factor(columns, np.full(len(g), mech.fp_road_per_m2), g[:, columns, None] * p.rates))

    def log_sum(values: np.ndarray) -> float:
        return float(values.max() + math.log(np.exp(values - values.max()).sum()))

    log_nodes, stages, messages = log_grid, [log_sum(log_grid)], []
    log_nodes = log_nodes + sum((np.log(f) for f in match_factors), np.log(norms).sum(axis=1))
    stages.append(log_sum(log_nodes))
    for first, last in ((0, n_junctions), (n_junctions, n_junctions + n_clean), (n_junctions + n_clean, len(factors))):
        log_p, prob, new = _absorb(prob, factors[first:last])
        messages += new
        log_nodes = log_nodes + log_p
        stages.append(log_sum(log_nodes))
    posterior = np.exp(log_nodes - log_sum(log_nodes))
    prob, messages = _settle(prob, factors, messages)

    pieces, support = {}, {}
    for column, i in enumerate(pool):
        f, message = factors[n_junctions + column], messages[n_junctions + column]
        total, part = f.expected(_without(prob, f, message))
        det = p.dets[i].instance_id
        share = posterior @ (part / total[:, None])
        pieces[det] = {p.row_ids[k]: float(v) for k, v in zip(f.rows, share) if v > 1e-4}
        if not p.clean[det]:
            support[det] = -math.log(float(posterior @ (1.0 / total))) + p.log_uniform
    junction_occlusion = _junction_states(p, shown, factors[:n_junctions], prob, messages[:n_junctions], posterior)

    belief, whole_disc = variants[0].belief, {}
    if joint:
        share = np.bincount(variant_of, weights=posterior, minlength=len(variants))
        belief = variants[int(share.argmax())].belief
        for place, (q, _) in enumerate(h.junctions):
            whole_disc[p.obs_junctions[q].instance_id] = float(sum(w for w, v in zip(share, variants) if v.outcomes[place] == 0))
    else:
        for q, j in h.junctions:
            w = shown[0, j] * p.junction_prior[j]
            whole_disc[p.obs_junctions[q].instance_id] = float(w[0] / w.sum())
        posterior = weights
        prob = np.repeat(prob, len(nodes), axis=0)
    terms = {
        "position, width": log_position,
        "bearing": log_match,
        "rows seen or missed": stages[1] - stages[0],
        "intersections": stages[2] - stages[1] + stages[0] + log_touch + sum(_log_legs(p, q, j) for q, j in h.junctions)
        + (len(p.obs_junctions) - len(h.junctions)) * math.log(mech.fp_junction_per_m2 / LEG_CHOICES),
        "clean but unmatched": stages[3] - stages[2] + n_clean * p.log_uniform,
        "partial detections": stages[4] - stages[3] + (len(pool) - n_clean) * p.log_uniform,
    }  # fmt: skip
    in_view = posterior @ seen
    given_view = np.einsum("q,qks->ks", posterior, prob * seen[..., None]) / np.maximum(in_view, 1e-12)[:, None]
    return Hypothesis(
        roads={
            p.dets[m.det].instance_id: tuple(p.row_ids[k] for k in p.runs[m.run].rows[m.first : m.last + 1])
            for m in h.matches
        },
        junctions={p.obs_junctions[q].instance_id: j for q, j in h.junctions},
        probability=0.0,
        log_weight=sum(terms.values()),
        belief=belief,
        terms=terms,
        occlusion=given_view,
        in_view=in_view,
        junction_occlusion=junction_occlusion,
        junction_in_view=np.array([1.0 if j in shown_as else v for j, v in enumerate(posterior @ in_view_j)]),
        whole=whole_disc,
        pieces=pieces,
        support=support,
    )


def solve_slice(
    evidence: SliceEvidence, mechanisms: Mechanisms, config: SolverConfig,
    occlusion_prior: Mapping[str, Sequence[float]] | None = None,
) -> SliceSolution:  # fmt: skip
    """N4 and N5 for one slice (module docstring). ``evidence`` comes from `SliceBuilder.build`.

    ``occlusion_prior``: CSJ row -> P(clear), P(partial), P(hidden) before this
    frame, as carried from the previous slice (`FilterLoop`). Rows it does not
    name start from their width's prior.
    """
    p = _Problem(evidence, mechanisms, config, occlusion_prior or {})
    cache: dict = {}
    scored = sorted((_score(p, h, cache) for h in _search(p)), key=lambda h: -h.log_weight)
    weights = np.exp(np.array([h.log_weight for h in scored]) - scored[0].log_weight)
    weights /= weights.sum()
    final = tuple(replace(h, probability=float(w)) for h, w in zip(scored, weights))

    def average(seen: str, states: str) -> list[RowOcclusion]:
        in_view = sum(h.probability * getattr(h, seen) for h in final)
        state = sum(h.probability * getattr(h, seen)[:, None] * getattr(h, states) for h in final)
        state = state / np.maximum(in_view, 1e-12)[:, None]
        return [RowOcclusion(*map(float, s), float(v)) for s, v in zip(state, in_view)]

    pieces = tuple(d.instance_id for d in p.dets if d.instance_id not in final[0].roads)
    return SliceSolution(
        config.mode, final, dict(zip(p.row_ids, average("in_view", "occlusion"))),
        tuple(average("junction_in_view", "junction_occlusion")), pieces, p.unlocated,
    )  # fmt: skip
