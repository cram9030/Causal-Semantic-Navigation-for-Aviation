"""Solves the slice causal model: which CSJ rows were seen (N4), which are occluded, and the state (N5).

See `docs/phase3_n4_design.md` §4. The unknowns are Object Presence (which
detection shows which CSJ rows), one occlusion state per row in view, and the
true position. `solve_slice` returns their posterior in either
`SolverConfig.mode`:

* ``joint``: P(IDs | evidence) with one true position shared by every road;
* ``two_stage``: N4 scores each detection against the prediction on its own
  and commits to the best set; N5 solves position from that set.

Both modes use the same candidates, mechanisms and search, so they differ only
in the algorithm. Every road detection is either matched to a chain of
touching CSJ rows, where it sets position, or left in the pool, where it is a
piece of some row or a false positive and never moves the state.

Frame: slice ENU, meters. Nothing here knows the truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2, norm
from shapely.geometry import LineString, Point

from csnav.causal_model.config import OCCLUSION_STATES, Mechanisms, SolverConfig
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
_LEG_CHOICES = 5  # leg counts a detection can report (1-5)
_SNAP_M = 0.5  # row ends closer than this touch, meters


@dataclass(frozen=True)
class Hypothesis:
    """One complete set of CSJ IDs and its posterior ``probability``.

    ``roads``: detection id -> the CSJ rows it shows. ``junctions``: detection
    id -> index into ``Candidates.intersections``. Detections absent from both
    are pieces or false positives. ``belief`` is the state given this set.
    ``terms`` are named natural-log terms that sum to ``log_weight``.
    ``occlusion`` is P(state | this set) per row, `OCCLUSION_STATES` order.
    """

    roads: dict[int, tuple[str, ...]]
    junctions: dict[int, int]
    probability: float
    log_weight: float
    belief: StateBelief
    terms: dict[str, float]
    occlusion: np.ndarray = field(repr=False)
    in_view: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class RowOcclusion:
    """A CSJ row's hidden state: P(clear), P(partial), P(hidden) given that it is in view, and P(in view)."""

    clear: float
    partial: float
    hidden: float
    in_view: float


@dataclass(frozen=True)
class SliceSolution:
    """The solved slice.

    ``hypotheses`` are sorted, most probable first, and their probabilities sum
    to 1. ``occlusion`` has every candidate row. ``pieces`` are the detections
    the best set left unmatched, ``unlocated`` those with no centerline, which
    carry no evidence.
    """

    mode: str
    hypotheses: tuple[Hypothesis, ...]
    occlusion: dict[str, RowOcclusion]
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
        """P(CSJ row is shown by road detection ``instance_id``), over every set of IDs."""
        out: dict[str, float] = {}
        for h in self.hypotheses:
            for row in h.roads.get(instance_id, ()):
                out[row] = out.get(row, 0.0) + h.probability
        return out


def is_clean(road: MetricRoad, config: SolverConfig) -> bool:
    """Whether a detection's own shape lets it set position (`CleanRule`, except the width check against a row)."""
    rule = config.clean
    return bool(
        road.has_centerline
        and road.n_width_samples >= rule.min_width_samples
        and road.length_m >= rule.min_length_widths * road.width_m_median
        and road.width_m_iqr <= rule.max_width_iqr * road.width_m_median
        and not (rule.reject_poor_fit and road.poor_fit)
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

    def __init__(self, evidence: SliceEvidence, mech: Mechanisms, config: SolverConfig) -> None:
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
        self.obs_junctions: list[MetricIntersection] = [q for q in evidence.observation.intersections if not q.cut]
        self.middles = np.array([detection_middle(r) for r in self.dets]).reshape(-1, 2)
        self.rates = np.array([0.0 if config.occluded_roads == "ignore" else mech.piece_rate[o] for o in OCCLUSION_STATES])
        self.state_prior = np.array([mech.occlusion_rates(r.width_m) for r in self.roads]).reshape(-1, 3)  # (rows, states)
        self.outcomes = np.array([mech.outcomes[o] for o in OCCLUSION_STATES])  # (states, outcomes)
        # An unmatched road detection's bearing (deg) and width (m) are uniform.
        self.log_uniform = -math.log(180.0) - math.log(mech.width_range_m[1] - mech.width_range_m[0])
        self._planes(np.asarray(evidence.candidates.footprint_enu.exterior.coords)[:-1])
        self._samples()
        self.nodes = belief_nodes(self.prior, mech.piece_sigma_m)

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
        return not math.isfinite(run.width_m) or abs(w / run.width_m - 1.0) <= self.config.clean.max_width_error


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


def _junction_fit(p: _Problem, q: int, j: int) -> tuple[Measurement, float]:
    m, target = p.obs_junctions[q].position_enu, p.junctions[j]
    H = np.column_stack([np.eye(2), m])
    exact = p.obs_junctions[q].legs == target.legs
    legs = p.mech.legs_exact if exact else (1.0 - p.mech.legs_exact) / (_LEG_CHOICES - 1)
    return Measurement(target.position_enu - m, H, np.eye(2) * p.mech.center_sigma_m**2), math.log(legs)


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
        grown = [_Partial(b.score + math.log(mech.fp_junction_per_m2 / _LEG_CHOICES), b.belief, b.matches, b.junctions) for b in beam]
        for j, target in enumerate(p.junctions):
            m, legs = _junction_fit(p, q, j)
            S = m.H @ p.prior.cov @ m.H.T + m.R
            if float(m.z @ np.linalg.solve(S, m.z)) > gate2:
                continue
            for b in beam:
                if any(used == j for _, used in b.junctions):
                    continue
                belief, log_p = update(b.belief if joint else p.prior, m)
                score = b.score + log_p + legs + math.log(mech.junction_detect / (1.0 - mech.junction_detect))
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


def _solve_state(p: _Problem, h: _Partial) -> tuple[StateBelief, dict[int, _Fit], float]:
    """N5: position from one set of IDs, relinearized once where the roads curve. Also its ``ln p`` of the measurements."""
    belief, fits, log_p = p.prior, {}, 0.0
    for _ in range(2):
        fits = {m.det: p.fit(m.det, p.runs[m.run], belief.mean) for m in h.matches}
        ms = [x for f in fits.values() for x in f.measurements] + [_junction_fit(p, q, j)[0] for q, j in h.junctions]
        belief, log_p = fuse(p.prior, ms)
    return belief, fits, log_p


def _occlusion_and_pieces(
    prob: np.ndarray, rates: np.ndarray, near: np.ndarray, fp: float
) -> tuple[np.ndarray, np.ndarray]:
    """``ln p(pieces)`` per position, and P(occlusion state) after them.

    ``prob`` ``(Q, rows, states)`` is each row's state distribution before the
    pieces, ``rates`` the pieces per state, ``near`` ``(Q, pieces, rows)`` the
    density of a piece of that row lying there. A piece comes from any row or
    from clutter ``fp``. Rows are updated one piece at a time and kept
    independent of each other, which is exact unless rows share several pieces.
    """
    log_p, prob = np.zeros(len(prob)), prob.copy()
    for d in range(near.shape[1]):
        g = near[:, d]
        columns = np.flatnonzero(g.max(axis=0) * rates.max() > 1e-6 * fp)
        if not len(columns):
            log_p += math.log(fp)
            continue
        g, sub = g[:, columns], prob[:, columns]
        expected = (sub @ rates) * g
        total = fp + expected.sum(axis=1)
        given_state = (total[:, None] - expected)[..., None] + g[..., None] * rates
        prob[:, columns] = sub * given_state / total[:, None, None]
        log_p += np.log(total)
    return log_p, prob


def _score(p: _Problem, h: _Partial, cache: dict) -> Hypothesis:
    """The model's log probability of one complete set of IDs with everything measured, true position summed out."""
    mech, joint = p.mech, p.config.mode == "joint"
    belief, fits, log_position = _solve_state(p, h)
    if joint:
        nodes, weights = belief_nodes(belief, mech.piece_sigma_m)
        near_of: dict[int, np.ndarray] = {}
    else:  # each detection against the prediction, on its own
        nodes, weights = p.nodes
        near_of = cache
        fits = {m.det: p.fit(m.det, p.runs[m.run], p.prior.mean) for m in h.matches}
        log_position = sum(fuse(p.prior, f.measurements)[1] for f in fits.values())
        log_position += sum(update(p.prior, _junction_fit(p, q, j)[0])[1] for q, j in h.junctions)
    if joint or "visible" not in cache:
        visible, in_view_j = p.visible_length(nodes), p.junctions_in_view(nodes)
        if not joint:
            cache["visible"], cache["junctions"] = visible, in_view_j
    else:
        visible, in_view_j = cache["visible"], cache["junctions"]
    seen = visible >= mech.min_visible_m  # (Q, rows)

    # Matches: where each detection lies along its run, and which outcome that makes for its rows.
    covered, count = np.zeros_like(visible), np.zeros(len(p.roads), dtype=int)
    match_factors, log_match = [], 0.0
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
        log_match += fit.log_fixed + _log_topology(p, p.dets[m.det], rows, h.junctions)

    # Hidden occlusion: P(state) x P(what was seen of the row | state), per row and position.
    out = p.outcomes
    whole = covered >= mech.whole_coverage * np.maximum(visible, 1e-9)
    like = np.where(count[None, :, None] == 0, out[:, 2], out[:, 1] ** np.maximum(count, 1)[None, :, None])
    like = np.where((whole & (count == 1))[..., None], out[:, 0], like) * np.exp(-p.rates)
    like = np.where(seen[..., None], like, np.where(count == 0, 1.0, _FLOOR)[None, :, None])
    rows_joint = like * p.state_prior  # (Q, rows, states), not normalized

    matched = {m.det for m in h.matches}
    pool = [i for i in range(len(p.dets)) if i not in matched]
    near = np.zeros((len(nodes), len(pool), len(p.roads)))
    for column, i in enumerate(pool if p.roads else ()):
        if i not in near_of:
            near_of[i] = norm.pdf(p.row_distance(i, nodes), 0.0, mech.piece_sigma_m) * seen / np.maximum(visible, 1.0)
        near[:, column] = near_of[i]
    missed = in_view_j.copy()
    missed[:, [j for _, j in h.junctions]] = False
    log_missed = math.log(1.0 - mech.junction_detect)

    if joint:
        norms = rows_joint.sum(axis=2)
        log_layout = sum((np.log(f) for f in match_factors), np.log(norms).sum(axis=1)) + missed.sum(axis=1) * log_missed
        log_pieces, occlusion = _occlusion_and_pieces(rows_joint / norms[..., None], p.rates, near, mech.fp_road_per_m2)
        log_nodes = np.log(weights) + log_layout + log_pieces
        top = log_nodes.max()
        posterior = np.exp(log_nodes - top)
        log_space = float(top + math.log(posterior.sum()))
        posterior /= posterior.sum()
    else:  # every factor averaged over the prediction separately
        posterior = weights
        averaged = np.einsum("q,qks->ks", weights, rows_joint)
        norms = averaged.sum(axis=1)
        miss = np.log(1.0 - (weights @ missed) * mech.junction_detect).sum()
        log_pieces, state = _occlusion_and_pieces(
            (averaged / norms[:, None])[None], p.rates, np.einsum("q,qdk->dk", weights, near)[None], mech.fp_road_per_m2
        )
        log_space = float(sum(math.log(weights @ f) for f in match_factors) + np.log(norms).sum() + miss + log_pieces[0])
        occlusion = np.repeat(state, len(nodes), axis=0)
    log_other = (
        sum(_junction_fit(p, q, j)[1] for q, j in h.junctions)
        + len(h.junctions) * math.log(mech.junction_detect)
        + (len(p.obs_junctions) - len(h.junctions)) * math.log(mech.fp_junction_per_m2 / _LEG_CHOICES)
    )
    in_view = posterior @ seen
    given_view = np.einsum("q,qks->ks", posterior, occlusion * seen[..., None]) / np.maximum(in_view, 1e-12)[:, None]
    terms = {
        "position, width": log_position,
        "bearing, topology": log_match + len(pool) * p.log_uniform,
        "junction legs, false junctions": log_other,
        "rows seen or missed, occlusion, pieces": log_space,
    }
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
    )


def solve_slice(evidence: SliceEvidence, mechanisms: Mechanisms, config: SolverConfig) -> SliceSolution:
    """N4 and N5 for one slice (module docstring). ``evidence`` comes from `SliceBuilder.build`."""
    p = _Problem(evidence, mechanisms, config)
    cache: dict = {}
    scored = sorted((_score(p, h, cache) for h in _search(p)), key=lambda h: -h.log_weight)
    weights = np.exp(np.array([h.log_weight for h in scored]) - scored[0].log_weight)
    weights /= weights.sum()
    final = tuple(
        Hypothesis(h.roads, h.junctions, float(w), h.log_weight, h.belief, h.terms, h.occlusion, h.in_view)
        for h, w in zip(scored, weights)
    )
    in_view = sum(h.probability * h.in_view for h in final)
    state = sum(h.probability * h.in_view[:, None] * h.occlusion for h in final) / np.maximum(in_view, 1e-12)[:, None]
    occlusion = {row: RowOcclusion(*map(float, state[k]), float(in_view[k])) for k, row in enumerate(p.row_ids)}
    pieces = tuple(d.instance_id for d in p.dets if d.instance_id not in final[0].roads)
    return SliceSolution(config.mode, final, occlusion, pieces, p.unlocated)
