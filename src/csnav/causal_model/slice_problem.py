"""One slice's evidence arranged for solving: what a detection would measure if it showed a given CSJ row.

`SliceProblem` holds the detections, the candidates as runs of touching rows,
and the geometry and probabilities that the search
(`csnav.causal_model.hypothesis_search`) and the scoring
(`csnav.causal_model.hypothesis_score`) both need, so neither has its own copy.
The formulas are in `docs/phase3_n4_math.md`.

Frame: slice ENU, meters. A *state error* is ``delta`` of `csnav.causal_model.localization`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.stats import norm
from shapely.geometry import LineString, Point

from csnav.causal_model.config import (
    JUNCTION_OUTCOMES,
    LEG_CHOICES,
    OCCLUSION_STATES,
    ROW_STATES,
    Mechanisms,
    SolverConfig,
)
from csnav.causal_model.localization import (
    Measurement,
    belief_nodes,
    prior_belief,
    true_ground,
)
from csnav.causal_model.streets import StreetBelief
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

#: Places in `JUNCTION_OUTCOMES`.
WHOLE, PART, NONE = range(len(JUNCTION_OUTCOMES))
#: Probability of a match the geometry rules out at one position.
FLOOR = 1e-9
_SNAP_M = 0.5  # row ends closer than this touch, meters


def is_clean(road: MetricRoad, config: SolverConfig) -> bool:
    """Whether a detection's own shape lets it set position (`CleanRule`, except the width check against a row)."""
    return bool(
        road.has_centerline
        and config.clean.shape_ok(road.length_m, road.width_m_median, road.width_m_iqr, road.n_width_samples, road.poor_fit)
    )


@dataclass(frozen=True)
class Run:
    """Touching CSJ rows of one street and width: ``rows`` (candidate indices) in order, ``edges`` their arc lengths."""

    line: LineString
    rows: tuple[int, ...]
    edges: np.ndarray  # (len(rows), 2) meters along ``line``
    width_m: float


def group_runs(roads: tuple[ExpectedRoad, ...]) -> list[Run]:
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
        out.append(Run(line, tuple(members), np.array([spans[k] for k in members]), roads[members[0]].width_m))
    return out


def detection_middle(road: MetricRoad) -> np.ndarray:
    """The point halfway along a detection's centerline, slice ENU meters."""
    return line_middle(road.polyline_enu)


@dataclass(frozen=True)
class Fit:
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
        return (true_ground(self.middle, np.atleast_2d(nodes)) - true_ground(self.middle, self.at)) @ self.tangent


@dataclass(frozen=True)
class Match:
    """Detection ``det`` shows rows ``first..last`` of ``run``."""

    det: int
    run: int
    first: int
    last: int


class SliceProblem:
    """One slice's evidence arranged for the search and the scoring."""

    def __init__(self, evidence: SliceEvidence, mech: Mechanisms, config: SolverConfig, streets: StreetBelief) -> None:
        self.mech, self.config = mech, config
        self.roads = evidence.candidates.roads
        self.junctions = evidence.candidates.intersections
        self.row_ids = [r.segment_id for r in self.roads]
        self.runs = group_runs(self.roads)
        self.prior = prior_belief(evidence.pose)
        located = [r for r in evidence.observation.roads if r.has_centerline]
        self.unlocated = tuple(r.instance_id for r in evidence.observation.roads if not r.has_centerline)
        self.clean = {r.instance_id: is_clean(r, config) for r in located}
        if config.occluded_roads == "ignore":
            located = [r for r in located if self.clean[r.instance_id]]
        self.dets: list[MetricRoad] = sorted(located, key=lambda r: -r.length_m)
        self.obs_junctions: tuple[MetricIntersection, ...] = evidence.observation.intersections
        self.middles = np.array([detection_middle(r) for r in self.dets]).reshape(-1, 2)
        # By `ROW_STATES`; nothing is detected of a row that is not there.
        rates = [0.0 if config.occluded_roads == "ignore" else mech.piece_rate[o] for o in OCCLUSION_STATES]
        self.rates = np.array([*rates, 0.0])
        self.outcomes = np.array([*(mech.outcomes[o] for o in OCCLUSION_STATES), (FLOOR, FLOOR, 1.0)])  # (states, outcomes)
        self.streets = streets
        self.state_prior = np.array([streets.row(r) for r in self.row_ids]).reshape(-1, len(ROW_STATES))
        # An unmatched road detection's bearing (deg) and width (m) are uniform.
        self.log_uniform = -math.log(180.0) - math.log(mech.width_range_m[1] - mech.width_range_m[0])
        self._junction_model()
        self._planes(np.asarray(evidence.candidates.footprint_enu.exterior.coords)[:-1])
        #: Every straight piece of a row: its ends, and ``(pieces, rows)`` meters of it that belong to each row.
        pieces = [(a, b, k) for k, r in enumerate(self.roads) for part in r.parts_enu for a, b in pairwise(part)]
        self._from, self._to = (np.array([p[i] for p in pieces]).reshape(-1, 2) for i in (0, 1))
        self._piece_m = np.zeros((len(pieces), len(self.roads)))
        self._piece_m[np.arange(len(pieces)), [k for *_, k in pieces]] = np.linalg.norm(self._to - self._from, axis=1)
        self.row_length = self._piece_m.sum(axis=0)
        self.nodes = belief_nodes(self.prior, mech.piece_sigma_m)

    def _junction_model(self) -> None:
        """P(what is shown of junction j | its rows' states) = ``junction_base[j] + sum_k junction_gain[j][k, state of k]``.

        With probability ``junction_follows_rows`` the disc is covered like one
        of its rows, picked at random; else it is clear. Discs that overlap on
        the map raise the state to at least `Mechanisms.overlap_state`. A row
        that is not there covers its disc completely.
        """
        mech, table = self.mech, self.mech.junction_table()
        follow = mech.junction_follows_rows
        copied = np.minimum(np.arange(len(ROW_STATES)), len(table) - 1)  # a row that is not there covers like a hidden one
        index = {row: k for k, row in enumerate(self.row_ids)}
        self.junction_rows, self.junction_base, self.junction_gain = [], [], []
        self.junction_state = []  # (rows + 1, states, states): state of the disc if it copies that row, or none (last)
        for j in self.junctions:
            floor = np.maximum(copied, mech.overlap_state(j.covered_share))  # by `ROW_STATES`
            shown, state = table[floor], np.eye(len(table))[floor]  # by the state it copies
            known = [index[r] for r in j.segment_ids if r in index]
            share = follow / len(j.segment_ids)
            # A row outside the candidates cannot be solved for: it keeps the prior of an unknown width.
            other = (1.0 - follow) * np.eye(len(ROW_STATES))[0] + share * (len(j.segment_ids) - len(known)) * np.array(mech.row_rates(math.nan))
            self.junction_rows.append(np.array(known, dtype=int))
            self.junction_base.append(other @ shown)
            self.junction_gain.append(np.tile(share * shown, (len(known), 1, 1)))
            self.junction_state.append((other @ state, share * state))
        prior = [b + np.einsum("ks,ksx->x", self.state_prior[k], g)
                 for k, b, g in zip(self.junction_rows, self.junction_base, self.junction_gain, strict=True)]  # fmt: skip
        self.junction_prior = np.array(prior).reshape(-1, len(JUNCTION_OUTCOMES))  # (junctions, outcomes), before anything is seen

    def _planes(self, corners: np.ndarray) -> None:
        """The footprint's edges as inward half-planes ``n . p >= c`` (it is convex)."""
        self.corners = corners
        edge = np.roll(corners, -1, axis=0) - corners
        n = np.column_stack([-edge[:, 1], edge[:, 0]]) / np.linalg.norm(edge, axis=1)[:, None]
        if np.mean(np.sum((corners.mean(axis=0) - corners) * n, axis=1)) < 0:
            n = -n
        self.plane_n, self.plane_c = n, np.sum(corners * n, axis=1)

    def _inside(self, points: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        """``(planes, Q, N)``: meters of each ground point inside each edge of the true footprint, at each state error."""
        scale = 1.0 + nodes[:, 2:3]
        return np.stack([(points @ n)[None] - (nodes[:, :2] @ n)[:, None] - scale * c for n, c in zip(self.plane_n, self.plane_c, strict=True)])

    def visible_length(self, nodes: np.ndarray) -> np.ndarray:
        """``(Q, rows)`` meters of each row inside the camera footprint at each state error: exact for the map's straight pieces."""
        low, high = np.zeros((len(nodes), len(self._from))), np.ones((len(nodes), len(self._from)))  # the part inside, as shares of the piece
        for a, b in zip(self._inside(self._from, nodes), self._inside(self._to, nodes), strict=True):
            crossing = np.divide(a, a - b, out=np.zeros_like(a), where=a != b)
            low = np.where(b > a, np.maximum(low, crossing), low)
            high = np.where(b < a, np.minimum(high, crossing), np.where((a == b) & (a < 0.0), 0.0, high))
        return np.clip(high - low, 0.0, None) @ self._piece_m

    def junctions_in_view(self, nodes: np.ndarray) -> np.ndarray:
        """``(Q, junctions)``: whether each candidate junction is well inside the footprint."""
        return self.junction_depth(nodes) > self.mech.min_visible_m

    def junction_depth(self, nodes: np.ndarray) -> np.ndarray:
        """``(Q, junctions)``: meters from each candidate junction to the nearest edge of the footprint, negative outside it."""
        if not self.junctions:
            return np.zeros((len(nodes), 0))
        return self._inside(np.array([j.position_enu for j in self.junctions]), nodes).min(axis=0)

    def row_distance(self, i: int, nodes: np.ndarray) -> np.ndarray:
        """``(Q, rows)`` meters from detection ``i``'s middle to each row at each state error."""
        points = true_ground(self.middles[i], nodes)
        return np.column_stack([perpendicular_distances(points, r.parts_enu) for r in self.roads])

    def fit(self, i: int, run: Run, at: np.ndarray) -> Fit | None:
        """Detection ``i`` on ``run``, linearized at state error ``at``."""
        det, m, mech = self.dets[i], self.middles[i], self.mech
        here = true_ground(m, at)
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
        return Fit(tuple(ms), fixed, error, (arc - half, arc + half), t, m, np.asarray(at, dtype=float))

    def window(self, match: Match, fit: Fit) -> tuple[float, float]:
        """The slides along the run (meters) for which the detection covers exactly the rows of ``match``."""
        run = self.runs[match.run]
        a, b = fit.span[0] + self.mech.end_tolerance_m, fit.span[1] - self.mech.end_tolerance_m
        if a > b:
            a = b = (a + b) / 2.0
        (a0, a1), (b0, b1) = run.edges[match.first], run.edges[match.last]
        return max(a0 - a, b0 - b), min(a1 - a, b1 - b)

    def width_ok(self, i: int, run: Run) -> bool:
        """Whether detection ``i`` is as wide as ``run``, within the clean rule."""
        if self.config.occluded_roads == "localize" and not self.clean[self.dets[i].instance_id]:
            return True
        w = self.dets[i].width_m_median
        return self.config.clean.width_ok(w / run.width_m - 1.0)

    def log_topology(self, det: MetricRoad, rows: tuple[int, ...], junctions: tuple[tuple[int, int], ...]) -> float:
        """The junctions a road touches in the image must be junctions of its rows on the map."""
        shown, total = {self.row_ids[k] for k in rows}, 0.0
        for q, j in junctions:
            if self.obs_junctions[q].instance_id in det.intersection_ids and not shown & set(self.junctions[j].segment_ids):
                total += math.log(self.mech.topology_penalty)
        return total

    def junction_fit(self, q: int, j: int, outcome: int) -> Measurement:
        """The center of detection ``q`` measures the position of junction ``j``: well if the disc was seen whole, else badly."""
        m, sigma = self.obs_junctions[q].position_enu, self.mech.center_part_sigma_m if outcome == PART else self.mech.center_sigma_m
        return Measurement(self.junctions[j].position_enu - m, np.column_stack([np.eye(2), m]), np.eye(2) * sigma**2)

    def seen_as(self, q: int) -> tuple[int, ...]:
        """The outcomes a junction detection can have: a disc cut by the frame edge was seen in part."""
        return (PART,) if self.obs_junctions[q].cut else (WHOLE, PART)

    def log_legs(self, q: int, j: int) -> float:
        """``ln P(legs counted | legs on the map)``; a cut disc's count says nothing."""
        seen = self.obs_junctions[q]
        return -math.log(LEG_CHOICES) if seen.cut else math.log(self.mech.legs_probability(seen.legs, self.junctions[j].legs))
