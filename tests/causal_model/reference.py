"""The slice model of `docs/phase3_n4_math.md` summed out by brute force, for real streets. Slow, and only for a few rows.

Written from the definitions. It shares no geometry or probability code with the solvers, only their inputs
(`SliceEvidence`, `Mechanisms`, `SolverConfig`): it sums over every set of IDs (no gate, no search), every state of
every row and street, and a fine grid of positions, without a graph, message passing or linearization.

Frame: slice ENU, meters. A position is the true state minus the prediction: east m, north m, height fraction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations, pairwise, product

import numpy as np
import shapely
from scipy.stats import norm

from csnav.causal_model.config import ROW_STATES, Mechanisms, SolverConfig
from csnav.scene_graph.slice_builder import SliceEvidence

_SEEN = ("clear", "partial", "hidden")
_TINY = 1e-9


@dataclass(frozen=True)
class Exact:
    """``ids``: as `csnav.causal_model.solvers.Localization.ids`. ``mean``: position given the most probable IDs. ``rows``: P(state).

    ``left_out``: at most this much probability was not summed. ``missed``: P(no detection matched to it, its state, and it is in view) ``(4,)``.
    """

    ids: dict[tuple, float]
    mean: np.ndarray
    rows: dict[str, np.ndarray]
    left_out: float
    missed: dict[str, np.ndarray]


def _chains(roads) -> list[tuple[np.ndarray, list[int]]]:
    """Every run: its points, and its rows in order. Rows of one street and width whose ends touch form a run."""
    line = [max(r.parts_enu, key=len) for r in roads]
    key = [(r.landmark.attributes.get("STREETMASTERID"), r.landmark.width) for r in roads]
    left, out = set(range(len(roads))), []
    while left:
        k = min(left)
        left.remove(k)
        points, rows = line[k], [k]
        grown = key[k][0] is not None
        while grown:
            grown = False
            for other in sorted(left):
                if key[other] != key[k]:
                    continue
                for at_end, flip in product((True, False), (False, True)):
                    add = line[other][::-1] if flip else line[other]
                    gap = points[-1] - add[0] if at_end else add[-1] - points[0]
                    if np.hypot(*gap) < 0.5:
                        points = np.vstack([points, add[1:]] if at_end else [add[:-1], points])
                        rows = [*rows, other] if at_end else [other, *rows]
                        left.remove(other)
                        grown = True
                        break
                if grown:
                    break
        out.append((points, rows))
    return out


def _on_line(points: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed offset (m), arc length (m) and bearing (deg) of each of ``at`` ``(Q, 2)`` on a line whose ends go on straight."""
    best, start = None, 0.0
    segments = list(pairwise(points))
    for i, (a, b) in enumerate(segments):
        size = float(np.hypot(*(b - a)))
        if size == 0.0:
            continue
        t = (b - a) / size
        along = (at - a) @ t
        inside = np.clip(along, -np.inf if i == 0 else 0.0, np.inf if i == len(segments) - 1 else size)
        gap = np.linalg.norm(at - a - inside[:, None] * t, axis=1)
        offset = (at - a) @ np.array([-t[1], t[0]])
        here = [gap, offset, start + inside, np.full(len(at), math.degrees(math.atan2(t[0], t[1])) % 180.0)]
        best = here if best is None else [np.where(gap < best[0], new, old) for new, old in zip(here, best, strict=True)]
        start += size
    return best[1], best[2], best[3]


def _rates(mech: Mechanisms, width_m: float) -> np.ndarray:
    return np.array([*((1.0 - mech.absent_rate) * p for p in mech.occlusion_rates(width_m)), mech.absent_rate])


def _states(roads, mech: Mechanisms, do: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """Every combination of row states ``(C, rows)``, and P of each with the streets' states summed out. ``do``: rows set to a state."""
    combos = np.array(list(product(range(4), repeat=len(roads))), dtype=int).reshape(-1, len(roads))
    own, f, p = [_rates(mech, r.width_m) for r in roads], mech.row_follows_street, np.ones(len(combos))
    for street in {r.street for r in roads}:
        rows = [k for k, r in enumerate(roads) if r.street == street]
        of_street = np.mean([own[k] for k in rows], axis=0)
        rows = [k for k in rows if roads[k].segment_id not in do]
        p *= sum(of_street[s] * np.prod([f * (combos[:, k] == s) + (1 - f) * own[k][combos[:, k]] for k in rows], axis=0) for s in range(4))
    for k, r in enumerate(roads):
        if r.segment_id in do:
            p = p * (combos[:, k] == ROW_STATES.index(do[r.segment_id]))
    return combos, p


def _disc_states(disc, roads, mech: Mechanisms, combos: np.ndarray) -> np.ndarray:
    """``(C, 3)``: P(state of an intersection | the states of the rows)."""
    least, out = sum(disc.covered_share >= c for c in mech.state_cutoffs), np.zeros((len(combos), 3))
    out[:, max(0, least)] += 1.0 - mech.junction_follows_rows
    index = {r.segment_id: k for k, r in enumerate(roads)}
    for row in disc.segment_ids:
        share = mech.junction_follows_rows / len(disc.segment_ids)
        if row in index:
            out[np.arange(len(combos)), np.maximum(np.minimum(combos[:, index[row]], 2), least)] += share
        else:
            for s, p in enumerate(_rates(mech, math.nan)):
                out[:, max(min(s, 2), least)] += share * p
    return out


def exact(
    evidence: SliceEvidence, mech: Mechanisms, config: SolverConfig, *, step_m: float = 1.0, height_step: float = 0.01,
    discs_by_share: bool = True, map_sigma_m: float = 0.5, skip: float = 1e-4, do: dict[str, str] | None = None,
) -> Exact:  # fmt: skip
    """The answer. ``discs_by_share``: an intersection cut by the frame edge is found in proportion to its share in view, as in the causal
    model; else as in the multi-hypothesis solver (in view if matched). ``map_sigma_m`` matters only for two sightings of one row.
    ``do``: rows whose state is set from outside, whatever their street."""
    roads, discs = evidence.candidates.roads, evidence.candidates.intersections
    variance = np.diag(evidence.pose.covariance_enu) / np.array([1.0, 1.0, evidence.pose.agl_m**2])
    axes = [np.arange(-(n := int(3.4 * math.sqrt(v) / s)), n + 1) * s for v, s in zip(variance, (step_m, step_m, height_step), strict=True)]
    x = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    prior = np.exp(-0.5 * (x**2 / variance).sum(axis=1))

    def moved(point: np.ndarray) -> np.ndarray:
        return point * (1.0 + x[:, 2:]) + x[:, :2]

    corners = np.asarray(evidence.candidates.footprint_enu.exterior.coords)
    frame = shapely.polygons(corners[None] * (1.0 + x[:, 2, None, None]) + x[:, None, :2])
    visible = np.column_stack([shapely.length(shapely.intersection(frame, shapely.multilinestrings([shapely.linestrings(p) for p in r.parts_enu])))
                               for r in roads]) if roads else np.zeros((len(x), 0))  # fmt: skip
    in_view = visible >= mech.min_visible_m
    share, deep = np.ones((len(x), len(discs))), np.ones((len(x), len(discs)), dtype=bool)
    for j, d in enumerate(discs):
        center = shapely.Point(d.position_enu)
        circle = center.buffer(d.radius_m, quad_segs=32)
        share[:, j] = shapely.area(shapely.intersection(frame, circle)) / circle.area
        deep[:, j] = shapely.contains_xy(frame, *d.position_enu) & (shapely.distance(shapely.boundary(frame), center) > mech.min_visible_m)

    combos, p_combo = _states(roads, mech, do or {})
    piece_rate = np.array([*(mech.piece_rate[s] for s in _SEEN), 0.0])
    outcome = np.array([*(mech.outcomes[s] for s in _SEEN), (_TINY, _TINY, 1.0)])
    disc_outcome = np.array([mech.junction_outcomes[s] for s in _SEEN])
    shown = [_disc_states(d, roads, mech, combos) @ disc_outcome for d in discs]  # (C, outcomes) each

    # What each road detection can show: (rows, density along, offset, width and bearing density, [meters covered per row], span at the prediction)
    dets, chains = [d for d in evidence.observation.roads if d.has_centerline], _chains(roads)
    uniform = 1.0 / 180.0 / (mech.width_range_m[1] - mech.width_range_m[0])
    options, near = [], []
    here = int(np.abs(x).sum(axis=1).argmin())
    for d in dets:
        middle, found = moved(shapely.get_coordinates(shapely.line_interpolate_point(shapely.linestrings(d.polyline_enu), 0.5, normalized=True))[0]), []
        size, half = d.length_m, d.length_m / 2.0
        near.append(np.column_stack([
            norm.pdf(shapely.distance(shapely.points(middle), shapely.multilinestrings([shapely.linestrings(p) for p in r.parts_enu])), scale=mech.piece_sigma_m)
            * in_view[:, k] / np.maximum(visible[:, k], 1.0) for k, r in enumerate(roads)
        ]) if roads else np.zeros((len(x), 0)))  # fmt: skip
        if config.clean.shape_ok(d.length_m, d.width_m_median, d.width_m_iqr, d.n_width_samples, d.poor_fit):
            own = _on_line(d.polyline_enu, shapely.get_coordinates(shapely.line_interpolate_point(shapely.linestrings(d.polyline_enu), 0.5, normalized=True)))
            for points, rows in chains:
                width = roads[rows[0]].width_m
                if not config.clean.width_ok(d.width_m_median / width - 1.0):
                    continue
                offset, arc, bearing = _on_line(points, middle)
                turn = (own[2] - bearing + 90.0) % 180.0 - 90.0
                shape = norm.pdf(turn, scale=mech.bearing_sigma_deg)
                shape = shape * (norm.pdf(d.width_m_median / width - 1.0 + x[:, 2], scale=mech.width_rel_sigma) / width if math.isfinite(width) else uniform * 180.0)
                lengths = [float(np.linalg.norm(np.diff(max(roads[k].parts_enu, key=len), axis=0), axis=1).sum()) for k in rows]
                edges = np.concatenate([[0.0], np.cumsum(lengths)])
                inner = max(half - mech.end_tolerance_m, 0.0)
                for i in range(len(rows)):
                    for j in range(i, len(rows)):
                        low = np.maximum(edges[i] - (arc - inner), edges[j] - (arc + inner))
                        high = np.minimum(edges[i + 1] - (arc - inner), edges[j + 1] - (arc + inner))
                        there = np.maximum(norm.cdf(high / 2.0) - norm.cdf(low / 2.0), _TINY) / np.maximum(visible[:, rows[i : j + 1]].sum(axis=1), size)
                        cover = {rows[n]: np.clip(np.minimum(edges[n + 1], arc + half) - np.maximum(edges[n], arc - half), 0.0, None) for n in range(i, j + 1)}
                        under = min(range(i, j + 1), key=lambda n: max(edges[n] - arc[here], arc[here] - edges[n + 1]))
                        found.append((tuple(rows[i : j + 1]), there * shape, offset, rows[under], cover, (rows[0], arc[here] - half, arc[here] + half)))
        options.append(found)

    found_discs = evidence.observation.intersections
    sees = []  # per disc detection: [(intersection, outcome, density)]
    for q in found_discs:
        at, now = moved(q.position_enu), []
        for j, d in enumerate(discs):
            legs = 0.2 if q.cut else mech.legs_exact if q.legs == d.legs else (1.0 - mech.legs_exact) / 4.0
            for kind, sigma in ((1, mech.center_part_sigma_m),) if q.cut else ((0, mech.center_sigma_m), (1, mech.center_part_sigma_m)):
                now.append((j, kind, legs * norm.pdf(at - d.position_enu, scale=sigma).prod(axis=1)))
        sees.append(now)

    def touching(d, rows, choice) -> float:
        of = [discs[c[0]].segment_ids for q, c in zip(found_discs, choice, strict=True) if c is not None and q.instance_id in d.intersection_ids]
        return math.prod(1.0 if {roads[k].segment_id for k in rows} & set(ids) else mech.topology_penalty for ids in of)

    jobs = []
    for match, choice in product(product(*([None, *o] for o in options)), product(*([None, *s] for s in sees))):
        used = [c[0] for c in choice if c is not None]
        spans = [m[5] for m in match if m is not None]
        if len(set(used)) < len(used) or any(a[0] == b[0] and min(a[2], b[2]) - max(a[1], b[1]) > mech.end_tolerance_m for a, b in combinations(spans, 2)):
            continue
        base = prior * math.prod(mech.fp_junction_per_m2 / 5.0 for c in choice if c is None)
        for c in choice:
            base = base if c is None else base * c[2]
        by_row: dict[int, list[np.ndarray]] = {}
        for d, m in zip(dets, match, strict=True):
            if m is not None:
                base = base * m[1] * touching(d, m[0], choice)
                by_row.setdefault(m[3], []).append(m[2])
        for offsets in by_row.values():  # sightings of one row share its map error
            z, n = np.stack(offsets), len(offsets)
            cov = (mech.localization_sigma_m**2 - map_sigma_m**2) * np.eye(n) + map_sigma_m**2
            base = base * np.exp(-0.5 * np.einsum("iq,ij,jq->q", z, np.linalg.inv(cov), z)) / math.sqrt(np.linalg.det(2.0 * math.pi * cov))
        pool = []
        for i, (d, m) in enumerate(zip(dets, match, strict=True)):
            if m is None:
                touch = np.array([touching(d, (k,), choice) for k in range(len(roads))])
                pool.append(near[i] * touch)
                base = base * uniform
        bound = base * math.prod(mech.fp_road_per_m2 + piece_rate.max() * g.sum(axis=1) for g in pool)
        jobs.append((float(bound.sum()), match, choice, base, bound, pool))
    jobs.sort(key=lambda job: -job[0])
    remaining = np.cumsum([job[0] for job in jobs][::-1])[::-1]

    ids: dict[tuple, float] = {}
    means: dict[tuple, np.ndarray] = {}
    missed = np.zeros((len(roads), 4))
    rows_p, total, left_out = np.zeros((len(roads), 4)), 0.0, 0.0
    for place, (_, match, choice, base, bound, pool) in enumerate(jobs):
        if total > 0.0 and remaining[place] < skip * total:
            left_out = remaining[place] / total
            break
        keep = np.flatnonzero(bound > 1e-7 * bound.max())
        at_x, by_state = np.zeros(len(keep)), np.zeros(len(combos))
        for chunk in np.array_split(np.arange(len(keep)), max(1, len(keep) * len(combos) // 2_000_000)):
            g = keep[chunk]
            w = base[g, None] * p_combo
            for k in range(len(roads)):
                covers = [m[4][k][g] for m in match if m is not None and k in m[4]]
                whole = covers[0] >= mech.whole_coverage * visible[g, k] if len(covers) == 1 else np.zeros(len(g), dtype=bool)
                n = len(covers) if not discs_by_share else min(len(covers), 1)
                like = np.where(whole[:, None], outcome[:, 0], outcome[:, 1] ** n) if covers else np.tile(outcome[:, 2], (len(g), 1))
                like = np.where(in_view[g, k, None], like * np.exp(-piece_rate), _TINY if covers else 1.0)
                w = w * like[:, combos[:, k]]
            for j in range(len(discs)):
                kind = next((c[1] for c in choice if c is not None and c[0] == j), 2)
                if discs_by_share:
                    part = share[g, j, None]
                    cut = {0: np.zeros((len(g), len(combos))), 1: part * (1.0 - shown[j][:, 2]), 2: 1.0 - part * (1.0 - shown[j][:, 2])}[kind]
                    w = w * np.where(part < 1.0 - 1e-9, cut, shown[j][:, kind])
                else:
                    w = w * (shown[j][:, kind] if kind != 2 else np.where(deep[g, j, None], shown[j][:, 2], 1.0))
            for ρ in pool:
                w = w * (mech.fp_road_per_m2 + ρ[g] @ piece_rate[combos].T)
            at_x[chunk] = w.sum(axis=1)
            by_state += w.sum(axis=0)
            for k in range(len(roads)):
                if not any(m is not None and k in m[4] for m in match):
                    missed[k] += np.bincount(combos[:, k], weights=w[in_view[g, k]].sum(axis=0), minlength=len(ROW_STATES))
        p = float(at_x.sum())
        key = (*(None if m is None else tuple(roads[k].segment_id for k in m[0]) for m in match), *(None if c is None else c[0] for c in choice))
        ids[key] = ids.get(key, 0.0) + p
        means[key] = means.get(key, np.zeros(3)) + at_x @ x[keep]
        for k in range(len(roads)):
            rows_p[k] += np.bincount(combos[:, k], weights=by_state, minlength=len(ROW_STATES))
        total += p
    best = max(ids, key=ids.get)
    return Exact(
        {key: p / total for key, p in sorted(ids.items(), key=lambda item: -item[1])}, means[best] / ids[best],
        {r.segment_id: rows_p[k] / total for k, r in enumerate(roads)}, left_out,
        {r.segment_id: missed[k] / total for k, r in enumerate(roads)},
    )  # fmt: skip
