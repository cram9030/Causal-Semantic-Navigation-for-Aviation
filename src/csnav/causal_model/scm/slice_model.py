"""One slice's evidence as a `CausalModel`: every variable, its mechanism, and what was observed.

The probabilities are those of `csnav.causal_model.config.Mechanisms`, and the
geometry that of `csnav.causal_model.slice_problem`, so this model and the
multi-hypothesis solver (`docs/phase3_n4_math.md`) describe the same world.
Which connections exist is up to the graph file (`GraphSpec`).

Three differences from that solver. An intersection cut by the frame edge can be
found in proportion to the share of its disc in view; that solver calls it in
view if it was matched and out of view if it was not. A row matched by two clean detections counts
once as a stretch. And a curved road is laid out once, at the predicted
position, instead of again at the corrected one.

Frame: slice ENU, meters. A position is a state error ``delta`` of
`csnav.causal_model.localization`: ``(east m, north m, height fraction)``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Hashable, Iterator
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, norm

from csnav.causal_model.config import (
    JUNCTION_OUTCOMES,
    LEG_CHOICES,
    OCCLUSION_STATES,
    OUTCOMES,
    ROW_STATES,
    Mechanisms,
    SolverConfig,
)
from csnav.causal_model.hypothesis_score import PositionGrid
from csnav.causal_model.hypothesis_search import EDGE_M, road_options
from csnav.causal_model.localization import Measurement
from csnav.causal_model.scm.model import CausalModel, GraphSpec, Node, build
from csnav.causal_model.slice_problem import FLOOR, PART, Match, SliceProblem
from csnav.causal_model.streets import StreetBelief
from csnav.scene_graph.slice_builder import SliceEvidence

#: States of an observed piece of evidence: it was made, or not.
OBSERVED = ("observed", "other")
#: A piece this much less likely than clutter everywhere is not considered.
_PIECE_FLOOR = 1e-6
#: The kinds of node, and the kinds of cause each one's mechanism can use. A graph file chooses among these.
CAUSES: dict[str, tuple[str, ...]] = {
    "position": (), "street_state": (), "row_state": ("street_state",), "disc_state": ("row_state",),
    "row_seen": ("position", "row_state"), "disc_seen": ("position", "disc_state"),
    "road_identity": (), "disc_identity": (),
    "road_measured": ("position", "road_identity"), "disc_measured": ("position", "disc_identity"),
    "row_pieces": ("position", "row_state"), "piece_of": ("row_state", "road_identity"),
    "touching": ("road_identity", "disc_identity"), "overlap": ("road_identity",),
    "row_count": ("road_identity", "row_count"), "row_agrees": ("position", "row_count", "row_seen"),
    "disc_count": ("disc_identity", "disc_count"), "disc_agrees": ("disc_count", "disc_seen"),
}  # fmt: skip
NO_MATCH, FALSE, SEVERAL = None, "false", "several"


@dataclass(frozen=True)
class GridSettings:
    """The positions the model distinguishes: meters apart, height steps as a fraction, and the reach in standard deviations."""

    step_m: float = 2.0
    height_step: float = 0.01
    reach: float = 3.4

    def positions(self, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(nodes (Q, 3), P (Q,))`` over a zero-mean Gaussian of covariance ``cov``."""
        axes = []
        for var, step in zip(np.diag(cov), (self.step_m, self.step_m, self.height_step), strict=True):
            half = int(self.reach * math.sqrt(var) / step)
            axes.append(np.arange(-half, half + 1) * step)
        nodes = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
        flat = np.array([len(a) == 1 for a in axes])  # an axis known better than a step has one place on it
        keep = np.flatnonzero(~flat)
        p = np.exp(-0.5 * np.einsum("qi,ij,qj->q", nodes[:, keep], np.linalg.inv(cov[np.ix_(keep, keep)]), nodes[:, keep]))
        return nodes, p / p.sum()


@dataclass(frozen=True)
class SliceModel:
    """A slice's causal model, its ``evidence`` (variable -> observed state), and the names of its variables.

    ``roads`` and ``discs``: detection id -> the variable holding what it was matched to. ``positions`` ``(Q, 3)``.
    """

    model: CausalModel
    evidence: dict[str, Hashable]
    roads: dict[int, str]
    discs: dict[int, str]
    positions: np.ndarray

    def position(self, east_m: float, north_m: float, height: float = 0.0) -> Hashable:
        """The state of ``position`` nearest to a state error."""
        place = np.abs(self.positions - [east_m, north_m, height]) @ np.array([1.0, 1.0, 100.0])
        return self.model.nodes["position"].states[int(place.argmin())]


def _evidence(name: str, kind: str, parents: tuple[str, ...], weight: np.ndarray) -> Node:
    """An observed variable whose probability is proportional to ``weight``."""
    top = float(weight.max(initial=0.0))
    p = weight / top if top > 0.0 else np.zeros_like(weight)
    return Node(name, kind, OBSERVED, parents, np.stack([p, 1.0 - p], axis=-1))


def _density(ms: tuple[Measurement, ...], nodes: np.ndarray) -> np.ndarray:
    """``(Q,)``: density of the measurements if the state error is each of ``nodes``."""
    log_p = np.zeros(len(nodes))
    for m in ms:
        nu = m.z[:, None] - m.H @ nodes.T
        log_p -= 0.5 * (np.sum(nu * np.linalg.solve(m.R, nu), axis=0) + np.linalg.slogdet(2.0 * math.pi * m.R)[1])
    return np.exp(log_p)


class _Builder:
    def __init__(self, p: SliceProblem, grid: GridSettings, one_street: bool) -> None:
        self.p, self.one_street = p, one_street
        self.nodes, self.prior = grid.positions(p.prior.cov)
        self.grid = PositionGrid(p, self.nodes, self.prior)
        self.options, self.fits = road_options(p)
        #: Per road detection, the rows it could be a piece of, and everything it could be.
        self.sources = [self._sources(i) for i in range(len(p.dets))]
        self.identities = [(*o, *(("piece", p.row_ids[k]) for k in s), FALSE) for o, s in zip(self.options, self.sources, strict=True)]
        self.disc_options = [self._disc_options(q) for q in range(len(p.obs_junctions))]

    def nodes_of_slice(self) -> Iterator[Node]:
        places = tuple(tuple(map(float, n)) for n in np.round(self.nodes, 6))
        yield Node("position", "position", places, (), self.prior)
        yield from self._rows()
        yield from self._discs()
        yield from self._road_detections()
        yield from self._disc_detections()
        yield from self._agreement()

    # The world, and what would be seen of it

    def _rows(self) -> Iterator[Node]:
        p, known = self.p, self.p.streets
        street_of = {r: "all rows" if self.one_street else known.street_of[r] for r in p.row_ids}
        for g in dict.fromkeys(street_of.values()):
            rates = np.mean([known.streets[s] for s in known.streets], axis=0) if self.one_street else known.streets[g]
            yield Node(f"street {g}", "street_state", ROW_STATES, (), np.asarray(rates, dtype=float))
        for k, r in enumerate(p.row_ids):
            yield Node(f"state of {r}", "row_state", ROW_STATES, (f"street {street_of[r]}",), np.asarray(known.rows[r], dtype=float))
            seen = np.where(self.grid.seen[:, k, None, None], [*p.outcomes[:-1], (0.0, 0.0, 1.0)], [0.0, 0.0, 1.0])
            yield Node(f"{r} seen", "row_seen", OUTCOMES, ("position", f"state of {r}"), seen)
            yield _evidence(f"pieces of {r}", "row_pieces", ("position", f"state of {r}"),
                            np.where(self.grid.seen[:, k, None], np.exp(-p.rates), 1.0))  # fmt: skip

    def _discs(self) -> Iterator[Node]:
        p, table = self.p, self.p.mech.junction_table()
        for j, rows in enumerate(p.junction_rows):
            base, gain = p.junction_state[j]
            state = np.array(base)
            for axis in range(len(rows)):  # a mixture over which row it is covered like
                state = state + gain.reshape(*(len(ROW_STATES) if a == axis else 1 for a in range(len(rows))), -1)
            state = np.broadcast_to(state, (*(len(ROW_STATES),) * len(rows), len(OCCLUSION_STATES)))
            yield Node(f"state of disc {j}", "disc_state", OCCLUSION_STATES, tuple(f"state of {p.row_ids[k]}" for k in rows), state)
            share = self._disc_share(j)[:, None]
            found = share * (1.0 - table[:, JUNCTION_OUTCOMES.index("none")])  # (Q, states); cut by the frame edge: seen in part at most
            cut = np.stack([np.zeros_like(found), found, 1.0 - found], axis=-1)
            seen = np.where(share[..., None] < 1.0, cut, table)
            yield Node(f"disc {j} seen", "disc_seen", JUNCTION_OUTCOMES, ("position", f"state of disc {j}"), seen)

    def _disc_share(self, j: int) -> np.ndarray:
        """``(Q,)``: share of intersection ``j``'s disc inside the frame, if one straight edge cuts it."""
        disc = self.p.junctions[j]
        if not disc.radius_m > 0.0:
            raise ValueError(f"intersection {j} has no radius: how much of it is in view is unknown")
        x = np.clip(self.p.junction_depth(self.nodes)[:, j] / disc.radius_m, -1.0, 1.0)  # center to edge, in radii
        return 1.0 - (np.arccos(x) - x * np.sqrt(1.0 - x**2)) / math.pi

    # The detections

    def _road_detections(self) -> Iterator[Node]:
        p = self.p
        for i, det in enumerate(p.dets):
            near = self.grid.near(i) if p.roads else np.zeros((len(self.nodes), 0))
            sources, states, uniform = self.sources[i], self.identities[i], math.exp(p.log_uniform)
            weight = [self._match_density(m) for m in self.options[i]]
            weight += [uniform * near[:, k] for k in sources] + [np.full(len(self.nodes), uniform * p.mech.fp_road_per_m2)]
            name = f"road {det.instance_id}"
            yield Node(f"{name} is", "road_identity", states, (), np.full(len(states), 1.0 / len(states)))
            yield _evidence(f"{name} measured", "road_measured", ("position", f"{name} is"), np.stack(weight, axis=1))
            for k in sources:
                is_piece = np.array([s == ("piece", p.row_ids[k]) for s in states])
                yield _evidence(f"{name} a piece of {p.row_ids[k]}", "piece_of", (f"state of {p.row_ids[k]}", f"{name} is"),
                                np.where(is_piece, p.rates[:, None], 1.0))  # fmt: skip
        for (a, one), (b, two) in itertools.combinations(enumerate(p.dets), 2):
            clash = np.array([[self._overlap(m, n) for n in self.options[b]] for m in self.options[a]], dtype=bool)
            if clash.any():
                sizes = [len(self.identities[i]) for i in (a, b)]
                weight = np.ones(sizes)
                weight[: clash.shape[0], : clash.shape[1]] = ~clash
                yield _evidence(f"roads {one.instance_id} and {two.instance_id} apart", "overlap",
                                (f"road {one.instance_id} is", f"road {two.instance_id} is"), weight)  # fmt: skip

    def _sources(self, i: int) -> list[int]:
        if not self.p.roads:
            return []
        rate = self.grid.near(i).max(axis=0) * self.p.rates.max()
        return np.flatnonzero(rate > _PIECE_FLOOR * self.p.mech.fp_road_per_m2).tolist()

    def _overlap(self, m: Match, n: Match) -> bool:
        if m.run != n.run:
            return False
        (a, b), (c, d) = self.fits[m.det, m.run].span, self.fits[n.det, n.run].span
        return min(b, d) - max(a, c) > self.p.mech.end_tolerance_m

    def _match_density(self, m: Match) -> np.ndarray:
        """``(Q,)``: density of detection ``m.det`` being measured as it was if it shows the rows of ``m``."""
        p, fit = self.p, self.fits[m.det, m.run]
        slide, (low, high) = fit.shift(self.nodes), p.window(m, fit)
        there = np.maximum(norm.cdf((high - slide) / EDGE_M) - norm.cdf((low - slide) / EDGE_M), FLOOR)
        room = np.maximum(self.grid.visible[:, list(self._rows_of(m))].sum(axis=1), p.dets[m.det].length_m)
        return _density(fit.measurements, self.nodes) * math.exp(fit.log_fixed) * there / room

    def _rows_of(self, m: Match) -> tuple[int, ...]:
        return self.p.runs[m.run].rows[m.first : m.last + 1]

    def _disc_options(self, q: int) -> list[tuple[int, int]]:
        """``(junction, seen whole or in part)`` the disc detection ``q`` could be, gated against the prediction."""
        p, out = self.p, []
        for j in range(len(p.junctions)):
            m = p.junction_fit(q, j, PART)
            if float(m.z @ np.linalg.solve(m.H @ p.prior.cov @ m.H.T + m.R, m.z)) <= chi2.ppf(p.config.gate_probability, 2):
                out += [(j, x) for x in p.seen_as(q)]
        return out

    def _disc_detections(self) -> Iterator[Node]:
        p = self.p
        for q, disc in enumerate(p.obs_junctions):
            options, name = self.disc_options[q], f"disc detection {disc.instance_id}"
            states = (*options, FALSE)
            weight = [_density((p.junction_fit(q, j, x),), self.nodes) * math.exp(p.log_legs(q, j)) for j, x in options]
            weight.append(np.full(len(self.nodes), p.mech.fp_junction_per_m2 / LEG_CHOICES))
            yield Node(f"{name} is", "disc_identity", states, (), np.full(len(states), 1.0 / len(states)))
            yield _evidence(f"{name} measured", "disc_measured", ("position", f"{name} is"), np.stack(weight, axis=1))
            for i, det in enumerate(p.dets):
                if disc.instance_id in det.intersection_ids:
                    fits = np.ones((len(self.identities[i]), len(states)))
                    for a, s in enumerate(self.identities[i]):
                        rows = self._rows_of(s) if isinstance(s, Match) else () if s == FALSE else (p.row_ids.index(s[1]),)
                        for b, (j, _) in enumerate(options if rows else ()):
                            fits[a, b] = math.exp(p.log_topology(det, rows, ((q, j),)))
                    yield _evidence(f"road {det.instance_id} touches {name}", "touching", (f"road {det.instance_id} is", f"{name} is"), fits)

    # What was seen of a landmark is what its detections show

    def _agreement(self) -> Iterator[Node]:
        p = self.p
        for k, r in enumerate(p.row_ids):
            shows = {i: [m for m in self.options[i] if k in self._rows_of(m)] for i in range(len(p.dets))}
            links = [(f"road {p.dets[i].instance_id} is", self.identities[i], ms) for i, ms in shows.items() if ms]
            last, states = None, (NO_MATCH,)
            for name, options, ms in links:
                node = self._count(f"{r} after {name.removesuffix(' is')}", "row_count", name, options, {m: m for m in ms}, last, states)
                last, states = node.name, node.states
                yield node
            agrees = np.zeros((len(self.nodes), len(states), len(OUTCOMES)))
            for c, state in enumerate(states):
                whole = self._whole(state, k) if isinstance(state, Match) else np.zeros(len(self.nodes), dtype=bool)
                place = OUTCOMES.index("none") if state is NO_MATCH else np.where(whole, OUTCOMES.index("whole"), OUTCOMES.index("stretch"))
                agrees[np.arange(len(self.nodes)), c, place] = 1.0
            if last is None:
                yield _evidence(f"{r} agrees", "row_agrees", ("position", f"{r} seen"), agrees[:, 0])
            else:
                yield _evidence(f"{r} agrees", "row_agrees", ("position", last, f"{r} seen"), agrees)
        for j in range(len(p.junctions)):
            last, states = None, (NO_MATCH,)
            for q, disc in enumerate(p.obs_junctions):
                options = self.disc_options[q]
                found = {o: o[1] for o in options if o[0] == j}
                if found:
                    name = f"disc detection {disc.instance_id}"
                    node = self._count(f"disc {j} after {name}", "disc_count", f"{name} is", (*options, FALSE), found, last, states)
                    last, states = node.name, node.states
                    yield node
            agrees = np.zeros((len(states), len(JUNCTION_OUTCOMES)))
            for c, state in enumerate(states):
                if state != SEVERAL:  # one intersection is shown once
                    agrees[c, JUNCTION_OUTCOMES.index("none") if state is NO_MATCH else state] = 1.0
            parents = (f"disc {j} seen",) if last is None else (last, f"disc {j} seen")
            yield _evidence(f"disc {j} agrees", "disc_agrees", parents, agrees[0] if last is None else agrees)

    def _whole(self, m: Match, k: int) -> np.ndarray:
        """``(Q,)``: whether match ``m`` covers enough of row ``k`` to have seen it whole."""
        fit, run = self.fits[m.det, m.run], self.p.runs[m.run]
        a, b = run.edges[run.rows.index(k)]
        slide = fit.shift(self.nodes)
        covered = np.clip(np.minimum(b, fit.span[1] + slide) - np.maximum(a, fit.span[0] + slide), 0.0, None)
        return covered >= self.p.mech.whole_coverage * np.maximum(self.grid.visible[:, k], 1e-9)

    @staticmethod
    def _count(name: str, kind: str, identity: str, options: tuple, shown: dict, last: str | None, before: tuple) -> Node:
        """What the detections up to this one show of a landmark: nothing, one of them, or several."""
        states = tuple(dict.fromkeys((*before, *shown.values(), *((SEVERAL,) if last is not None else ()))))
        table = np.zeros((len(before), len(options), len(states)))
        for a, old in enumerate(before):
            for b, option in enumerate(options):
                new = old if option not in shown else shown[option] if old is NO_MATCH else SEVERAL
                table[a, b, states.index(new)] = 1.0
        return Node(name, kind, states, (identity,), table[0]) if last is None else Node(name, kind, states, (last, identity), table)


def slice_model(
    evidence: SliceEvidence, mechanisms: Mechanisms, config: SolverConfig, spec: GraphSpec,
    grid: GridSettings = GridSettings(), streets: StreetBelief | None = None,
) -> SliceModel:  # fmt: skip
    """The causal model of one slice under the graph ``spec``. ``streets``: as for `csnav.causal_model.association.solve_slice`."""
    streets = streets or StreetBelief.before_frame(evidence.candidates.roads, mechanisms)
    p = SliceProblem(evidence, mechanisms, config, streets)
    b = _Builder(p, grid, spec.one_street)
    model = build(b.nodes_of_slice(), spec, CAUSES)
    observed = {n.name: OBSERVED[0] for n in model.nodes.values() if n.states == OBSERVED}
    roads, discs = {}, {}
    for i, det in enumerate(p.dets):  # matched to these rows, or to none
        if b.options[i]:
            name = f"road {det.instance_id}"
            shown = [tuple(p.row_ids[k] for k in b._rows_of(s)) if isinstance(s, Match) else NO_MATCH for s in b.identities[i]]
            roads[det.instance_id] = f"rows of {name}"
            _answer(model, f"rows of {name}", f"{name} is", shown)
    for q, disc in enumerate(p.obs_junctions):
        if b.disc_options[q]:
            name = f"disc detection {disc.instance_id}"
            discs[disc.instance_id] = f"landmark of {name}"
            _answer(model, f"landmark of {name}", f"{name} is", [*(j for j, _ in b.disc_options[q]), NO_MATCH])
    return SliceModel(model, observed, roads, discs, b.nodes)


def _answer(model: CausalModel, name: str, parent: str, shown: list[Hashable]) -> None:
    """A variable that names what each state of ``parent`` stands for, so that it can be asked for."""
    states = tuple(dict.fromkeys(shown))
    model.add(Node(name, "answer", states, (parent,), np.eye(len(states))[[states.index(s) for s in shown]]))
