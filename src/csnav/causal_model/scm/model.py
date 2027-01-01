"""A causal model with discrete variables: a graph, and on every node the mechanism that sets it from its parents.

`CausalModel` is the one definition. The engines (`csnav.causal_model.scm.engines`)
solve it and hold no causal knowledge of their own, so an edge that is not in the
graph cannot influence an answer. `GraphSpec` is a graph read from a file:
it says which kinds of node cause which, and so which edges a model gets.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import networkx as nx
import numpy as np
import yaml

#: Steps of a mechanism's cumulative probabilities closer than this are the same step.
_SAME = 1e-12
#: The kinds of node that `GraphSpec.map_sigma_m` gives a size.
MAP_ERRORS = ("row_map_error", "disc_map_error")
#: States of an observed piece of evidence: it was made, or not.
OBSERVED = ("observed", "other")


@dataclass(frozen=True)
class GraphSpec:
    """Which kinds of node exist and which cause which.

    ``edges`` are ``(cause kind, effect kind)``. A file gives every edge, or
    ``extends`` another file in its directory and lists ``remove_nodes`` and
    ``remove_edges``. ``one_street`` puts all rows on one street. ``map_sigma_m``
    is the standard deviation (meters) of each of `MAP_ERRORS`: across the road for a row, per
    axis for an intersection; a file that ``extends`` another may give only one. ``removed`` are the nodes and edges left out on purpose.
    """

    name: str
    nodes: frozenset[str]
    edges: frozenset[tuple[str, str]]
    map_sigma_m: Mapping[str, float]
    one_street: bool = False
    removed: frozenset[str | tuple[str, str]] = frozenset()

    @classmethod
    def load(cls, path: str | Path) -> GraphSpec:
        """Reads a YAML graph file. Raises ``ValueError`` for unknown keys, nodes or edges, and for a cycle."""
        path = Path(path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        keys = {"extends", "remove_nodes", "remove_edges", "one_street", "map_sigma_m"} if "extends" in raw else {"nodes", "edges", "map_sigma_m"}
        if unknown := set(raw) - keys:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        if "extends" not in raw:
            nodes, edges = frozenset(raw["nodes"]), frozenset(map(tuple, raw["edges"]))
            spec = cls(path.stem, nodes, edges, dict(raw["map_sigma_m"]))
        else:
            base = cls.load(path.with_name(f"{raw['extends']}.yaml"))
            gone, cut = set(raw.get("remove_nodes", ())), set(map(tuple, raw.get("remove_edges", ())))
            if absent := (gone - base.nodes) | (cut - base.edges):
                raise ValueError(f"{path}: cannot remove what {base.name} does not have: {sorted(map(str, absent))}")
            edges = frozenset(e for e in base.edges - cut if not gone & set(e))
            spec = cls(path.stem, base.nodes - gone, edges, {**base.map_sigma_m, **raw.get("map_sigma_m", {})}, raw.get("one_street", base.one_street),
                       base.removed | gone | (base.edges - edges))  # fmt: skip
        if set(spec.map_sigma_m) != set(MAP_ERRORS) or not all(s > 0.0 for s in spec.map_sigma_m.values()):
            raise ValueError(f"{path}: map_sigma_m must give {MAP_ERRORS}, each > 0 meters, got {spec.map_sigma_m}")
        if stray := {n for e in spec.edges for n in e} - spec.nodes:
            raise ValueError(f"{path}: edges between unknown nodes {sorted(stray)}")
        if not nx.is_directed_acyclic_graph(nx.DiGraph([e for e in spec.edges if e[0] != e[1]])):  # a count follows on from the last one
            raise ValueError(f"{path}: the graph has a cycle")
        return spec


@dataclass(frozen=True)
class Node:
    """One variable. ``table`` is P(state | parents): one axis per parent, in the order of ``parents``, then the states.

    ``noise`` is the kind of its noise input, ``None`` if its parents decide it. The table has the noise
    summed out; `CausalModel.with_noise` makes it a variable.
    """

    name: str
    kind: str
    states: tuple[Hashable, ...]
    parents: tuple[str, ...]
    table: np.ndarray = field(repr=False)
    noise: str | None = None


class CausalModel:
    """Variables and their mechanisms. Parents must be added before their children, so there is never a cycle."""

    def __init__(self, nodes: Iterable[Node] = ()) -> None:
        self.nodes: dict[str, Node] = {}
        for n in nodes:
            self.add(n)

    def add(self, node: Node) -> None:
        """Adds a variable. Raises ``ValueError`` unless its table fits its parents and sums to 1."""
        if node.name in self.nodes:
            raise ValueError(f"{node.name} is already in the model")
        if missing := [p for p in node.parents if p not in self.nodes]:
            raise ValueError(f"{node.name}: its parents {missing} are not in the model")
        shape = (*(len(self.nodes[p].states) for p in node.parents), len(node.states))
        if node.table.shape != shape:
            raise ValueError(f"{node.name}: table {node.table.shape}, expected {shape}")
        if node.table.min() < 0.0 or not np.allclose(node.table.sum(axis=-1), 1.0):
            raise ValueError(f"{node.name}: its probabilities do not sum to 1")
        self.nodes[node.name] = node

    @property
    def graph(self) -> nx.DiGraph:
        """The graph that is solved, noise inputs included, for drawing. Node attributes: ``kind``."""
        g = nx.DiGraph()
        g.add_nodes_from((n.name, {"kind": n.kind}) for n in self.nodes.values())
        g.add_edges_from((p, n.name) for n in self.nodes.values() for p in n.parents)
        for n in self.nodes.values():
            if n.noise is not None:
                g.add_node(noise_name(n.name), kind=n.noise)
                g.add_edge(noise_name(n.name), n.name)
        return g

    def with_noise(self, names: Iterable[str]) -> CausalModel:
        """The same model with the noise inputs of ``names`` as variables of their own, called `noise_name`.

        Each of ``names`` is then a function of its parents and its noise (`noise_form`).
        """
        names, out = set(names), CausalModel()
        for n in self.nodes.values():
            if n.name in names:
                p, f = noise_form(n)
                out.add(Node(noise_name(n.name), n.noise or "noise", tuple(range(len(p))), (), p))
                out.add(Node(n.name, n.kind, n.states, (*n.parents, noise_name(n.name)), np.eye(len(n.states))[f]))
            else:
                out.add(n)
        return out

    @property
    def cells(self) -> int:
        """Numbers in all tables together."""
        return sum(n.table.size for n in self.nodes.values())

    def index(self, name: str, state: Hashable) -> int:
        """Place of ``state`` among the states of ``name``."""
        try:
            return self.nodes[name].states.index(state)
        except KeyError:
            raise ValueError(f"no variable {name!r} in the model") from None
        except ValueError:
            raise ValueError(f"{name} has no state {state!r}") from None

    def marginal(self, name: str) -> np.ndarray:
        """P(state) of a variable before any evidence, taking its parents as independent of each other."""
        node = self.nodes[name]
        out = node.table
        for p in node.parents:
            out = np.tensordot(self.marginal(p), out, axes=(0, 0))
        return out

    def relevant(self, names: Iterable[str], do: Iterable[str] = ()) -> CausalModel:
        """The part that can matter to ``names``: they and their causes, looking no further back than the ``do`` nodes."""
        keep, todo, cut = set(), list(names), set(do)
        while todo:
            n = todo.pop()
            if n not in keep:
                keep.add(n)
                todo += () if n in cut else self.nodes[n].parents
        out = CausalModel()
        for n in self.nodes.values():
            if n.name in keep:
                forced = n.name in cut and not set(n.parents) <= keep
                out.add(replace(n, parents=(), table=self.marginal(n.name)) if forced else n)
        return out

    def condensed(self, evidence: Mapping[str, int], keep: Iterable[str]) -> tuple[CausalModel, dict[str, int]]:
        """The same model and evidence in fewer tables: exact, and much faster to solve.

        Observed effects that say something about the same variables become one, and a root
        variable that only observed effects depend on (a map error) is summed out of them, unless that
        needs a larger table than the ones it replaces. Variables in ``keep`` stay as they are.
        """
        keep = set(keep)
        children: dict[str, set[str]] = {n: set() for n in self.nodes}
        for n in self.nodes.values():
            for q in n.parents:
                children[q].add(n.name)
        leaves = [n for n in evidence if not children[n] and n not in keep and self.nodes[n].parents]
        factors = [(self.nodes[n].parents, self.nodes[n].table[..., evidence[n]]) for n in leaves]
        gone = set(leaves)
        size = {n.name: len(n.states) for n in self.nodes.values()}
        for v in self.nodes.values():
            if v.parents or v.name in keep or v.name in evidence or not children[v.name] or not children[v.name] <= set(leaves):
                continue
            having = [f for f in factors if v.name in f[0]]
            over = tuple(dict.fromkeys(q for names, _ in having for q in names if q != v.name))
            if not over or math.prod(size[q] for q in over) > sum(t.size for _, t in having):
                continue
            place = {q: i for i, q in enumerate((*over, v.name))}
            operands = [x for names, t in having for x in (t, [place[q] for q in names])]
            total = np.einsum(*operands, v.table, [place[v.name]], list(range(len(over))), optimize="greedy")
            factors = [f for f in factors if v.name not in f[0]] + [(over, total)]
            gone.add(v.name)
        merged: list[tuple[tuple[str, ...], np.ndarray]] = []
        for names, table in sorted(factors, key=lambda f: -len(f[0])):
            # Into the largest: the one with the position, where it lets `without_negligible` rule out the most.
            into = max((i for i, (wide, _) in enumerate(merged) if set(names) <= set(wide)), key=lambda i: merged[i][1].size, default=None)
            if into is None:
                merged.append((names, table))
                continue
            wide, t = merged[into]
            order = sorted(range(len(names)), key=lambda a: wide.index(names[a]))
            merged[into] = (wide, t * table.transpose(order).reshape([size[q] if q in names else 1 for q in wide]))
        out = CausalModel(n for n in self.nodes.values() if n.name not in gone)
        seen = {n: s for n, s in evidence.items() if n not in gone}
        for i, (names, table) in enumerate(merged):
            if not table.max() > 0.0:
                raise ValueError("the evidence is impossible under this model")
            p = table / table.max()
            out.add(Node(f"evidence {i}", "evidence", OBSERVED, names, np.stack([p, 1.0 - p], axis=-1)))
            seen[f"evidence {i}"] = 0
        return out, seen

    def without_negligible(self, evidence: Mapping[str, int], keep: Iterable[str], share: float) -> tuple[CausalModel, dict[str, np.ndarray]]:
        """Leaves out states of root variables that ``evidence`` all but rules out, such as most positions.

        For each state, its probability times the most that every observed
        effect could have had bounds its weight. The states with the smallest
        bounds, together at most ``share`` of the sum of all, go. Variables in ``keep``
        stay whole. Returns the smaller model and, per variable, the places of the states that stayed.
        """
        stay: dict[str, np.ndarray] = {}
        for v in self.nodes.values():
            if v.parents or v.name in keep or v.name in evidence:
                continue
            with np.errstate(divide="ignore"):
                bound = np.log(v.table)
                for n in self.nodes.values():
                    if n.name in evidence and v.name in n.parents:
                        at = np.moveaxis(n.table[..., evidence[n.name]], n.parents.index(v.name), 0)
                        bound = bound + np.log(at.reshape(len(v.states), -1).max(axis=1))
            if not np.isfinite(bound.max()):
                raise ValueError("the evidence is impossible under this model")
            p = np.exp(bound - bound.max())
            order = np.argsort(p)
            gone = order[np.cumsum(p[order]) <= share * p.sum()]
            if len(gone):
                stay[v.name] = np.setdiff1d(np.arange(len(p)), gone)
        return self.restricted(stay), stay

    def restricted(self, stay: Mapping[str, np.ndarray]) -> CausalModel:
        """The model if root variables can only be in the states at the places ``stay``."""
        out = CausalModel()
        for n in self.nodes.values():
            table, states = n.table, n.states
            for axis, p in enumerate(n.parents):
                if p in stay:
                    table = np.take(table, stay[p], axis=axis)
            if n.name in stay:
                table = table[stay[n.name]] / table[stay[n.name]].sum()
                states = tuple(states[i] for i in stay[n.name])
            out.add(replace(n, states=states, table=table))
        return out

    def with_joint(self, names: Sequence[str]) -> tuple[CausalModel, str]:
        """Adds a variable whose state is the combination of states of ``names``, to ask for their joint probability."""
        sizes = [len(self.nodes[n].states) for n in names]
        states = tuple(itertools.product(*(self.nodes[n].states for n in names)))
        out, name = CausalModel(self.nodes.values()), "joint of " + ", ".join(names)
        out.add(Node(name, "answer", states, tuple(names), np.eye(len(states)).reshape(*sizes, len(states))))
        return out, name

    def sample(self, rng: np.random.Generator, do: Mapping[str, Hashable] | None = None) -> dict[str, Hashable]:
        """One world drawn from the model, causes first. ``do`` sets variables regardless of their causes."""
        at = {n: self.index(n, s) for n, s in (do or {}).items()}
        for n in self.nodes.values():
            if n.name not in at:
                at[n.name] = int(rng.choice(len(n.states), p=n.table[tuple(at[p] for p in n.parents)]))
        return {n: self.nodes[n].states[i] for n, i in at.items()}


def noise_name(name: str) -> str:
    """What the noise input of variable ``name`` is called."""
    return f"noise of {name}"


def noise_form(node: Node) -> tuple[np.ndarray, np.ndarray]:
    """The mechanism as ``state = f(parents, noise)``: P(noise value), and ``f`` as a table of state indices.

    A probability table does not say which noise makes which state, and a
    counterfactual depends on it. **Assumed here:** one uniform noise per
    variable picks the state from the cumulative probabilities in the order of
    ``states``, so nearby noise gives nearby states (a road that was seen although
    partly covered would also have been seen had it been clear).
    """
    upper = np.cumsum(node.table, axis=-1)[..., :-1]
    steps = np.unique(np.concatenate([[0.0], np.clip(upper, 0.0, 1.0).ravel(), [1.0]]))
    steps = steps[np.concatenate([[True], np.diff(steps) > _SAME])]
    middle = (steps[1:] + steps[:-1]) / 2.0
    return np.diff(steps) / np.diff(steps).sum(), (middle[:, None] > upper[..., None, :]).sum(axis=-1)


def build(nodes: Iterable[Node], spec: GraphSpec, causes: Mapping[str, tuple[str, ...]]) -> CausalModel:
    """The model of ``nodes`` with only the nodes and edges that ``spec`` has.

    A mechanism whose parent is not a cause in ``spec`` is averaged over that
    parent's probability before any evidence. The variable then behaves the same
    on average, and only the connection is gone. ``causes`` gives, for every kind
    of node there can be, the kinds its mechanism can use.
    Raises ``ValueError`` if ``spec`` has a kind of edge that no mechanism can
    use, or lacks a node or edge without having removed it. Also if a variable is left to
    chance without a noise input in ``spec``: every assumption about chance is in the graph.
    ``causes`` tells noise kinds by their name, which ends in ``_noise``; a mechanism has at most one.
    """
    full = CausalModel(nodes)
    kind = {n.name: n.kind for n in full.nodes.values()}
    usable = {(cause, effect) for effect, by in causes.items() for cause in by}
    if undeclared := {(kind[p], n.kind) for n in full.nodes.values() for p in n.parents} - usable:
        raise ValueError(f"mechanisms use causes that are not declared: {sorted(undeclared)}")
    if useless := spec.edges - usable:
        raise ValueError(f"graph {spec.name}: no mechanism uses these causes: {sorted(useless)}")
    if unnamed := ((set(causes) - spec.nodes) | (usable - spec.edges)) - spec.removed:
        raise ValueError(f"graph {spec.name}: {sorted(map(str, unnamed))} missing, and not removed on purpose")
    out = CausalModel()
    for n in full.nodes.values():
        if n.kind not in spec.nodes:
            continue
        table, kept = n.table, []
        for p in n.parents:
            if (kind[p], n.kind) in spec.edges:
                kept.append(p)
            else:
                table = np.tensordot(table, full.marginal(p), axes=(len(kept), 0))
        noise = next((c for c in causes[n.kind] if c.endswith("_noise") and (c, n.kind) in spec.edges), None)
        if noise is None and np.any((table > _SAME) & (table < 1.0 - _SAME)):
            raise ValueError(f"graph {spec.name}: {n.kind} depends on chance but has no noise input")
        out.add(Node(n.name, n.kind, n.states, tuple(kept), table, noise))
    return out
