"""The slice solvers behind one interface, so that an experiment can choose one.

All of them localize: which CSJ rows the detections show, where the aircraft
is, and how occluded each row is. Only the causal solvers can also be asked what
would happen if something were different (`SliceSolver.questions`).

* ``multi_hypothesis``: `csnav.causal_model.association.solve_slice`. It uses
  the same probabilities, without the graph.
* ``chirho``, ``bnlearn``: the causal model of `csnav.causal_model.scm`, under any graph file.

Frame: slice ENU, meters. A state is ``delta`` of `csnav.causal_model.localization`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from csnav.causal_model.association import solve_slice
from csnav.causal_model.config import ROW_STATES, Mechanisms, SolverConfig
from csnav.causal_model.scm.engines import ENGINES, States
from csnav.causal_model.scm.model import GraphSpec
from csnav.causal_model.scm.slice_model import GridSettings, SliceModel, slice_model
from csnav.causal_model.streets import StreetBelief
from csnav.scene_graph.slice_builder import SliceEvidence

LOCALIZE, INTERVENE, COUNTERFACTUAL = "localize", "intervene", "counterfactual"
MULTI_HYPOTHESIS = "multi_hypothesis"
#: The names `make_solver` takes.
SOLVERS = (MULTI_HYPOTHESIS, *ENGINES)


class UnsupportedQuestion(ValueError):
    """The solver has no way to answer this kind of question."""


@dataclass(frozen=True)
class Localization:
    """What every solver answers about a slice.

    ``detections`` are the ids behind the entries of ``ids``' keys, roads first.
    ``ids``: what each of them shows -> probability, most probable first. An
    entry is the CSJ rows of a road, the index of an intersection, or ``None``
    for a piece or a false detection. ``mean`` ``(3,)`` and ``cov`` are the
    state given the most probable set. ``rows``: CSJ row -> P(state), `ROW_STATES` order.
    """

    detections: tuple[int, ...]
    ids: dict[tuple[Hashable, ...], float]
    mean: np.ndarray
    cov: np.ndarray
    rows: dict[str, np.ndarray]


class SliceSolver(ABC):
    """Solves slices under fixed settings."""

    name: str
    #: The kinds of question it can answer.
    questions: frozenset[str]

    @abstractmethod
    def localize(self, evidence: SliceEvidence, streets: StreetBelief | None = None) -> Localization:
        """The slice as it was observed. ``streets``: what was known of them before (`solve_slice`)."""

    def model(self, evidence: SliceEvidence, streets: StreetBelief | None = None) -> SliceModel:
        """The slice's causal model, whose variables the questions are about."""
        raise UnsupportedQuestion(f"{self.name} only localizes: it has no causal model to question")

    def query(self, model: SliceModel, of: str | Sequence[str], evidence: States | None = None, do: States | None = None) -> dict[Hashable, float]:
        """``P(of | do(do), evidence)`` (`csnav.causal_model.scm.engines.CausalEngine.query`)."""
        raise UnsupportedQuestion(f"{self.name} only localizes: it cannot answer what happens under do(...)")

    def counterfactual(self, model: SliceModel, of: str, do: States, evidence: States | None = None) -> dict[Hashable, float]:
        """What ``of`` would have been under ``do`` in this very slice (``evidence`` besides its own, if any)."""
        raise UnsupportedQuestion(f"{self.name} only localizes: it cannot answer counterfactuals")


class MultiHypothesisSolver(SliceSolver):
    """The conventional solver: scores sets of IDs (`docs/phase3_n4_math.md`)."""

    name = MULTI_HYPOTHESIS
    questions = frozenset({LOCALIZE})

    def __init__(self, mechanisms: Mechanisms, config: SolverConfig) -> None:
        self.mechanisms, self.config = mechanisms, config

    def localize(self, evidence: SliceEvidence, streets: StreetBelief | None = None) -> Localization:
        solution = solve_slice(evidence, self.mechanisms, self.config, streets)
        roads = sorted({i for h in solution.hypotheses for i in h.roads})
        discs = sorted({i for h in solution.hypotheses for i in h.junctions})
        ids: dict[tuple[Hashable, ...], float] = {}
        for h in solution.hypotheses:
            key = (*(h.roads.get(i) for i in roads), *(h.junctions.get(i) for i in discs))
            ids[key] = ids.get(key, 0.0) + h.probability
        rows = {r: solution.streets.row(r) for r in solution.occlusion}
        return Localization((*roads, *discs), _sorted(ids), solution.state.mean, solution.state.cov, rows)


class CausalSolver(SliceSolver):
    """A structural causal model of the slice under the graph ``spec``, solved by the library ``engine``."""

    questions = frozenset({LOCALIZE, INTERVENE, COUNTERFACTUAL})

    def __init__(self, engine: str, spec: GraphSpec, mechanisms: Mechanisms, config: SolverConfig, grid: GridSettings = GridSettings()) -> None:
        if config.mode != "joint":
            raise ValueError("the causal model is always solved jointly")
        self.name, self.engine = engine, ENGINES[engine]()
        self.spec, self.mechanisms, self.config, self.grid = spec, mechanisms, config, grid

    def model(self, evidence: SliceEvidence, streets: StreetBelief | None = None) -> SliceModel:
        return slice_model(evidence, self.mechanisms, self.config, self.spec, self.grid, streets)

    def query(self, model: SliceModel, of: str | Sequence[str], evidence: States | None = None, do: States | None = None) -> dict[Hashable, float]:
        return self.engine.query(model.model, of, evidence, do)

    def counterfactual(self, model: SliceModel, of: str, do: States, evidence: States | None = None) -> dict[Hashable, float]:
        return self.engine.counterfactual(model.model, of, model.evidence | dict(evidence or {}), do)

    def localize(self, evidence: SliceEvidence, streets: StreetBelief | None = None) -> Localization:
        m = self.model(evidence, streets)
        roads, discs = sorted(m.roads), sorted(m.discs)
        names = [*(m.roads[i] for i in roads), *(m.discs[i] for i in discs)]
        ids = _sorted(self.query(m, names, m.evidence)) if names else {(): 1.0}
        best = dict(zip(names, next(iter(ids)), strict=True))
        p = np.array(list(self.query(m, "position", m.evidence | best).values()))
        mean = p @ m.positions
        off = m.positions - mean
        states = {n.name.removeprefix("state of "): n.name for n in m.model.nodes.values() if n.kind == "row_state"}
        rows = {r: np.array([a[s] for s in ROW_STATES]) for r, n in states.items() for a in [self.query(m, n, m.evidence)]}
        return Localization((*roads, *discs), ids, mean, (p[:, None] * off).T @ off, rows)


def _sorted(ids: Mapping[tuple[Hashable, ...], float]) -> dict[tuple[Hashable, ...], float]:
    return dict(sorted(ids.items(), key=lambda item: -item[1]))


def make_solver(
    name: str, mechanisms: Mechanisms, config: SolverConfig, graph: str | Path | None = None, grid: GridSettings = GridSettings()
) -> SliceSolver:
    """The solver called ``name`` (`SOLVERS`). ``graph`` is the graph file of a causal solver.

    Raises ``ValueError`` for a graph given to ``multi_hypothesis``, which would ignore it, and for a causal solver without one.
    """
    if name not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {name!r}")
    if name == MULTI_HYPOTHESIS:
        if graph is not None:
            raise ValueError(f"{name} has no graph: {graph} would change nothing")
        return MultiHypothesisSolver(mechanisms, config)
    if graph is None:
        raise ValueError(f"{name} needs a graph file")
    return CausalSolver(name, GraphSpec.load(graph), mechanisms, config, grid)
