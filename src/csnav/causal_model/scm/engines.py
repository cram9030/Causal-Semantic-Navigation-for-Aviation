"""Libraries that solve a `CausalModel`, behind one interface.

An engine turns the model into the library's own form and asks the library. It
adds no causal knowledge: everything it knows comes from the model's graph and tables.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterable, Mapping, Sequence

import numpy as np

from csnav.causal_model.scm.model import OBSERVED, CausalModel, Node, noise_form, noise_name

States = Mapping[str, Hashable]
#: Times that negligible states are looked for.
_PASSES = 3


class CausalEngine(ABC):
    """Answers about a `CausalModel`, exact but for states that ``negligible`` lets go (`CausalModel.without_negligible`)."""

    name: str
    negligible: float = 1e-5

    def query(self, model: CausalModel, of: str | Sequence[str], evidence: States | None = None, do: States | None = None) -> dict[Hashable, float]:
        """``P(of | do(do), evidence)`` as state -> probability; for several variables, keyed by tuples of their states.

        ``do`` sets variables whatever their causes are. Evidence is what is observed in the world so changed.
        """
        evidence, do = dict(evidence or {}), dict(do or {})
        model = _noises_asked(model, [*([of] if isinstance(of, str) else of), *evidence, *do])
        if both := set(evidence) & set(do):
            raise ValueError(f"both observed and set: {sorted(both)}")
        if isinstance(of, str) and of in {**evidence, **do}:
            return _certain(model, of, {**evidence, **do}[of])
        target = of
        if not isinstance(of, str):
            model, target = model.with_joint(of)
        part = model.relevant([target, *evidence], do)
        do = {n: part.index(n, s) for n, s in do.items() if n in part.nodes}
        return self._ask(self._solve, part, target, {n: part.index(n, s) for n, s in evidence.items()}, do)

    def counterfactual(self, model: CausalModel, of: str, evidence: States, do: States) -> dict[Hashable, float]:
        """What ``of`` would have been under ``do``, given that ``evidence`` is what really happened without it.

        The noise of every variable is the same in both worlds (`noise_form` has the assumption this needs).
        """
        model = _noises_asked(model, [of, *evidence, *do])
        if of in do:
            return _certain(model, of, do[of])
        if of not in affected(model, list(do)):
            return self.query(model, of, evidence)
        part = model.relevant([of, *evidence, *do])
        places = ({n: part.index(n, s) for n, s in given.items()} for given in (evidence, do))
        return self._ask(self._solve_counterfactual, part, of, *places)

    def _ask(self, solve, model: CausalModel, of: str, evidence: dict[str, int], do: dict[str, int]) -> dict[Hashable, float]:
        small, evidence = model.condensed(evidence, {of, *do, *(affected(model, list(do)) if do else ())})
        keep = np.arange(len(model.nodes[of].states))
        for _ in range(_PASSES):  # fewer positions leave fewer identities, and the other way around
            small, stay = small.without_negligible(evidence, do, self.negligible / _PASSES)
            keep = keep[stay.get(of, slice(None))]
        p = np.zeros(len(model.nodes[of].states))
        p[keep] = solve(small, of, evidence, do)
        return dict(zip(model.nodes[of].states, map(float, p), strict=True))

    @abstractmethod
    def _solve(self, model: CausalModel, of: str, evidence: dict[str, int], do: dict[str, int]) -> np.ndarray:
        """P(each state of ``of``). States are given by index."""

    @abstractmethod
    def _solve_counterfactual(self, model: CausalModel, of: str, evidence: dict[str, int], do: dict[str, int]) -> np.ndarray:
        """P(each state ``of`` would have had). ``do`` can change ``of``."""


def elimination_order(model: CausalModel, of: str, given: Iterable[str]) -> list[str]:
    """An order in which to sum the variables out that keeps the tables small: next, always the one that leaves the smallest."""
    given = set(given)
    size = {n.name: len(n.states) for n in model.nodes.values()}
    near: dict[str, set[str]] = {n: set() for n in model.nodes if n not in given}
    for n in model.nodes.values():
        together = {n.name, *n.parents} - given
        for a in together:
            near[a] |= together - {a}
    order = []
    while len(near) > 1:
        v = min((n for n in near if n != of), key=lambda n: (math.prod(size[k] for k in near[n]), size[n], n))
        for a in near[v]:
            near[a] = (near[a] | near[v]) - {a, v}
        del near[v]
        order.append(v)
    return order


def _noises_asked(model: CausalModel, names: Iterable[str]) -> CausalModel:
    """``model`` with every noise input among ``names`` as a variable, so that it can be asked about, observed or set."""
    of = {noise_name(n.name): n for n in model.nodes.values() if n.noise is not None}
    asked = [of[n] for n in names if n in of and n not in model.nodes]
    if densities := [n.name for n in asked if n.states == OBSERVED]:
        raise ValueError(f"the noise of a measurement is continuous and summed out, it cannot be asked for: {densities}")
    return model.with_noise(n.name for n in asked) if asked else model


def _certain(model: CausalModel, of: str, state: Hashable) -> dict[Hashable, float]:
    place = model.index(of, state)
    return {s: float(i == place) for i, s in enumerate(model.nodes[of].states)}


def affected(model: CausalModel, do: Sequence[str]) -> list[str]:
    """The variables that ``do`` can change, apart from the ``do`` variables, causes first."""
    changed = set(do)
    for n in model.nodes.values():
        if set(n.parents) & changed:
            changed.add(n.name)
    return [n for n in model.nodes if n in changed and n not in do]


def twin(model: CausalModel, of: str, do: dict[str, int]) -> tuple[CausalModel, str, dict[str, int]]:
    """Both worlds in one model, sharing their noise: the model, ``of``'s copy in the other world, and the ``do`` copies.

    Only what ``do`` can change and ``of`` depends on gets a copy; the rest is common to both worlds.
    """
    causes = set(model.relevant([of]).nodes)
    copied = [n for n in affected(model, list(do)) if n in causes]
    out = model.with_noise(copied)
    other = {n: f"{n} otherwise" for n in (*do, *copied)}
    for n in do:
        out.add(Node(other[n], model.nodes[n].kind, model.nodes[n].states, (), model.marginal(n)))
    for name in copied:
        n = out.nodes[name]
        out.add(Node(other[name], n.kind, n.states, tuple(other.get(p, p) for p in n.parents), n.table))
    return out, other[of], {other[n]: i for n, i in do.items()}


class BnlearnEngine(CausalEngine):
    """`bnlearn <https://pypi.org/project/bnlearn/>`_ (on pgmpy): tables, solved by variable elimination."""

    name = "bnlearn"

    def _solve(self, model: CausalModel, of: str, evidence: dict[str, int], do: dict[str, int]) -> np.ndarray:
        import bnlearn
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.models import DiscreteBayesianNetwork

        net = DiscreteBayesianNetwork([(p, n.name) for n in model.nodes.values() for p in n.parents])
        net.add_nodes_from(model.nodes)
        for n in model.nodes.values():
            k, sizes = len(n.states), [len(model.nodes[p].states) for p in n.parents]
            values = np.moveaxis(n.table, -1, 0).reshape(k, -1)
            net.add_cpds(TabularCPD(n.name, k, values, list(n.parents) or None, sizes or None))
        logging.getLogger("bnlearn").setLevel(logging.ERROR)  # it reports every query, and importing it turns that on
        made = bnlearn.make_DAG(net, checkmodel=False)
        answer = bnlearn.inference.fit(made, variables=[of], evidence=evidence or None, do=do or None, to_df=False,
                                         elimination_order=elimination_order(model, of, {**evidence, **do}))  # fmt: skip
        return np.asarray(answer.values)

    def _solve_counterfactual(self, model: CausalModel, of: str, evidence: dict[str, int], do: dict[str, int]) -> np.ndarray:
        """bnlearn has no counterfactuals: it gets a model that holds both worlds (`twin`)."""
        both, other, changed = twin(model, of, do)
        return self._solve(both, other, evidence, changed)


class ChirhoEngine(CausalEngine):
    """`ChiRho <https://basisresearch.github.io/chirho/>`_ (on Pyro): the model as a program, solved by exact enumeration."""

    name = "chirho"
    #: States of the largest root variable (the position) solved at once. Pyro picks its own order of summation,
    #: which can need very large tables; fewer states at once keep them in memory and change no answer.
    batch: int = 64

    def _solve(self, model: CausalModel, of: str, evidence: dict[str, int], do: dict[str, int]) -> np.ndarray:
        import torch
        from chirho.interventional.handlers import do as intervene

        def program(part):
            def run(weight):
                intervene(self._program(part, evidence, of, weight), {n: torch.tensor(i) for n, i in do.items()})()

            return run

        return self._in_batches(model, of, do, program)

    def _in_batches(self, model: CausalModel, of: str, do: dict[str, int], program, plates: int = 0) -> np.ndarray:
        roots = [n for n in model.nodes.values() if not n.parents and n.name != of and n.name not in do]
        states = len(model.nodes[of].states)
        largest = max(roots, key=lambda n: len(n.states), default=None)
        if largest is None or len(largest.states) <= self.batch:
            return self._marginal(program(model), states, plates)[1]
        logs, parts = [], []
        for places in np.array_split(np.arange(len(largest.states)), math.ceil(len(largest.states) / self.batch)):
            log_evidence, p = self._marginal(program(model.restricted({largest.name: places})), states, plates)
            logs.append(log_evidence + math.log(largest.table[places].sum()))
            parts.append(p)
        weight = np.exp(np.array(logs) - max(logs))
        return weight @ np.array(parts) / weight.sum()

    def _solve_counterfactual(self, model: CausalModel, of: str, evidence: dict[str, int], do: dict[str, int]) -> np.ndarray:
        import torch
        from chirho.counterfactual.handlers import MultiWorldCounterfactual
        from chirho.indexed.ops import IndexSet, gather
        from chirho.interventional.handlers import do as intervene

        real, other = (IndexSet(**{n: {world} for n in do}) for world in (0, 1))

        def program(part):
            def run(weight):
                one = self._program(part, evidence, of, weight, affected(part, list(do)), lambda v: gather(v, real), lambda v: gather(v, other))
                with MultiWorldCounterfactual(first_available_dim=-1):
                    intervene(one, {n: torch.tensor(i) for n, i in do.items()})()

            return run

        return self._in_batches(model, of, do, program, plates=len(do))

    @staticmethod
    def _program(model: CausalModel, evidence: dict[str, int], of: str, weight, noisy=(), here=lambda v: v, there=lambda v: v):
        """The model as a Pyro program. The ``noisy`` variables are functions of their parents and a noise.

        ``here`` and ``there`` read a value in the real and in the other world:
        evidence is about the first, the question ``of`` about the second.
        ``weight`` adds to the log probability of each state of ``of`` (`_marginal`).
        """
        import pyro
        import pyro.distributions as dist
        import torch

        tables = {n.name: torch.tensor(n.table, dtype=torch.float64) for n in model.nodes.values()}
        forms = {n: tuple(map(torch.as_tensor, noise_form(model.nodes[n]))) for n in noisy}

        def program():
            value = {}
            for n in model.nodes.values():
                at = tuple(value[p] for p in n.parents)
                if n.name in forms:
                    p, f = forms[n.name]
                    noise = pyro.sample(f"noise of {n.name}", dist.Categorical(p))
                    value[n.name] = f[(*at, noise)]
                    if n.name in evidence:
                        right = (here(value[n.name]) == evidence[n.name]).to(torch.float64)
                        pyro.factor(f"{n.name} as observed", right.log())
                else:
                    seen = torch.tensor(evidence[n.name]) if n.name in evidence else None
                    value[n.name] = pyro.sample(n.name, dist.Categorical(tables[n.name][at]), obs=seen)
            pyro.factor("the question", weight[there(value[of])])

        return program

    @staticmethod
    def _marginal(program, states: int, plates: int) -> tuple[float, np.ndarray]:
        """ln P(evidence), and P(each state asked about). The latter is the gradient of the log evidence with respect to the states' log weights,
        so the sum over everything else is done once, not once per variable."""
        import torch
        from pyro.infer import TraceEnum_ELBO, config_enumerate

        weight = torch.zeros(states, dtype=torch.float64, requires_grad=True)
        loss = TraceEnum_ELBO(max_plate_nesting=plates).differentiable_loss(config_enumerate(program), lambda weight: None, weight)
        (p,) = torch.autograd.grad(-loss, weight)
        return -loss.item(), (p / p.sum()).numpy()


ENGINES: dict[str, type[CausalEngine]] = {e.name: e for e in (ChirhoEngine, BnlearnEngine)}
