"""The engines against sums over every combination of states, and a counterfactual worked out by hand."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from csnav.causal_model.scm.engines import ENGINES
from csnav.causal_model.scm.model import CausalModel, Node, noise_form

SEEN = np.array([[0.9, 0.1], [0.4, 0.6], [0.02, 0.98]])


@pytest.fixture(params=sorted(ENGINES))
def engine(request):
    return ENGINES[request.param]()


def _street() -> CausalModel:
    """A street S, its rows O1 and O2, and whether each was seen (M1, M2)."""
    states = ("clear", "partial", "hidden")
    row = 0.5 * np.eye(3) + 0.5 * np.array([0.4, 0.4, 0.2])
    nodes = [Node("S", "street", states, (), np.array([0.5, 0.3, 0.2]))]
    nodes += [Node(f"O{i}", "row", states, ("S",), row) for i in (1, 2)]
    return CausalModel(nodes + [Node(f"M{i}", "seen", ("yes", "no"), (f"O{i}",), SEEN) for i in (1, 2)])


def _random_model(rng: np.random.Generator) -> CausalModel:
    """Six variables with random tables; the root R has more states than ChiRho solves at once."""
    parents = {"R": (), "A": (), "B": ("R", "A"), "C": ("B",), "D": ("R", "C"), "E": ("A", "D")}
    size = {"R": 150, "A": 2, "B": 3, "C": 2, "D": 3, "E": 2}
    return CausalModel(
        Node(n, n, tuple(range(size[n])), p, rng.dirichlet(np.ones(size[n]), size=tuple(size[q] for q in p) or None)) for n, p in parents.items()
    )


def _enumerated(model: CausalModel, of: str, evidence: dict, do: dict) -> np.ndarray:
    """P(of | do(do), evidence) by the truncated factorization, one combination at a time."""
    names = list(model.nodes)
    out = np.zeros(len(model.nodes[of].states))
    for combo in itertools.product(*(range(len(model.nodes[n].states)) for n in names)):
        world = dict(zip(names, combo, strict=True))
        if any(world[n] != s for n, s in {**evidence, **do}.items()):
            continue
        out[world[of]] += np.prod([n.table[(*(world[p] for p in n.parents), world[n.name])] for n in model.nodes.values() if n.name not in do])
    return out / out.sum()


@pytest.mark.parametrize(("of", "evidence", "do"), [
    ("R", {"E": 1, "C": 0}, {}), ("A", {"E": 1}, {"D": 2}), ("E", {"C": 1}, {"B": 0}), ("B", {"D": 1}, {"R": 7}),
])  # fmt: skip
def test_queries_match_the_sum_over_all_worlds(engine, of, evidence, do):
    model = _random_model(np.random.default_rng(3))
    got = engine.query(model, of, evidence, do)
    assert list(got.values()) == pytest.approx(list(_enumerated(model, of, evidence, do)), abs=2e-5)


def test_doing_is_not_seeing(engine):
    """Learning that O1 is clear says something about the street; clearing it does not."""
    model = _street()
    learned, cleared = engine.query(model, "O2", {"O1": "clear"}), engine.query(model, "O2", do={"O1": "clear"})
    assert learned["clear"] > cleared["clear"] + 0.05
    assert cleared["clear"] == pytest.approx(engine.query(model, "O2")["clear"], abs=1e-6)


def test_a_counterfactual_keeps_the_noise_of_this_slice(engine):
    """M2 was missed. Had O2 been clear: the noise that missed it under O2 = o was above P(seen | o)."""
    model, evidence = _street(), {"M1": "yes", "M2": "no"}
    o2 = engine.query(model, "O2", evidence)
    by_hand = sum(p * max(0.0, 0.9 - SEEN[i, 0]) / SEEN[i, 1] for i, p in enumerate(o2.values()))
    got = engine.counterfactual(model, "M2", evidence, {"O2": "clear"})["yes"]
    assert got == pytest.approx(by_hand, abs=1e-5)
    assert got < 0.8  # a fresh look would see it with 0.9
    assert engine.counterfactual(model, "M1", evidence, {"O2": "clear"})["yes"] == pytest.approx(1.0)


def test_the_noise_form_gives_back_the_table():
    node = Node("M", "seen", ("yes", "no"), ("O",), SEEN)
    p, value = noise_form(node)
    assert p.sum() == pytest.approx(1.0)
    assert np.stack([(value == s) @ p for s in range(2)], axis=-1) == pytest.approx(SEEN)
