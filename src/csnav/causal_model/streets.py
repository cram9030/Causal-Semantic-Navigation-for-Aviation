"""What is known about the CSJ rows' hidden states, and how the rows of one street inform each other.

Every street has a hidden state of its own, one of `ROW_STATES`. A row is in
its street's state with probability ``row_follows_street`` and otherwise in one
drawn for its own width (`Mechanisms.row_given_street`). So seeing one row of
a street raises the confidence that the others are there, and that they are as
visible as it is. Rows of different streets are independent here.

`StreetBelief` is that knowledge between slices, `RowStates` the same inside
one slice while evidence is taken in (`docs/phase3_n4_math.md` §3 and §9).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from csnav.causal_model.config import ROW_STATES, Mechanisms
from csnav.scene_graph.expected import ExpectedRoad

_TINY = 1e-12


@dataclass(frozen=True)
class StreetBelief:
    """P(state) of every street, and P(row's state | its street's state) of every row. No units.

    ``streets``: street -> ``(4,)``. ``rows``: CSJ row -> ``(4, 4)``, one line
    per state of the street. ``street_of``: CSJ row -> its street
    (`ExpectedRoad.street`). States are in `ROW_STATES` order.
    """

    streets: Mapping[str, np.ndarray]
    rows: Mapping[str, np.ndarray]
    street_of: Mapping[str, str]

    def row(self, segment_id: str) -> np.ndarray:
        """P(state) of one CSJ row, ``(4,)``."""
        return self.streets[self.street_of[segment_id]] @ self.rows[segment_id]

    @classmethod
    def before_frame(
        cls, roads: Sequence[ExpectedRoad], mechanisms: Mechanisms, previous: StreetBelief | None = None, dt_s: float = 0.0
    ) -> StreetBelief:
        """The belief about ``roads`` before looking at a frame, ``dt_s`` seconds after ``previous``.

        A street or row that ``previous`` does not have starts from its prior,
        so a new row of a known street already profits from what is known about
        the street. One that is not among ``roads`` is forgotten.
        """
        street_of = {k.segment_id: k.street for k in roads}
        rates: dict[str, list[tuple[float, ...]]] = {}
        for k in roads:
            rates.setdefault(k.street, []).append(mechanisms.row_rates(k.width_m))
        known = previous or cls({}, {}, {})
        streets = {g: known.streets.get(g, np.mean(r, axis=0)) for g, r in rates.items()}
        rows = {
            k.segment_id: mechanisms.row_later(known.rows[k.segment_id], k.width_m, dt_s)
            if k.segment_id in known.rows else mechanisms.row_given_street(k.width_m)
            for k in roads
        }  # fmt: skip
        return cls(streets, rows, street_of)

    @classmethod
    def from_joint(cls, joint: Mapping[str, np.ndarray], before: StreetBelief) -> StreetBelief:
        """From ``joint``: CSJ row -> P(street's state, row's state), ``(4, 4)``, for the rows of ``before``."""
        streets, rows = {}, {}
        for row, table in joint.items():
            streets[before.street_of[row]] = table.sum(axis=1)  # the same for every row of the street
            table = table + _TINY * before.rows[row]  # a state of the street that is ruled out keeps its old line
            rows[row] = table / table.sum(axis=1, keepdims=True)
        return cls(streets, rows, before.street_of)


@dataclass(frozen=True)
class Factor:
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

    def message(self, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(total, what the observation says about each row's state (Q, len(rows), states))``."""
        total, part = self.expected(prob)
        return total, ((total[:, None] - part)[..., None] + self.gain) / total[:, None, None]


class RowStates:
    """The hidden states of a slice's rows at ``Q`` positions, updated as evidence comes in.

    ``evidence`` ``(Q, rows, states)`` is P(what was seen of the row alone |
    its state). ``log_p`` ``(Q,)`` is ln P(that evidence). ``prob`` ``(Q, rows,
    states)`` and ``street`` ``(Q, streets, states)`` are the current
    probabilities, each row's including what the other rows of its street say.
    Exact as long as the rows, streets and factors form no loop.
    """

    def __init__(self, evidence: np.ndarray, belief: StreetBelief, row_ids: Sequence[str]) -> None:
        self.names = list(belief.streets)
        self.of = np.array([self.names.index(belief.street_of[r]) for r in row_ids], dtype=int)
        n = len(ROW_STATES)
        self.given = np.array([belief.rows[r] for r in row_ids]).reshape(-1, n, n)
        self.street_prior = np.array([belief.streets[g] for g in self.names]).reshape(-1, n)
        self.evidence = evidence.copy()
        self.prob = np.zeros_like(evidence)
        self.street = np.zeros((len(evidence), len(self.names), n))
        self._others = np.zeros((*evidence.shape[:2], n))  # P(street's state), without the row itself
        self.log_p = self._share(np.arange(len(self.names)))

    def _share(self, streets: np.ndarray) -> np.ndarray:
        """Works out ``streets`` and their rows again from ``evidence``. Returns ln P(evidence of those rows)."""
        rows = np.flatnonzero(np.isin(self.of, streets))
        if not len(rows):
            return np.zeros(len(self.evidence))
        given, evidence = self.given[rows], self.evidence[:, rows]
        says = np.log(np.maximum(np.einsum("qko,kso->qks", evidence, given), 1e-300))  # each row about its street
        member = (self.of[rows][None] == streets[:, None]).astype(float)
        total = np.einsum("gk,qks->qgs", member, says) + np.log(np.maximum(self.street_prior[streets], 1e-300))
        top = total.max(axis=2, keepdims=True)
        weight = np.exp(total - top)
        self.street[:, streets] = weight / weight.sum(axis=2, keepdims=True)
        others = total[:, np.searchsorted(streets, self.of[rows])] - says
        others = np.exp(others - others.max(axis=2, keepdims=True))
        self._others[:, rows] = others / others.sum(axis=2, keepdims=True)
        prob = evidence * np.einsum("qks,kso->qko", self._others[:, rows], given)
        self.prob[:, rows] = prob / np.maximum(prob.sum(axis=2, keepdims=True), 1e-300)
        return (top[..., 0] + np.log(weight.sum(axis=2))).sum(axis=1)

    def _multiply(self, factor: Factor, by: np.ndarray) -> None:
        self.evidence[:, factor.rows] *= by
        self._share(np.unique(self.of[factor.rows]))

    def absorb(self, factors: Sequence[Factor]) -> tuple[np.ndarray, list[np.ndarray]]:
        """Takes in ``factors`` one at a time: ``(ln p of all of them (Q,), each one's message)``."""
        log_p, messages = np.zeros(len(self.evidence)), []
        for f in factors:
            total, message = f.message(self.prob[:, f.rows])
            log_p += np.log(total)
            self._multiply(f, message)
            messages.append(message)
        return log_p, messages

    def without(self, factor: Factor, message: np.ndarray) -> np.ndarray:
        """The state probabilities of ``factor``'s rows with its own ``message`` taken out again."""
        sub = self.prob[:, factor.rows] / np.maximum(message, 1e-300)
        return sub / np.maximum(sub.sum(axis=2, keepdims=True), 1e-300)

    def settle(self, factors: Sequence[Factor], messages: Sequence[np.ndarray], sweeps: int) -> list[np.ndarray]:
        """Passes what the later ``factors`` of `absorb` said about a row back to the earlier ones.

        Each factor's message is worked out again from everything else known
        about its rows. Without this, a piece would change its own row's state
        but not that of the rows meeting it at an intersection.
        """
        messages = list(messages)
        for _ in range(sweeps):
            for i, f in enumerate(factors):
                if len(f.rows):
                    _, new = f.message(self.without(f, messages[i]))
                    self._multiply(f, new / np.maximum(messages[i], 1e-300))
                    messages[i] = new
        return messages

    def alone(self) -> np.ndarray:
        """``(Q, rows, states)``: ``prob`` had the other rows of the street said nothing."""
        prob = self.evidence * np.einsum("ks,kso->ko", self.street_prior[self.of], self.given)
        return prob / np.maximum(prob.sum(axis=2, keepdims=True), 1e-300)

    def joint(self, weights: np.ndarray) -> np.ndarray:
        """``(rows, states, states)``: P(street's state, row's state), averaged over the positions with ``weights`` ``(Q,)``."""
        each = np.einsum("qks,kso,qko->qk", self._others, self.given, self.evidence, optimize=True)
        scale = weights[:, None] / np.maximum(each, 1e-300)
        return np.einsum("qk,qks,kso,qko->kso", scale, self._others, self.given, self.evidence, optimize=True)
