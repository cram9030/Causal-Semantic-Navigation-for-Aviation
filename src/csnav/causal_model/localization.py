"""Position given a set of matches: the Kalman update over the slice's true state.

**State.** ``delta = (e, n, s)``: the true position minus the prediction, east
and north in meters (slice frame), and ``s = h_AGL / h_AGL_predicted - 1``, the
relative height error. On flat ground a point the prediction projected to
``p`` is really at ``(e, n) + (1 + s) p`` (Phase 3 plan §6.4), which is linear
in ``delta``, so for a straight road the update is exact, not linearized.

`fuse` updates the prior with every measurement of one slice. It stands in for N5,
which is to be a factor graph over the chain (`docs/phase3_n4_design.md` §8, item 5).
`update` adds one measurement and returns how probable it was, which is the
position part of a match's probability.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from csnav.scene_graph.slice_pose import SlicePose

_LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class Measurement:
    """``z = H delta + noise``: ``z`` meters, ``H`` ``(k, 3)``, ``noise`` covariance ``R`` m^2."""

    z: np.ndarray
    H: np.ndarray
    R: np.ndarray


@dataclass(frozen=True)
class StateBelief:
    """Gaussian belief over ``delta`` (module docstring)."""

    mean: np.ndarray
    cov: np.ndarray


def prior_belief(pose: SlicePose) -> StateBelief:
    """N1's prior: zero mean, the tube covariance, height as a fraction of the predicted height above ground."""
    scale = np.diag([1.0, 1.0, 1.0 / pose.agl_m])
    return StateBelief(np.zeros(3), scale @ pose.covariance_enu @ scale)


def true_ground(points_enu: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Where ground points projected through the prediction lie if the state error is ``delta`` (ENU meters).

    ``(N, 2)`` points under one error ``(3,)``, or one point ``(2,)`` under ``(Q, 3)`` errors.
    """
    return np.asarray(points_enu, dtype=float) * (1.0 + delta[..., 2:3]) + delta[..., :2]


def update(belief: StateBelief, m: Measurement) -> tuple[StateBelief, float]:
    """One Kalman update: the new belief and ``ln p(z)`` under the old one."""
    nu = m.z - m.H @ belief.mean
    S = m.H @ belief.cov @ m.H.T + m.R
    solved = np.linalg.solve(S, np.column_stack([nu, m.H @ belief.cov]))
    log_p = -0.5 * (float(nu @ solved[:, 0]) + float(np.linalg.slogdet(S)[1]) + len(nu) * _LOG_2PI)
    gain_t = solved[:, 1:]
    cov = belief.cov - (m.H @ belief.cov).T @ gain_t
    return StateBelief(belief.mean + gain_t.T @ nu, 0.5 * (cov + cov.T)), log_p


def fuse(belief: StateBelief, measurements: Iterable[Measurement]) -> tuple[StateBelief, float]:
    """The prior and all ``measurements`` together, and ``ln p`` of all of them. Their order does not matter."""
    total = 0.0
    for m in measurements:
        belief, log_p = update(belief, m)
        total += log_p
    return belief, total


def position_enu(belief: StateBelief, pose: SlicePose) -> tuple[np.ndarray, np.ndarray]:
    """``(position, covariance)`` in the slice frame: ``(e, n, height)`` meters above the WGS84 ellipsoid, and m^2."""
    e, n, s = belief.mean
    scale = np.diag([1.0, 1.0, pose.agl_m])
    return np.array([e, n, pose.ground_height_m + (1.0 + s) * pose.agl_m]), scale @ belief.cov @ scale


def belief_nodes(belief: StateBelief, step_m: float, reach: float = 3.0, max_nodes: int = 41) -> tuple[np.ndarray, np.ndarray]:
    """``(nodes (Q, 3), weights (Q,))`` to average a function of ``delta`` over ``belief``.

    A grid along the two horizontal principal axes, ``step_m`` meters apart
    out to ``reach`` standard deviations (at most ``max_nodes`` per axis; one
    node on an axis known better than half a step). Height follows its
    conditional mean.
    """
    values, vectors = np.linalg.eigh(belief.cov[:2, :2])
    axes = []
    for sd in np.sqrt(np.maximum(values, 0.0)):
        if sd < step_m / 2.0:
            axes.append(np.zeros(1))
        else:
            half = min(math.ceil(reach * sd / step_m), max_nodes // 2)
            axes.append(np.linspace(-reach, reach, 2 * half + 1))
    a, b = (g.ravel() for g in np.meshgrid(*axes, indexing="ij"))
    weights = np.exp(-0.5 * (a**2 + b**2))
    offsets = np.column_stack([a, b]) * np.sqrt(np.maximum(values, 0.0)) @ vectors.T
    height = belief.cov[2, :2] @ np.linalg.pinv(belief.cov[:2, :2])
    nodes = belief.mean + np.column_stack([offsets, offsets @ height])
    return nodes, weights / weights.sum()
