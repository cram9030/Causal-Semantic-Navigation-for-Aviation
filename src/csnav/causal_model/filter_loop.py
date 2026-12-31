"""The filter loop: solves slices in flight order, each starting from the previous slice's answer.

This is the custom code of core decision 6. One slice is N1 to N5; the only
thing handed to the next slice is the updated state (Phase 3 plan §6.7), which
N1 projects onto the trajectory and advances at constant speed. The predicted
covariance is the tube's in every slice; the updated covariance is reported,
not carried forward (`docs/phase3_n4_design.md` §8, open question 1).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from csnav.causal_model.association import SliceSolution, solve_slice
from csnav.causal_model.config import Mechanisms, SolverConfig
from csnav.causal_model.localization import position_enu
from csnav.geometry.camera import Attitude
from csnav.scene_graph.predict import Prediction
from csnav.scene_graph.slice_builder import SliceBuilder, SliceEvidence
from csnav.trajectory.manifest import ManifestBundle
from csnav.trajectory.trajectory import Trajectory
from csnav.trajectory.waypoints import Waypoint


@dataclass(frozen=True)
class PosteriorState:
    """The updated state ``x_t``: all that one slice passes to the next.

    ``waypoint`` is WGS84 (degrees; meters above the ellipsoid; seconds).
    ``covariance_enu`` is 3x3 in the slice's ENU frame (m^2).
    ``p_correct_association`` is the claimed probability of the chosen IDs.
    """

    waypoint: Waypoint
    covariance_enu: np.ndarray
    p_correct_association: float


@dataclass(frozen=True)
class Frame:
    """One camera frame: its time (s), the known attitude, and the segmenter's output (`SliceBuilder.observe`)."""

    time_s: float
    attitude: Attitude
    panoptic: Any


@dataclass(frozen=True)
class FilterStep:
    """One solved slice. ``previous`` is the state it started from (``None`` for the first slice)."""

    previous: PosteriorState | None
    evidence: SliceEvidence
    solution: SliceSolution
    posterior: PosteriorState


def posterior_state(evidence: SliceEvidence, solution: SliceSolution, time_s: float) -> PosteriorState:
    """The solver's belief as a WGS84 state."""
    position, cov = position_enu(solution.state, evidence.pose)
    lon, lat = evidence.pose.to_wgs84(position[None, :2])[0]
    return PosteriorState(Waypoint(float(lat), float(lon), float(position[2]), time_s), cov, solution.best.probability)


class FilterLoop:
    """Chains slices along ``trajectory`` with one solver configuration and one set of noise values.

    It keeps no state of its own: `step` depends only on its arguments, so two
    slices can only affect each other through the state between them.
    """

    def __init__(
        self, builder: SliceBuilder, manifests: ManifestBundle, trajectory: Trajectory,
        mechanisms: Mechanisms, config: SolverConfig,
    ) -> None:  # fmt: skip
        self.builder, self.manifests, self.trajectory = builder, manifests, trajectory
        self.mechanisms, self.config = mechanisms, config

    def predict(self, previous: PosteriorState, time_s: float) -> Prediction:
        """N1 from the previous updated state to ``time_s`` (seconds)."""
        at = previous.waypoint
        return self.builder.predict(at.lat, at.lon, self.trajectory, time_s - at.time)

    def step(self, prediction: Prediction, frame: Frame, previous: PosteriorState | None = None) -> FilterStep:
        """N2 to N5 for one slice whose prediction is given."""
        manifest = self.builder.manifest_for(self.manifests, prediction)
        evidence = self.builder.build(prediction, frame.attitude, manifest, frame.panoptic)
        solution = solve_slice(evidence, self.mechanisms, self.config)
        return FilterStep(previous, evidence, solution, posterior_state(evidence, solution, frame.time_s))

    def run(self, start: Prediction, frames: Iterable[Frame]) -> Iterator[FilterStep]:
        """Solve ``frames`` in order, one at a time. ``start`` is the first slice's prediction."""
        previous = None
        for frame in frames:
            prediction = start if previous is None else self.predict(previous, frame.time_s)
            step = self.step(prediction, frame, previous)
            yield step
            previous = step.posterior
