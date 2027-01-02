"""The filter loop: solves slices in flight order, each starting from the previous slice's answer.

This is the custom code of core decision 6. One slice is N1 to N5; the only
thing handed to the next slice is the updated state (Phase 3 plan §6.7): the
position, which N1 moves on by velocity times time, and what is known about
each street and CSJ row (`csnav.causal_model.streets`), which stays or changes. The predicted
covariance is the tube's in every slice; the updated covariance is reported,
not carried forward (`docs/phase3_n4_design.md` §8, open question 1).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from csnav.causal_model.association import solve_slice
from csnav.causal_model.config import Mechanisms, SolverConfig
from csnav.causal_model.localization import position_enu
from csnav.causal_model.solution import SliceSolution
from csnav.causal_model.streets import StreetBelief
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
    ``streets`` is what is known about the streets and CSJ rows that were
    candidates. One that drops out of the candidates is forgotten.
    """

    waypoint: Waypoint
    covariance_enu: np.ndarray
    p_correct_association: float
    streets: StreetBelief


@dataclass(frozen=True)
class Frame:
    """One camera frame: its time (s), the known attitude, and the segmenter's output (`SliceBuilder.observe`)."""

    time_s: float
    attitude: Attitude
    panoptic: Any


@dataclass(frozen=True)
class FilterStep:
    """One solved slice. ``previous`` is the state it started from (``None`` for the first slice).

    ``streets_before`` is what was known about the streets and rows at this
    slice's time, before looking at the frame.
    """

    previous: PosteriorState | None
    evidence: SliceEvidence
    solution: SliceSolution
    posterior: PosteriorState
    streets_before: StreetBelief


def posterior_state(evidence: SliceEvidence, solution: SliceSolution, time_s: float) -> PosteriorState:
    """The solver's belief as a WGS84 state at ``time_s`` (seconds)."""
    position, cov = position_enu(solution.state, evidence.pose)
    lon, lat = evidence.pose.to_wgs84(position[None, :2])[0]
    return PosteriorState(Waypoint(float(lat), float(lon), float(position[2]), time_s), cov,
                          solution.best.probability, solution.streets)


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
        return self.builder.predict(previous.waypoint, self.trajectory, time_s - previous.waypoint.time)

    def streets_now(self, previous: PosteriorState | None, evidence: SliceEvidence, time_s: float) -> StreetBelief:
        """What is known about the candidates' streets and rows at ``time_s`` (seconds), before looking at the frame."""
        known, dt = (None, 0.0) if previous is None else (previous.streets, time_s - previous.waypoint.time)
        return StreetBelief.before_frame(evidence.candidates.roads, self.mechanisms, known, dt)

    def step(self, prediction: Prediction, frame: Frame, previous: PosteriorState | None = None) -> FilterStep:
        """N2 to N5 for one slice whose prediction is given."""
        manifest = self.builder.manifest_for(self.manifests, prediction)
        evidence = self.builder.build(prediction, frame.attitude, manifest, frame.panoptic)
        streets = self.streets_now(previous, evidence, frame.time_s)
        solution = solve_slice(evidence, self.mechanisms, self.config, streets)
        after = posterior_state(evidence, solution, frame.time_s)
        return FilterStep(previous, evidence, solution, after, streets)

    def run(self, start: Prediction, frames: Iterable[Frame]) -> Iterator[FilterStep]:
        """Solve ``frames`` in order, one at a time. ``start`` is the first slice's prediction."""
        previous = None
        for frame in frames:
            prediction = start if previous is None else self.predict(previous, frame.time_s)
            step = self.step(prediction, frame, previous)
            yield step
            previous = step.posterior
