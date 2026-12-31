"""The filter loop: solves slices in flight order, each starting from the previous slice's answer.

This is the custom code of core decision 6. One slice is N1 to N5; the only
thing handed to the next slice is the updated state (Phase 3 plan §6.7): the
position, which N1 moves on by velocity times time, and each CSJ row's
occlusion, which stays or changes (`Mechanisms.occlusion_transition`). The predicted
covariance is the tube's in every slice; the updated covariance is reported,
not carried forward (`docs/phase3_n4_design.md` §8, open question 1).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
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
    ``occlusion`` is P(clear), P(partial), P(hidden) of each CSJ row that was a
    candidate. A row that drops out of the candidates is forgotten.
    """

    waypoint: Waypoint
    covariance_enu: np.ndarray
    p_correct_association: float
    occlusion: Mapping[str, tuple[float, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class Frame:
    """One camera frame: its time (s), the known attitude, and the segmenter's output (`SliceBuilder.observe`)."""

    time_s: float
    attitude: Attitude
    panoptic: Any


@dataclass(frozen=True)
class FilterStep:
    """One solved slice. ``previous`` is the state it started from (``None`` for the first slice).

    ``occlusion_prior`` is what that state said about the rows' occlusion at
    this slice's time, for the rows it knew.
    """

    previous: PosteriorState | None
    evidence: SliceEvidence
    solution: SliceSolution
    posterior: PosteriorState
    occlusion_prior: Mapping[str, tuple[float, ...]] = field(default_factory=dict)


def posterior_state(
    evidence: SliceEvidence, solution: SliceSolution, time_s: float, mechanisms: Mechanisms,
    occlusion_prior: Mapping[str, tuple[float, ...]],
) -> PosteriorState:  # fmt: skip
    """The solver's belief as a WGS84 state. What was not in view keeps the occlusion it had (``occlusion_prior``)."""
    occlusion = {}
    for k in evidence.candidates.roads:
        o = solution.occlusion[k.segment_id]
        before = occlusion_prior.get(k.segment_id, mechanisms.occlusion_rates(k.width_m))
        occlusion[k.segment_id] = tuple(
            o.in_view * now + (1.0 - o.in_view) * was for now, was in zip((o.clear, o.partial, o.hidden), before)
        )
    position, cov = position_enu(solution.state, evidence.pose)
    lon, lat = evidence.pose.to_wgs84(position[None, :2])[0]
    return PosteriorState(Waypoint(float(lat), float(lon), float(position[2]), time_s), cov,
                          solution.best.probability, occlusion)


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

    def occlusion_now(self, previous: PosteriorState | None, evidence: SliceEvidence, time_s: float) -> dict[str, tuple[float, ...]]:
        """Each candidate row's occlusion probabilities at ``time_s`` (seconds), before looking at the frame.

        Rows the previous slice did not have are left out: they start from the prior.
        """
        if previous is None:
            return {}
        dt = time_s - previous.waypoint.time
        out = {}
        for k in evidence.candidates.roads:
            if k.segment_id in previous.occlusion:
                change = self.mechanisms.occlusion_transition(k.width_m, dt)
                out[k.segment_id] = tuple(float(p) for p in np.asarray(previous.occlusion[k.segment_id]) @ np.array(change))
        return out

    def step(self, prediction: Prediction, frame: Frame, previous: PosteriorState | None = None) -> FilterStep:
        """N2 to N5 for one slice whose prediction is given."""
        manifest = self.builder.manifest_for(self.manifests, prediction)
        evidence = self.builder.build(prediction, frame.attitude, manifest, frame.panoptic)
        occlusion = self.occlusion_now(previous, evidence, frame.time_s)
        solution = solve_slice(evidence, self.mechanisms, self.config, occlusion)
        after = posterior_state(evidence, solution, frame.time_s, self.mechanisms, occlusion)
        return FilterStep(previous, evidence, solution, after, occlusion)

    def run(self, start: Prediction, frames: Iterable[Frame]) -> Iterator[FilterStep]:
        """Solve ``frames`` in order, one at a time. ``start`` is the first slice's prediction."""
        previous = None
        for frame in frames:
            prediction = start if previous is None else self.predict(previous, frame.time_s)
            step = self.step(prediction, frame, previous)
            yield step
            previous = step.posterior
