"""True-track sampler (Phase 3 plan §7.1): flown states that wander inside the tube.

Each slice records the *true* state the frame is rendered from, the true
attitude, and the prediction ``x_hat_t`` that N1 makes from the previous
slice's true state - the gap between the two is exactly what the N4
mechanisms have to tolerate, so it has to come out of the same N1 code the
runtime uses (`csnav.scene_graph.predict`), not a re-implementation.

Wander model, in the trajectory's local ENU frame (meters, seconds):

* along-track: arc length advances at the plan's scheduled speed times
  ``(1 + e_v)``, ``e_v`` a stationary Ornstein-Uhlenbeck (OU) process with
  standard deviation ``speed_sigma_frac``;
* cross-track and vertical: offsets from the trajectory, each a stationary OU
  process with standard deviation ``cross_track_sigma_m`` /
  ``vertical_sigma_m`` and correlation time ``correlation_time_s``;
* attitude: yaw = ground-track heading + noise; roll and pitch are noise.
  All attitude noises are white, in degrees.

The OU step is exact for any ``dt``: ``e <- phi e + sigma sqrt(1 - phi^2) xi``
with ``phi = exp(-dt / tau)``. v1 samples the primary trajectory only;
flown transitions are deferred (plan §13).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from csnav.geometry.camera import Attitude
from csnav.geometry.local_frame import Point
from csnav.scene_graph.predict import Prediction, predict, predict_at
from csnav.trajectory.trajectory import Trajectory
from csnav.trajectory.waypoints import Waypoint


@dataclass(frozen=True)
class WanderConfig:
    """Wander scales. Lengths in meters, times in seconds, angles in degrees; ``speed_sigma_frac`` is a fraction."""

    cross_track_sigma_m: float = 10.0
    vertical_sigma_m: float = 5.0
    correlation_time_s: float = 20.0
    speed_sigma_frac: float = 0.05
    roll_sigma_deg: float = 2.0
    pitch_sigma_deg: float = 2.0
    yaw_sigma_deg: float = 2.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if self.correlation_time_s == 0.0:
            raise ValueError("correlation_time_s must be > 0 seconds")

    @classmethod
    def from_dict(cls, raw: dict | None) -> WanderConfig:
        raw = dict(raw or {})
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown WanderConfig keys: {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in raw.items()})


@dataclass(frozen=True)
class SliceTruth:
    """One simulated slice.

    ``time_s`` is seconds from the start of the track; ``arc_length_m`` is the
    true along-track position on ``trajectory_id`` (meters). ``state`` is the
    true WGS84 state (degrees, meters above the ellipsoid) and ``state_enu``
    the same point in the trajectory's local ENU frame (meters).
    ``cross_track_m`` (positive left of travel) and ``vertical_m`` (positive
    up) are its offsets from the trajectory. ``prediction`` is N1's ``x_hat_t``
    from the previous slice's true state (for slice 0, the trajectory point
    at the start arc length).
    """

    index: int
    time_s: float
    trajectory_id: str
    arc_length_m: float
    state: Waypoint
    state_enu: Point
    cross_track_m: float
    vertical_m: float
    attitude: Attitude
    prediction: Prediction

    @property
    def prediction_error_enu(self) -> np.ndarray:
        """``x_t - x_hat_t`` in the trajectory's ENU frame (meters)."""
        p = self.prediction.enu
        return np.array([self.state_enu.east - p.east, self.state_enu.north - p.north, self.state_enu.up - p.up])


def _ou_step(value: float, sigma: float, phi: float, rng: np.random.Generator) -> float:
    return phi * value + sigma * math.sqrt(1.0 - phi * phi) * float(rng.standard_normal())


def sample_track(
    trajectory: Trajectory,
    dt_s: float,
    wander: WanderConfig,
    tube_radius_m: float,
    vertical_containment_m: float,
    seed: int,
    start_arc_length_m: float = 0.0,
    max_slices: int | None = None,
) -> Iterator[SliceTruth]:
    """Yield slices every ``dt_s`` seconds until the end of ``trajectory`` (or ``max_slices``).

    Generator - one slice at a time. ``tube_radius_m``/``vertical_containment_m``
    parameterise N1's prior (from the scenario's CONOPS config); they do not
    clip the wander, so a draw can leave the tube, as a real flight can.
    Deterministic for a given ``seed``.
    """
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be > 0 seconds, got {dt_s}")
    rng = np.random.default_rng(seed)
    phi = math.exp(-dt_s / wander.correlation_time_s)
    frame = trajectory.local_frame

    # Start from the stationary distribution so the first slices are not special.
    cross = wander.cross_track_sigma_m * float(rng.standard_normal())
    vert = wander.vertical_sigma_m * float(rng.standard_normal())
    speed_err = wander.speed_sigma_frac * float(rng.standard_normal())
    s = min(max(start_arc_length_m, 0.0), trajectory.length)
    previous: Waypoint | None = None
    index = 0
    while max_slices is None or index < max_slices:
        on_track = trajectory.point_at(s)
        base = frame.to_enu(on_track.lat, on_track.lon, on_track.height)
        east_t, north_t, _ = trajectory.tangent_at(s)
        horiz = math.hypot(east_t, north_t) or 1.0
        left = (-north_t / horiz, east_t / horiz)  # unit left normal, ENU
        enu = Point(east=base.east + cross * left[0], north=base.north + cross * left[1], up=base.up + vert)
        ll = frame.to_wgs84(enu.east, enu.north, enu.up)
        state = Waypoint(lat=ll.lat, lon=ll.lon, height=ll.height, time=index * dt_s)

        if previous is None:
            prediction = predict_at(trajectory, s, tube_radius_m, vertical_containment_m)
        else:
            prediction = predict(trajectory, previous.lat, previous.lon, dt_s, tube_radius_m, vertical_containment_m)

        attitude = Attitude(
            roll_deg=wander.roll_sigma_deg * float(rng.standard_normal()),
            pitch_deg=wander.pitch_sigma_deg * float(rng.standard_normal()),
            yaw_deg=(trajectory.heading_at(s) + wander.yaw_sigma_deg * float(rng.standard_normal())) % 360.0,
        )
        yield SliceTruth(
            index=index,
            time_s=index * dt_s,
            trajectory_id=trajectory.id,
            arc_length_m=s,
            state=state,
            state_enu=enu,
            cross_track_m=cross,
            vertical_m=vert,
            attitude=attitude,
            prediction=prediction,
        )

        if s >= trajectory.length:
            return
        previous = state
        index += 1
        s = min(s + trajectory.speed_at(s) * (1.0 + speed_err) * dt_s, trajectory.length)
        cross = _ou_step(cross, wander.cross_track_sigma_m, phi, rng)
        vert = _ou_step(vert, wander.vertical_sigma_m, phi, rng)
        speed_err = _ou_step(speed_err, wander.speed_sigma_frac, phi, rng)
