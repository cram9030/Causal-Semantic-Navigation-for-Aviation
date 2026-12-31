"""N1 Predict: the deterministic constant-velocity prediction of the next state.

Plan reference: ``docs/phase3_feature_extraction_plan.md`` §6.2, and
CLAUDE.md core decision 5 (``Predict x(t)`` is deterministic, never fitted).

The aircraft is taken to fly as planned for one step, from where it was
estimated to be. With ``x_{t-1}`` the previous estimate, ``tau`` the active
trajectory (ENU meters along its arc length) and ``dt`` in seconds:

    s_{t-1} = Pi_tau(x_{t-1})                        (closest arc length, m)
    s_t     = s_{t-1} + v_tau(s_{t-1}) * dt          (scheduled speed, m/s)
    x_hat_t = x_{t-1} + (tau(s_t) - tau(s_{t-1}))    (velocity times time)

On a straight leg the last term is the planned velocity times ``dt``, in all
three axes. The estimate is not pulled onto the trajectory: an offset to the
side or in height is kept, because any point inside the tube is a valid state.
The arc length only says how fast and which way the plan flies here, and the
prior covariance is set by the CONOPS containment, not fitted:
``sigma_lat = r_tube / 2.448`` (95 % of a 2-D Gaussian inside the tube radius)
and ``sigma_v = r_vert / 1.960`` (95 % two-sided vertically). The arc length
``s_t`` is carried explicitly (core decision 5): it also picks the trajectory
window, and so the pinned manifest, that the next slice reads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from csnav.geometry.local_frame import Point
from csnav.trajectory.trajectory import Trajectory
from csnav.trajectory.waypoints import Waypoint

#: sqrt of the 95 % quantile of chi-square with 2 degrees of freedom.
CHI2_2_95_SQRT = math.sqrt(5.991464547107979)
#: Two-sided 95 % standard-normal quantile.
Z_95 = 1.959963984540054
#: Two-sided 90 % standard-normal quantile.
Z_90 = 1.6448536269514722


@dataclass(frozen=True)
class Prediction:
    """N1's output for one slice.

    ``arc_length_m`` is ``s_t``, progress along ``trajectory_id`` (meters);
    the prediction itself need not lie on the trajectory. ``waypoint`` is
    ``x_hat_t`` in WGS84 (degrees; height in meters above the ellipsoid; time
    in seconds). ``enu`` is the same point in the trajectory's local ENU frame
    (meters). ``covariance_enu`` is the 3x3 prior covariance in that frame
    (m^2), diagonal ``(sigma_lat^2, sigma_lat^2, sigma_v^2)``. ``heading_deg``
    is the trajectory's ground-track heading at ``s_t`` (clockwise from north).
    """

    trajectory_id: str
    arc_length_m: float
    waypoint: Waypoint
    enu: Point
    covariance_enu: np.ndarray
    heading_deg: float
    sigma_lat_m: float
    sigma_v_m: float


def prior_sigmas(tube_radius_m: float, vertical_containment_m: float) -> tuple[float, float]:
    """``(sigma_lat, sigma_v)`` in meters from the 95 % tube radius and vertical containment."""
    if tube_radius_m <= 0.0 or vertical_containment_m <= 0.0:
        raise ValueError("tube radius and vertical containment must be > 0 meters")
    return tube_radius_m / CHI2_2_95_SQRT, vertical_containment_m / Z_95


def predict_at(
    trajectory: Trajectory, arc_length_m: float, tube_radius_m: float, vertical_containment_m: float
) -> Prediction:
    """The prediction located at arc length ``arc_length_m`` (meters, clamped to the trajectory)."""
    s = min(max(arc_length_m, 0.0), trajectory.length)
    wp = trajectory.point_at(s)
    enu = trajectory.local_frame.to_enu(wp.lat, wp.lon, wp.height)
    sigma_lat, sigma_v = prior_sigmas(tube_radius_m, vertical_containment_m)
    return Prediction(
        trajectory_id=trajectory.id,
        arc_length_m=s,
        waypoint=wp,
        enu=enu,
        covariance_enu=np.diag([sigma_lat**2, sigma_lat**2, sigma_v**2]),
        heading_deg=trajectory.heading_at(s),
        sigma_lat_m=sigma_lat,
        sigma_v_m=sigma_v,
    )


def predict(
    trajectory: Trajectory, previous: Waypoint, dt_s: float, tube_radius_m: float, vertical_containment_m: float
) -> Prediction:
    """N1: the estimate ``previous`` (WGS84) moved by what ``trajectory`` plans for the next ``dt_s`` seconds.

    A leg with no scheduled duration (speed 0) holds position, as does the end
    of the trajectory. ``tube_radius_m`` and ``vertical_containment_m`` come
    from the scenario's CONOPS config, never a constant (core decision 4).
    """
    if dt_s < 0.0:
        raise ValueError(f"dt_s must be >= 0 seconds, got {dt_s}")
    s_prev = trajectory.project(previous.lat, previous.lon)
    planned = predict_at(
        trajectory, s_prev + trajectory.speed_at(s_prev) * dt_s, tube_radius_m, vertical_containment_m
    )
    frame, start = trajectory.local_frame, trajectory.point_at(s_prev)
    before = frame.to_enu(start.lat, start.lon, start.height)
    at = frame.to_enu(previous.lat, previous.lon, previous.height)
    to = planned.enu
    enu = Point(at.east + to.east - before.east, at.north + to.north - before.north, at.up + to.up - before.up)
    ll = frame.to_wgs84(enu.east, enu.north, enu.up)
    return replace(planned, enu=enu, waypoint=Waypoint(ll.lat, ll.lon, ll.height, planned.waypoint.time))
