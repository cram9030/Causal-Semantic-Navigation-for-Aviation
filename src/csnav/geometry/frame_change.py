"""Carrying horizontal vectors and covariances between two local ENU frames.

Kept apart from `csnav.geometry.local_frame` on purpose: that module is a DVC
dependency of the ground-truth build, so an edit there would mark the whole
label set stale.
"""

from __future__ import annotations

import numpy as np

from csnav.geometry.local_frame import LocalFrame


def horizontal_rotation(source: LocalFrame, target: LocalFrame, lat: float, lon: float, height: float = 0.0) -> np.ndarray:
    """2x2 matrix taking a horizontal ``(east, north)`` vector in ``source`` to ``target``, at one WGS84 point.

    Two tangent planes anchored apart have slightly different north
    directions (meridian convergence, about 1e-4 rad per km here). Use this
    to carry a direction or a covariance between them: ``v_t = R @ v_s`` and
    ``Sigma_t = R @ Sigma_s @ R.T``. ``lat``/``lon`` in degrees, ``height`` in
    meters above the WGS84 ellipsoid. Found with one-meter central
    differences, so it is exact to the frames' own accuracy.
    """
    p = source.to_enu(lat, lon, height)

    def in_target(de: float, dn: float) -> np.ndarray:
        ll = source.to_wgs84(p.east + de, p.north + dn, p.up)
        q = target.to_enu(ll.lat, ll.lon, ll.height)
        return np.array([q.east, q.north])

    east = (in_target(1.0, 0.0) - in_target(-1.0, 0.0)) / 2.0
    north = (in_target(0.0, 1.0) - in_target(0.0, -1.0)) / 2.0
    return np.column_stack([east, north])
