"""Perpendicular geometry of a road centerline seen from a point, local ENU.

Phase 3 plan §6.4-§6.5: a road's offset, normal and bearing are all measured at
one place, the foot of the perpendicular from the nadir point to the
centerline. The observed road (N3 Stage B) and the manifest road it is
compared with (expected features) both go through `line_foot`, so the two use
the same definitions and the same sign.

**Frame: local ENU, meters.** Every input and output here is ``(east, north)``
in one `csnav.geometry.local_frame.LocalFrame`; nothing accepts WGS84 degrees.

**Sign convention.** A centerline has no direction of travel, so its tangent is
oriented to give a bearing in ``[0, 180)`` degrees (clockwise from north).
The normal is that tangent turned 90 degrees counter-clockwise, and the offset
is ``normal . (foot - origin)``. A north-south road west of the origin has a
positive offset, east of it a negative one. Two descriptions ``(o, n)`` and
``(-o, -n)`` are the same line: `aligned_offset` puts one into the sign of
another's normal, which matters for roads whose bearing is close to 0/180.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

#: Vertices closer than this (meters) are the same point when deciding whether a part's end is free.
_JOIN_TOL_M = 1e-3


@dataclass(frozen=True)
class LineFoot:
    """Where the perpendicular from ``origin`` meets a centerline (ENU meters).

    ``point_enu`` is the foot; ``tangent_enu`` the unit direction there,
    oriented so ``bearing_deg`` (clockwise from north) lies in ``[0, 180)``;
    ``normal_enu`` the tangent turned 90 degrees counter-clockwise.
    ``offset_m`` is ``normal . (foot - origin)``, the signed perpendicular
    distance; ``distance_m`` the unsigned distance from ``origin`` to the foot.
    ``extended`` is true when the foot lies past a free end of the centerline,
    on the straight continuation of its last segment.
    """

    point_enu: np.ndarray
    tangent_enu: np.ndarray
    normal_enu: np.ndarray
    bearing_deg: float
    offset_m: float
    distance_m: float
    extended: bool


def axial_bearing_deg(direction_enu: Sequence[float]) -> float:
    """Bearing of an ENU direction ``(de, dn)`` in degrees clockwise from north, modulo 180."""
    de, dn = float(direction_enu[0]), float(direction_enu[1])
    return math.degrees(math.atan2(de, dn)) % 180.0


def bearing_deg(direction_enu: Sequence[float]) -> float:
    """Bearing of an ENU direction ``(de, dn)`` in degrees clockwise from north, in ``[0, 360)``."""
    de, dn = float(direction_enu[0]), float(direction_enu[1])
    return math.degrees(math.atan2(de, dn)) % 360.0


def axial_difference_deg(a_deg: float, b_deg: float) -> float:
    """Signed difference ``a - b`` of two axial bearings (degrees, period 180), in ``[-90, 90)``."""
    return (a_deg - b_deg + 90.0) % 180.0 - 90.0


def _oriented(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """``(tangent, normal, bearing)`` for a nonzero ENU direction, tangent flipped into bearing ``[0, 180)``."""
    beta = axial_bearing_deg(direction)
    rad = math.radians(beta)
    tangent = np.array([math.sin(rad), math.cos(rad)])
    normal = np.array([-tangent[1], tangent[0]])
    return tangent, normal, beta


def _free_ends(parts: list[np.ndarray]) -> list[tuple[bool, bool]]:
    """For each part, whether its first and last vertices are free ends (not shared with another part)."""
    ends = [(p[0], p[-1]) for p in parts]
    out = []
    for i, (first, last) in enumerate(ends):
        others = [v for j, pair in enumerate(ends) if j != i for v in pair]
        out.append(tuple(all(np.linalg.norm(end - o) > _JOIN_TOL_M for o in others) for end in (first, last)))
    return out


def line_foot(parts_enu: Sequence[np.ndarray], origin_enu: Sequence[float], extend: bool = True) -> LineFoot | None:
    """The perpendicular foot from ``origin_enu`` on a centerline given as ENU parts (meters).

    ``parts_enu`` are ``(M, 2)`` arrays of ``(east, north)`` vertices, one per
    part of a (multi-)linestring, all in the same ENU frame as
    ``origin_enu``. The closest point over every segment is taken. When it is
    a free end and ``extend`` is true, the foot moves onto the straight
    continuation of that end's segment, so a road whose visible stretch stops
    short of the origin still has a perpendicular offset. Returns ``None`` if
    no part has two distinct vertices.
    """
    origin = np.asarray(origin_enu, dtype=float)[:2]
    parts = [np.asarray(p, dtype=float).reshape(-1, 2) for p in parts_enu]
    parts = [p for p in parts if len(p) >= 2]
    if not parts:
        return None
    free = _free_ends(parts)
    best: tuple[float, np.ndarray, np.ndarray, bool] | None = None
    for part, (free_first, free_last) in zip(parts, free):
        a, b = part[:-1], part[1:]
        d = b - a
        length2 = np.einsum("ij,ij->i", d, d)
        valid = length2 > 0.0
        if not valid.any():
            continue
        a, d, length2 = a[valid], d[valid], length2[valid]
        t = np.einsum("ij,ij->i", origin - a, d) / length2
        tc = np.clip(t, 0.0, 1.0)
        points = a + tc[:, None] * d
        dist = np.linalg.norm(points - origin, axis=1)
        i = int(np.argmin(dist))
        last = len(a) - 1
        extended = False
        if extend and ((i == 0 and t[i] < 0.0 and free_first) or (i == last and t[i] > 1.0 and free_last)):
            points[i] = a[i] + t[i] * d[i]
            dist[i] = float(np.linalg.norm(points[i] - origin))
            extended = True
        if best is None or dist[i] < best[0]:
            best = (float(dist[i]), points[i].copy(), d[i], extended)
    if best is None:
        return None
    distance, foot, direction, extended = best
    tangent, normal, beta = _oriented(direction)
    return LineFoot(
        point_enu=foot,
        tangent_enu=tangent,
        normal_enu=normal,
        bearing_deg=beta,
        offset_m=float(normal @ (foot - origin)),
        distance_m=distance,
        extended=extended,
    )


def aligned_offset(offset_m: float, normal_enu: Sequence[float], reference_normal_enu: Sequence[float]) -> float:
    """``offset_m`` (measured along ``normal_enu``) expressed along ``reference_normal_enu``'s sign (meters)."""
    return offset_m if float(np.dot(normal_enu, reference_normal_enu)) >= 0.0 else -offset_m


def perpendicular_distances(points_enu: np.ndarray, parts_enu: Sequence[np.ndarray]) -> np.ndarray:
    """Unsigned distance (m) from each ``(N, 2)`` ENU point to the nearest segment of a centerline (no extension)."""
    pts = np.asarray(points_enu, dtype=float).reshape(-1, 2)
    best = np.full(len(pts), np.inf)
    for part in parts_enu:
        part = np.asarray(part, dtype=float).reshape(-1, 2)
        for a, b in pairwise(part):
            d = b - a
            length2 = float(d @ d)
            if length2 == 0.0:
                continue
            t = np.clip((pts - a) @ d / length2, 0.0, 1.0)
            best = np.minimum(best, np.linalg.norm(a + t[:, None] * d - pts, axis=1))
    return best
