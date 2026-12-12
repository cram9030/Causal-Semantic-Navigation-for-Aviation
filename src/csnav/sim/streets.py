"""Synthetic street network for tests and demos (no CSJ access needed).

A rotated grid of streets around a WGS84 origin, plus an optional diagonal
avenue, written as `StreetSegment`s exactly as the CSJ client would return
them: each logical street is split into one row per block (as CSJ splits at
every cross street), the rows share ``STREETMASTERID``/``STREETNAME``/``FOCWIDTH``
(feet) so the ground-truth rasterizer and manifest chaining treat them as one
street, and widths vary from street to street so identity is not trivially
ambiguous. Geometry is built in a local ENU frame at the origin (meters) and
converted to WGS84 for output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from csnav.data.arcgis.streets import StreetSegment
from csnav.geometry.local_frame import LocalFrame


@dataclass(frozen=True)
class GridSpec:
    """Grid parameters. Lengths in meters, angles in degrees (clockwise from north), widths in feet.

    ``half_extent_m`` is the half-size of the square the grid covers;
    ``block_m`` the street spacing; ``rotation_deg`` turns the whole grid;
    ``widths_ft`` is cycled over streets (a seeded shuffle picks the order).
    ``diagonal`` adds one avenue at ``diagonal_deg`` through the origin.
    """

    half_extent_m: float = 600.0
    block_m: float = 120.0
    rotation_deg: float = 12.0
    widths_ft: tuple[float, ...] = (30.0, 36.0, 40.0, 48.0, 60.0)
    diagonal: bool = True
    diagonal_deg: float = 52.0
    diagonal_width_ft: float = 56.0
    seed: int = 0


def _split_line(
    a: np.ndarray, b: np.ndarray, cuts: list[float]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pieces of segment ``a -> b`` between sorted fractional ``cuts`` in (0, 1)."""
    fractions = [0.0, *cuts, 1.0]
    return [(a + (b - a) * f0, a + (b - a) * f1) for f0, f1 in pairwise(fractions)]


def synthetic_streets(origin_lat: float, origin_lon: float, spec: GridSpec = GridSpec()) -> list[StreetSegment]:  # noqa: B008
    """The grid as CSJ-like `StreetSegment`s in WGS84 (one row per street per block)."""
    frame = LocalFrame(origin_lat=origin_lat, origin_lon=origin_lon)
    rng = np.random.default_rng(spec.seed)
    rot = math.radians(spec.rotation_deg)
    # Grid axes in ENU: "avenue" direction (north rotated clockwise) and "street" direction.
    ax_n = np.array([math.sin(rot), math.cos(rot)])
    ax_e = np.array([math.cos(rot), -math.sin(rot)])
    h = spec.half_extent_m
    offsets = np.arange(-h + spec.block_m / 2.0, h, spec.block_m)
    n_lines = 2 * len(offsets)
    widths = [spec.widths_ft[i % len(spec.widths_ft)] for i in rng.permutation(n_lines)]
    # Cut each line where the perpendicular family crosses it (block boundaries).
    cuts = [float((o + h) / (2 * h)) for o in offsets]

    segments: list[StreetSegment] = []
    object_id = 1
    line_no = 0

    def emit(a: np.ndarray, b: np.ndarray, name: str, master: str, width_ft: float, line_cuts: list[float]) -> None:
        nonlocal object_id
        for p0, p1 in _split_line(a, b, line_cuts):
            parts = []
            for p in (p0, p1):
                ll = frame.to_wgs84(float(p[0]), float(p[1]))
                parts.append((ll.lon, ll.lat))
            segments.append(
                StreetSegment(
                    object_id=object_id,
                    parts=(tuple(parts),),
                    attributes={"FOCWIDTH": width_ft, "STREETNAME": name, "STREETMASTERID": master},
                )
            )
            object_id += 1

    for family, (along, across, label) in enumerate(((ax_n, ax_e, "Ave"), (ax_e, ax_n, "St"))):
        for k, off in enumerate(offsets):
            a = across * off - along * h
            b = across * off + along * h
            emit(a, b, f"{k + 1}{'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[family]} {label}", f"M{family}{k:03d}",
                 widths[line_no], cuts)  # fmt: skip
            line_no += 1
    if spec.diagonal:
        d = math.radians(spec.diagonal_deg)
        direction = np.array([math.sin(d), math.cos(d)])
        a, b = -direction * h, direction * h
        emit(a, b, "Diagonal Blvd", "MDIAG", spec.diagonal_width_ft, [0.25, 0.5, 0.75])
    return segments
