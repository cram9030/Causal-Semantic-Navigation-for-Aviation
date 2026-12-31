"""A detected centerline laid on a mapped one, local ENU.

The slice solver reads its position measurement at the detection's middle, and
the noise it assumes is measured at the same place: both use this module, so
the fitted noise is the noise of what the solver measures.

**Frame: local ENU, meters.** Every line is an ``(M, 2)`` array of ``(east,
north)`` points in one frame; nothing accepts WGS84 degrees.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Point

from csnav.geometry.polyline import axial_difference_deg, line_foot


def line_middle(line_enu: np.ndarray) -> np.ndarray:
    """The point halfway along a centerline (ENU meters)."""
    return np.array(LineString(line_enu).interpolate(0.5, normalized=True).coords[0])


@dataclass(frozen=True)
class LineError:
    """A detection against the mapped road, at the detection's middle.

    ``offset_m`` is detected minus mapped position along the mapped road's
    normal (`csnav.geometry.polyline` gives its sign), meters.
    ``bearing_error_deg`` is detected minus mapped, in ``[-90, 90)``.
    """

    offset_m: float
    bearing_error_deg: float


def line_error(line_enu: np.ndarray, mapped_enu: Sequence[np.ndarray]) -> LineError | None:
    """``line_enu`` against the parts of one mapped centerline; ``None`` when either has no length."""
    middle = line_middle(line_enu)
    own, true = line_foot([line_enu], middle), line_foot(mapped_enu, middle)
    if own is None or true is None:
        return None
    return LineError(-true.offset_m, axial_difference_deg(own.bearing_deg, true.bearing_deg))


def rows_under(track_enu: np.ndarray, rows: Mapping[str, Iterable[np.ndarray]]) -> dict[str, float]:
    """Meters of each CSJ row lying under a detection.

    ``track_enu`` is the detection's centerline where it truly is, ``rows`` the
    centerline parts of the rows of its true street in the same ENU frame.
    """
    track = LineString(track_enu)
    out = {}
    for row, parts in rows.items():
        covered = 0.0
        for part in parts:
            ends = [track.project(Point(p)) for p in (part[0], part[-1])]
            covered += abs(ends[1] - ends[0])
        out[row] = covered
    return out
