"""Discs on the ground (local ENU meters)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import shapely
from shapely.geometry import Point


def disc_covered_shares(centers_enu: Sequence[np.ndarray], radii_m: Sequence[float]) -> list[float]:
    """Share of each disc's area lying under the other discs, in ``[0, 1]``. Centers ``(east, north)`` and radii in meters."""
    discs = [Point(float(c[0]), float(c[1])).buffer(r) for c, r in zip(centers_enu, radii_m, strict=True)]
    tree = shapely.STRtree(discs)
    out = []
    for i, disc in enumerate(discs):
        others = [discs[k] for k in tree.query(disc) if k != i]
        out.append(float(disc.intersection(shapely.union_all(others)).area / disc.area) if others else 0.0)
    return out
