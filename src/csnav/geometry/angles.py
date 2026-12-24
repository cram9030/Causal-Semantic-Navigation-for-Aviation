"""Circular helpers for directions in degrees (any frame: the caller says what zero and positive mean)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def merge_bearings(bearings_deg: Sequence[float], merge_deg: float) -> tuple[float, ...]:
    """Directions (degrees) with any run of neighbours closer than ``merge_deg`` replaced by its circular mean."""
    ordered = sorted(b % 360.0 for b in bearings_deg)
    if len(ordered) < 2:
        return tuple(ordered)
    gaps = [(ordered[(i + 1) % len(ordered)] - b) % 360.0 for i, b in enumerate(ordered)]
    start = int(np.argmax(gaps)) + 1  # cut the circle at its widest gap, so no group wraps around
    groups: list[list[float]] = []
    for i in range(len(ordered)):
        b = ordered[(start + i) % len(ordered)]
        if groups and (b - groups[-1][-1]) % 360.0 < merge_deg:
            groups[-1].append(b)
        else:
            groups.append([b])
    means = []
    for group in groups:
        if len(group) == 1:
            means.append(group[0])
            continue
        rad = np.radians(group)
        means.append(math.degrees(math.atan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)
    return tuple(sorted(means))
