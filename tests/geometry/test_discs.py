"""How much of a disc lies under others."""

from __future__ import annotations

import math

import pytest

from csnav.geometry.discs import disc_covered_shares


def test_covered_shares():
    d, r = 6.0, 5.0  # two equal circles this far apart share a lens
    lens = 2 * r * r * math.acos(d / (2 * r)) - d / 2 * math.sqrt(4 * r * r - d * d)
    got = disc_covered_shares([(0.0, 0.0), (d, 0.0), (100.0, 0.0)], [r, r, r])
    assert got == pytest.approx((lens / (math.pi * r * r),) * 2 + (0.0,), abs=0.005)
    # Inside another: all of the small one, a share of the large one. Two others over the same place count once.
    assert disc_covered_shares([(0.0, 0.0), (1.0, 0.0), (1.0, 0.0)], [10.0, 2.0, 2.0]) == pytest.approx((0.04, 1.0, 1.0), abs=0.005)
    assert list(disc_covered_shares([], [])) == []
