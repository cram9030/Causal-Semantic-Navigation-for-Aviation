"""Where the GEOID18 grid is installed, for the tests that need it (``uv run pyproj sync --file us_noaa_g2018u0``)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pyproj import datadir

from csnav.geometry.vertical import GEOID18_GRID


def grid_path() -> Path | None:
    for d in [datadir.get_user_data_dir(), *datadir.get_data_dir().split(":")]:
        p = Path(d) / GEOID18_GRID
        if p.exists():
            return p
    return None


needs_grid = pytest.mark.skipif(grid_path() is None, reason=f"{GEOID18_GRID} not installed (pyproj sync)")
