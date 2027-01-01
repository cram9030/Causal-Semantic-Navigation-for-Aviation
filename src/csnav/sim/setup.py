"""The simulation's scenario and ground, read from ``params.yaml`` the same way by every stage that uses them."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from csnav.data.lidar import DemRaster
from csnav.geometry.vertical import (
    Navd88ToWgs84,
    OrthometricGround,
    VerticalDatumConfig,
)
from csnav.trajectory.config import Scenario, load_scenario


def sim_scenario(raw: Mapping[str, Any], root: Path) -> Scenario:
    """``causal_model.sim.scenario``, with ``causal_model.sim.tube_radius_m`` (meters) in place of its own unless that is null."""
    sim = raw["causal_model"]["sim"]
    scenario, radius = load_scenario(root / sim["scenario"]), sim["tube_radius_m"]
    return scenario if radius is None else scenario.with_tube_radius(float(radius))


def dem_ground(raw: Mapping[str, Any], dem: Path) -> OrthometricGround:
    """WGS84 ellipsoidal ground heights (meters) from the archived NAVD88 DEM, converted with ``vertical_datum``."""
    converter = Navd88ToWgs84(VerticalDatumConfig.from_dict(raw.get("vertical_datum")))
    return OrthometricGround(DemRaster.open(dem).orthometric_height_m, converter)
