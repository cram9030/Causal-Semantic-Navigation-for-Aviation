"""Shared synthetic world for the slice tests: a street grid, a camera, a manifest built from the grid.

Tests may use the simulator to make truth; the runtime modules under test may not
(`tests/test_architecture.py`).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest
from shapely.geometry import box

from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.streets import street_width_m
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.geometry.camera import Attitude, Camera
from csnav.geometry.fov import FieldOfView
from csnav.geometry.local_frame import LocalFrame
from csnav.scene_graph.predict import CHI2_2_95_SQRT, Prediction
from csnav.sim.frames import StreetIndex, camera_view, render_label_frame
from csnav.sim.streets import GridSpec, synthetic_streets
from csnav.trajectory.manifest import (
    LandmarkManifest,
    ManifestIntersection,
    ManifestLandmark,
)
from csnav.trajectory.trajectory import TrajectoryWindow
from csnav.trajectory.waypoints import Waypoint

LAT0, LON0 = 37.3382, -121.8863
CAM = Camera(FieldOfView(horizontal_deg=60.0, vertical_deg=45.0), image_width_px=640, image_height_px=459)
GROUND_M = 10.0  # WGS84 ellipsoidal ground height of the synthetic world
TUBE_M = 60.0
SIGMA_V_M = 10.0
WORLD = LocalFrame(LAT0, LON0)


class FlatGround:
    """`EllipsoidalGround` at one height (meters above the WGS84 ellipsoid)."""

    def __init__(self, height_m: float) -> None:
        self.height_m = height_m

    def ellipsoidal_height_m(self, lon: float, lat: float) -> float | None:
        return self.height_m


def waypoint(east: float, north: float, height: float) -> Waypoint:
    """A WGS84 waypoint at ENU (east, north) meters from the grid origin, ``height`` above the ellipsoid."""
    ll = WORLD.to_wgs84(east, north)
    return Waypoint(ll.lat, ll.lon, height)


def prediction(wp: Waypoint, tube_m: float = TUBE_M) -> Prediction:
    """An N1-like prediction at ``wp`` with the isotropic prior of a ``tube_m`` tube."""
    s_lat = tube_m / CHI2_2_95_SQRT
    cov = np.diag([s_lat**2, s_lat**2, SIGMA_V_M**2])
    return Prediction("synthetic", 0.0, wp, WORLD.to_enu(wp.lat, wp.lon, wp.height), cov, 0.0, s_lat, SIGMA_V_M)


def render(truth: Waypoint, attitude: Attitude, streets):
    """Ideal camera-frame label at the true state (the simulator, test side only)."""
    return render_label_frame(GroundTruthBuilder(), StreetIndex(streets), camera_view(CAM, truth, attitude, GROUND_M))


def manifest_from(streets, tube_m: float = TUBE_M) -> LandmarkManifest:
    """A pinned-manifest stand-in over the whole grid, junctions where >= 2 rows share an end.

    Every grid row ends at the next crossing (no diagonal), so each row at a
    junction is one leg.
    """
    roads = tuple(
        ManifestLandmark(str(s.object_id), s.parts, 0.0, street_width_m(s.attributes), s.attributes.get("STREETNAME"))
        for s in streets
    )
    ends: dict[tuple[float, float], list[str]] = defaultdict(list)
    for s in streets:
        for vertex in (s.parts[0][0], s.parts[-1][-1]):
            ends[(round(vertex[0], 7), round(vertex[1], 7))].append(str(s.object_id))
    junctions = tuple(ManifestIntersection(lat, lon, tuple(ids), legs=len(ids), radius_m=8.0) for (lon, lat), ids in ends.items() if len(ids) >= 2)
    lons = [p[0] for s in streets for p in s.parts[0]]
    lats = [p[1] for s in streets for p in s.parts[0]]
    extent = Extent(min(lons), min(lats), max(lons), max(lats))
    window = TrajectoryWindow("synthetic", 0, 0.0, 1000.0, 0.0, 100.0)
    footprint = box(extent.xmin, extent.ymin, extent.xmax, extent.ymax)
    return LandmarkManifest(window, tube_m, 400.0, 300.0, extent, footprint, roads, junctions)


@pytest.fixture(scope="session")
def grid_streets():
    return synthetic_streets(LAT0, LON0, GridSpec(half_extent_m=500.0, block_m=110.0, rotation_deg=0.0, diagonal=False))


@pytest.fixture(scope="session")
def grid_manifest(grid_streets):
    return manifest_from(grid_streets)
