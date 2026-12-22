"""Junctions between CSJ street centerlines, their disc radius and their legs (local ENU meters).

This module owns the rules for what a CSJ junction is and how many legs it
has. The manifest builder (`csnav.trajectory.manifest_builder`) derives its
intersections here, and the calibration reference
(`csnav.segmentation.reference`) counts true legs with `leg_bearings`, so the
manifest's ``L_j`` and the reference Stage A is calibrated against are one rule:

1. **Same street, one run.** CSJ gives a street a new ``OBJECTID`` at a split
   even where nothing about the street changes. Rows with the same
   ``STREETMASTERID``, name and width (and default-width status) that meet end
   to end are chained into one run (`chain_runs`).
2. **A junction needs two runs.** Crossing points within ``intersection_snap_m``
   of each other are one junction (union-find over the raw points, so the
   result does not depend on order). A junction whose segments all belong to
   one run is where a street was split and nothing crosses it: it is dropped.
3. **The disc.** A junction's radius is ``intersection_radius_m``, or half the
   widest road meeting there if that is larger (`StreetRules.junction_radius_m`).
4. **Legs** are the directions in which the runs meeting at the junction cross
   the disc's edge, with directions closer than `LEG_MERGE_DEG` merged
   (`leg_bearings`): a street that ends there adds one, a street that runs
   straight through it (one segment, unsplit) adds two, a stub that stays
   inside the disc adds none.

The settings are `StreetRules`, read from ``params.yaml``'s ``ground_truth:``
block (`StreetRules.from_params`) by every script that builds labels,
manifests or references, so they cannot drift apart.

**One copy remains.** `chain_runs`, `cluster_points`, the merge key, the disc
radius and the default settings repeat ``csnav.data.ground_truth.rasterize``
(``_chain_runs``, ``_derive_intersections``, ``_intersection_radius``, the key in
``GroundTruthBuilder.build_shapes_enu``). That module is a dependency of the
label-building DVC stage, which re-rasterizes every tile when it changes, and
it imports ``csnav.trajectory``, which imports the manifest builder.
``tests/data/test_street_topology.py`` checks that both give the same junctions
and radii; move the label builder onto this module the next time it has to
change anyway.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.strtree import STRtree

from csnav.data.arcgis.streets import street_master_id, street_name, street_width_m
from csnav.geometry import shapes
from csnav.geometry.angles import merge_bearings
from csnav.geometry.polyline import bearing_deg

LineGeom = LineString | MultiLineString

#: Width (meters) of a road whose ``FOCWIDTH`` is missing or not positive. The
#: label builder's ``DEFAULT_WIDTH_M``; ``params.yaml`` ``ground_truth.default_width_m``.
DEFAULT_WIDTH_M = 6.0
#: Smallest junction disc radius (meters). The label builder's
#: ``DEFAULT_INTERSECTION_RADIUS_M``; ``ground_truth.intersection_radius_m``.
DEFAULT_INTERSECTION_RADIUS_M = 3.0
#: Two crossing points closer than this (meters) are one junction, and two rows
#: of one street whose ends are this close chain into one run. The label
#: builder's ``DEFAULT_INTERSECTION_SNAP_M``; ``ground_truth.intersection_snap_m``.
DEFAULT_INTERSECTION_SNAP_M = 2.0
#: Two directions leaving a junction closer than this (degrees) are one leg:
#: centerlines of one physical leg digitized as separate CSJ rows.
LEG_MERGE_DEG = 15.0
#: Segments per quarter circle of the disc whose edge the legs cross.
_DISC_QUAD_SEGS = 32


@dataclass(frozen=True)
class StreetRules:
    """The settings every junction, disc and road width is derived with. Lengths in meters.

    Build it from ``params.yaml`` with `from_params`, never from the defaults,
    in any script whose output must agree with the labels.
    """

    default_width_m: float = DEFAULT_WIDTH_M
    intersection_radius_m: float = DEFAULT_INTERSECTION_RADIUS_M
    intersection_snap_m: float = DEFAULT_INTERSECTION_SNAP_M

    def __post_init__(self) -> None:
        for name in ("default_width_m", "intersection_radius_m", "intersection_snap_m"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0 meters, got {getattr(self, name)}")

    @classmethod
    def from_params(cls, ground_truth: Mapping[str, Any]) -> StreetRules:
        """From ``params.yaml``'s ``ground_truth:`` block (the keys of this class's fields)."""
        return cls(**{name: float(ground_truth[name]) for name in
                      ("default_width_m", "intersection_radius_m", "intersection_snap_m")})  # fmt: skip

    def builder_kwargs(self) -> dict[str, float]:
        """Keyword arguments for ``GroundTruthBuilder``: the label builder with these settings."""
        return {"default_width_m": self.default_width_m, "intersection_radius_m": self.intersection_radius_m,
                "intersection_snap_m": self.intersection_snap_m}  # fmt: skip

    def road_width_m(self, attributes: Mapping[str, Any]) -> float:
        """The width (meters) a row is drawn at: ``FOCWIDTH`` in meters, or the default when missing."""
        width = street_width_m(dict(attributes))
        return self.default_width_m if width is None or width <= 0.0 else float(width)

    def junction_radius_m(self, widths_m: Iterable[float]) -> float:
        """Disc radius (meters): ``intersection_radius_m``, or half the widest road meeting there if larger."""
        return max(self.intersection_radius_m, max(widths_m, default=0.0) / 2.0)


@dataclass(frozen=True)
class Junction:
    """One junction, local ENU.

    ``east``/``north`` in meters (the mean of its crossing points);
    ``segment_ids`` the CSJ segments meeting there, sorted; ``radius_m`` the
    disc's radius; ``leg_bearings_deg`` the directions (degrees clockwise from
    north, ascending) in which the roads leave the disc; ``legs`` their number.
    """

    east: float
    north: float
    segment_ids: tuple[str, ...]
    radius_m: float
    leg_bearings_deg: tuple[float, ...]

    @property
    def legs(self) -> int:
        """Number of legs."""
        return len(self.leg_bearings_deg)


def merge_key(attributes: Mapping[str, Any]) -> tuple[Hashable, ...] | None:
    """Which rows may chain into one run: ``(master id, width or None, default width used, name)``.

    ``None`` when the row has no ``STREETMASTERID``: it is its own run. A
    missing or non-positive ``FOCWIDTH`` counts as "default width", the same
    grouping the label builder makes after it substitutes its default width.
    """
    master = street_master_id(dict(attributes))
    if master is None:
        return None
    width = street_width_m(dict(attributes))
    default_used = width is None or width <= 0.0
    return (master, None if default_used else float(width), default_used, street_name(dict(attributes)))


def _endpoints(line: LineString) -> tuple[tuple[float, float], tuple[float, float]]:
    coords = list(line.coords)
    return coords[0], coords[-1]


def _reversed(line: LineString) -> LineString:
    return LineString(list(line.coords)[::-1])


def _close(a: tuple[float, float], b: tuple[float, float], tolerance: float) -> bool:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= tolerance**2


def chain_runs(items: Sequence[tuple[int, LineString]], snap: float) -> list[tuple[list[int], LineString]]:
    """Group same-key centerlines (ENU meters) into end-to-end chains whose ends meet within ``snap`` meters.

    ``items`` are ``(index, line)`` pairs that already share one `merge_key`.
    Greedy nearest-endpoint extension, as in the label builder: a fork under
    one key is not chased past the first extension, so the rest comes back as
    its own run. Returns ``(member indices, merged line)`` per run, including
    single-member runs.
    """
    remaining = list(items)
    runs: list[tuple[list[int], LineString]] = []
    while remaining:
        index, line = remaining.pop()
        members = [index]
        run = line
        extended = True
        while extended and remaining:
            extended = False
            start, end = _endpoints(run)
            for position, (other_index, other) in enumerate(remaining):
                other_start, other_end = _endpoints(other)
                if _close(end, other_start, snap):
                    run = LineString(list(run.coords) + list(other.coords)[1:])
                elif _close(end, other_end, snap):
                    run = LineString(list(run.coords) + list(_reversed(other).coords)[1:])
                elif _close(start, other_end, snap):
                    run = LineString(list(other.coords) + list(run.coords)[1:])
                elif _close(start, other_start, snap):
                    run = LineString(list(_reversed(other).coords) + list(run.coords)[1:])
                else:
                    continue
                members.append(other_index)
                remaining.pop(position)
                extended = True
                break
        runs.append((members, run))
    return runs


def street_runs(
    lines_enu: Sequence[LineGeom], keys: Sequence[Hashable | None], snap: float
) -> tuple[list[int], list[LineGeom]]:
    """``(run index per line, run geometry per run)``, ENU meters.

    A line with no key, or that is not a single `LineString`, is its own run.
    """
    if len(lines_enu) != len(keys):
        raise ValueError("lines_enu and keys must have the same length")
    run_of = [-1] * len(lines_enu)
    geometries: list[LineGeom] = []
    by_key: dict[Hashable, list[tuple[int, LineString]]] = {}
    for index, (line, key) in enumerate(zip(lines_enu, keys, strict=True)):
        if key is None or not isinstance(line, LineString):
            run_of[index] = len(geometries)
            geometries.append(line)
        else:
            by_key.setdefault(key, []).append((index, line))
    for items in by_key.values():
        for members, merged in chain_runs(items, snap):
            for member in members:
                run_of[member] = len(geometries)
            geometries.append(merged)
    return run_of, geometries


def cluster_points(points_enu: np.ndarray, snap: float) -> list[list[int]]:
    """Indices of ``(N, 2)`` ENU points (meters) grouped by the transitive closure of "within ``snap`` meters"."""
    n = len(points_enu)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if n > 1:
        for i, j in cKDTree(points_enu).query_pairs(snap):
            root_i, root_j = find(int(i)), find(int(j))
            if root_i != root_j:
                parent[root_j] = root_i
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def leg_bearings(
    runs: Iterable[LineGeom], centre_enu: Sequence[float], radius_m: float, merge_deg: float = LEG_MERGE_DEG
) -> tuple[float, ...]:
    """Directions (degrees clockwise from north, ascending) in which ``runs`` cross a disc's edge, ENU meters.

    ``runs`` are the whole centerlines of the roads meeting at the junction, one
    per road (a street chained into one run, not its CSJ rows), so a row that
    ends inside the disc still counts if its street carries on. Crossings
    closer than ``merge_deg`` are one leg.
    """
    centre = np.asarray(centre_enu, dtype=float)
    edge = Point(float(centre[0]), float(centre[1])).buffer(radius_m, quad_segs=_DISC_QUAD_SEGS).exterior
    exits = [p for line in runs for p in shapes.point_parts(line.intersection(edge))]
    return merge_bearings([bearing_deg((p.x - centre[0], p.y - centre[1])) for p in exits], merge_deg)


def derive_junctions(
    lines_enu: Sequence[LineGeom],
    segment_ids: Sequence[str],
    attributes: Sequence[Mapping[str, Any]],
    rules: StreetRules,
    within: Polygon | None = None,
) -> list[Junction]:
    """Junctions between centerlines (ENU meters), by the rules in this module's docstring.

    ``lines_enu`` are whole centerlines, not clipped to a region, so a street
    that runs on past the region's edge still counts both legs. ``within``
    keeps only junctions whose centre lies in that ENU polygon. Sorted by
    ``(north, east)``.
    """
    if not len(lines_enu) == len(segment_ids) == len(attributes):
        raise ValueError("lines_enu, segment_ids and attributes must have the same length")
    if len(lines_enu) < 2:
        return []
    snap = rules.intersection_snap_m
    tree = STRtree(list(lines_enu))
    points: list[tuple[float, float]] = []
    pairs: list[tuple[int, int]] = []
    for index, geometry in enumerate(lines_enu):
        for other in tree.query(geometry):
            other = int(other)
            if other <= index:
                continue
            for point in shapes.point_parts(geometry.intersection(lines_enu[other])):
                points.append((point.x, point.y))
                pairs.append((index, other))
    if not points:
        return []

    run_of, runs = street_runs(lines_enu, [merge_key(a) for a in attributes], snap)
    coords = np.asarray(points, dtype=float)
    junctions = []
    for members in cluster_points(coords, snap):
        lines = {i for m in members for i in pairs[m]}
        run_ids = {run_of[i] for i in lines}
        if len(run_ids) < 2:
            continue  # a street split where nothing crosses it
        east, north = (float(v) for v in coords[members].mean(axis=0))
        if within is not None and not within.covers(Point(east, north)):
            continue
        radius = rules.junction_radius_m(rules.road_width_m(attributes[i]) for i in lines)
        bearings = leg_bearings([runs[r] for r in run_ids], (east, north), radius)
        ids = tuple(sorted({segment_ids[i] for i in lines}))
        junctions.append(Junction(east=east, north=north, segment_ids=ids, radius_m=radius, leg_bearings_deg=bearings))
    return sorted(junctions, key=lambda j: (j.north, j.east))
