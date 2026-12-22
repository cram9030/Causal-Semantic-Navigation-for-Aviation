"""Junctions between CSJ street centerlines, and how many legs leave each one (local ENU meters).

The manifest builder (`csnav.trajectory.manifest_builder`) derives its
intersections here, with the same rules the ground-truth labels use
(`csnav.data.ground_truth.rasterize`), so the manifest's junctions are the
junctions drawn in the labels:

1. **Same street, one run.** CSJ gives a street a new ``OBJECTID`` at a split
   even where nothing about the street changes. Rows with the same
   ``STREETMASTERID``, name and width (and default-width status) that meet end
   to end are chained into one run (`chain_runs`).
2. **A junction needs two runs.** Crossing points within ``snap`` meters of
   each other are one junction (union-find over the raw points, so the result
   does not depend on order). A junction whose segments all belong to one run
   is where a street was split and nothing crosses it: it is dropped.
3. **Legs are counted from the geometry**, not from the number of segment
   ids. Each run through the junction adds a leg for each way it leaves the
   junction by more than ``snap`` meters: a street that ends there adds one,
   a street that runs straight through it (one segment, unsplit) adds two.

`chain_runs`, `cluster_points` and the merge key repeat the rules of
`csnav.data.ground_truth.rasterize` (``_chain_runs``, ``_derive_intersections``
and the key in ``GroundTruthBuilder.build_shapes_enu``). They are repeated
rather than imported because that module is a dependency of the label-building
DVC stage, which re-rasterizes every tile when it changes, and because it
imports ``csnav.trajectory``, which imports the manifest builder.
``tests/data/test_street_topology.py`` checks that both give the same
junctions; move the label builder onto this module the next time it has to
change anyway.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.strtree import STRtree

from csnav.data.arcgis.streets import street_master_id, street_name, street_width_m
from csnav.geometry import shapes

LineGeom = LineString | MultiLineString


@dataclass(frozen=True)
class Junction:
    """One junction, local ENU.

    ``east``/``north`` in meters (the mean of its crossing points);
    ``segment_ids`` the CSJ segments meeting there, sorted; ``legs`` the
    number of ways out of it along those segments (see the module docstring).
    """

    east: float
    north: float
    segment_ids: tuple[str, ...]
    legs: int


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


def legs_at(run: LineGeom, centre_enu: tuple[float, float], tolerance: float) -> int:
    """Ways out of ``centre_enu`` along ``run`` (ENU meters): one per direction that runs on past ``tolerance``.

    Counted on each part of ``run`` that passes within ``tolerance`` of the
    centre: 1 where it ends there, 2 where it runs through, 0 for a stub
    shorter than ``tolerance``.
    """
    centre = Point(centre_enu)
    legs = 0
    for coords in shapes.line_parts(run):
        part = LineString(coords)
        if part.length == 0.0 or part.distance(centre) > tolerance:
            continue
        along = part.project(centre)
        legs += int(along > tolerance) + int(part.length - along > tolerance)
    return legs


def derive_junctions(
    lines_enu: Sequence[LineGeom],
    segment_ids: Sequence[str],
    attributes: Sequence[Mapping[str, Any]],
    snap: float,
    within: Polygon | None = None,
) -> list[Junction]:
    """Junctions between centerlines (ENU meters), by the rules in this module's docstring.

    ``lines_enu`` are whole centerlines, not clipped to a region, so a street
    that runs on past the region's edge still counts both legs. ``within``
    keeps only junctions whose centre lies in that ENU polygon. ``snap``
    (meters) is both the clustering tolerance and the chaining tolerance, as
    in the label builder. Sorted by ``(north, east)``.
    """
    if snap <= 0.0:
        raise ValueError(f"snap must be > 0 meters, got {snap}")
    if not len(lines_enu) == len(segment_ids) == len(attributes):
        raise ValueError("lines_enu, segment_ids and attributes must have the same length")
    if len(lines_enu) < 2:
        return []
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
        legs = sum(legs_at(runs[r], (east, north), snap) for r in run_ids)
        ids = tuple(sorted({segment_ids[i] for i in lines}))
        junctions.append(Junction(east=east, north=north, segment_ids=ids, legs=legs))
    return sorted(junctions, key=lambda j: (j.north, j.east))
