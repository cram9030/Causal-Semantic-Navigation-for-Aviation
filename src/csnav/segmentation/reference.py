"""True road and intersection features of a window, straight from the CSJ geometry.

Plan reference: ``docs/phase3_feature_extraction_plan.md`` §4-§5. This is the
yardstick Stage A (`csnav.segmentation.features`) is measured against, so
**nothing here reads a raster**: no skeleton, no fitting, no pixels. Three
sets of features are compared:

* **reference** (this module) - the CSJ centerline, ``FOCWIDTH`` and junction
  points the label was drawn from;
* **GT-extracted** - Stage A on the rasterized label. Its distance from the
  reference is the extractor's own error;
* **prediction-extracted** - Stage A on the model's mask. What it adds on top
  is segmentation error.

Instances are exactly the label's: the same candidate streets go through the
same `GroundTruthBuilder.build_shapes_enu`, so ``instance_id`` here and in the
label name the same road run or junction. This module only recovers the
line/point geometry behind each shape, which the label does not keep.

**Frame:** every geometry is in the window's local ENU (meters,
``(east, north)``), anchored at the window centre like the label's own
rasterization. ``WindowReference.frame`` converts back to WGS84. Bearings are
degrees clockwise from north.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from csnav.data.arcgis.streets import StreetSegment, segment_geometry
from csnav.data.ground_truth.labels import PanopticClass, SegmentInfo

# The label's own chaining/junction rules, reused (not re-implemented) so the
# reference cannot drift from what was rasterized.
from csnav.data.ground_truth.rasterize import (
    GroundTruthBuilder,
    LabelShape,
    _chain_runs,
    _derive_intersections,
    _segment_id,
)
from csnav.data.street_topology import leg_bearings
from csnav.geometry import shapes
from csnav.geometry.local_frame import LocalFrame

#: Half-length (meters) of the chord a local tangent is taken over, so a
#: digitizing vertex does not give a direction halfway between two edges' noise.
TANGENT_HALF_SPAN_M = 0.5


@dataclass(frozen=True)
class ReferenceRow:
    """One CSJ row of a road run (ENU meters): ``in_window`` and ``measurable`` as in `ReferenceRoad`."""

    segment_id: str
    centerline: BaseGeometry
    in_window: BaseGeometry
    measurable: BaseGeometry


@dataclass(frozen=True)
class ReferenceRoad:
    """One road run's truth (ENU meters).

    ``centerline`` is the whole CSJ run, beyond the window too; ``in_window``
    its part inside the window (empty when only the road's edge reaches in);
    ``measurable`` further excludes junction circles, i.e. where the label
    shows this road's own full band. ``edges_in_view_m`` is how much of its left
    and right edge the label shows against background; with one side near
    zero no extractor can measure a width. ``rows`` are the CSJ rows the run is
    made of, one or more. ``width_m`` is the width the label was
    drawn with (``default_width_used`` when CSJ records none).
    """

    info: SegmentInfo
    centerline: BaseGeometry
    in_window: BaseGeometry
    measurable: BaseGeometry
    edges_in_view_m: tuple[float, float] = (0.0, 0.0)
    rows: tuple[ReferenceRow, ...] = ()

    @property
    def instance_id(self) -> int:
        return self.info.instance_id

    @property
    def width_m(self) -> float:
        return float(self.info.width_m)

    def offset_m(self, points_enu: np.ndarray) -> np.ndarray:
        """Unsigned distance (m) from each ``(N, 2)`` ENU point to the true centerline."""
        return np.array([self.centerline.distance(Point(p)) for p in np.asarray(points_enu, dtype=float)])

    def tangent_at(self, point_enu: Sequence[float]) -> np.ndarray:
        """Unit ``(east, north)`` tangent of the true centerline where it is nearest ``point_enu``."""
        p = Point(point_enu)
        line = min(_lines(self.centerline), key=lambda part: part.distance(p))
        s = line.project(p)
        a = line.interpolate(max(s - TANGENT_HALF_SPAN_M, 0.0))
        b = line.interpolate(min(s + TANGENT_HALF_SPAN_M, line.length))
        d = np.array([b.x - a.x, b.y - a.y])
        return d / np.linalg.norm(d)

    def width_ticks(self, n: int) -> list[np.ndarray]:
        """``n`` cross-sections, each a ``(2, 2)`` ENU segment, centred on and perpendicular to the road."""
        parts = _lines(self.measurable)
        total = sum(part.length for part in parts)
        ticks = []
        for target in (np.arange(n) + 0.5) / max(n, 1) * total if total > 0 else ():
            for part in parts:
                if target <= part.length:
                    break
                target -= part.length
            at = part.interpolate(target)
            t = self.tangent_at((at.x, at.y))
            half = 0.5 * self.width_m * np.array([-t[1], t[0]])
            ticks.append(np.array([[at.x - half[0], at.y - half[1]], [at.x + half[0], at.y + half[1]]]))
        return ticks


@dataclass(frozen=True)
class ReferenceIntersection:
    """One junction's truth (ENU meters).

    ``center`` is the derived CSJ junction point and ``radius_m`` the label
    circle's radius, both unaffected by the window edge. ``leg_bearings_deg``
    is the bearing from the centre to each point where a centerline leaves the
    circle, ascending. ``partial`` marks a circle the window edge cuts: such
    junctions are neither shown nor scored (`WindowReference.whole_intersections`,
    `csnav.segmentation.feature_calibration.drop_cut_intersections`). They stay
    in ``WindowReference.intersections`` because their discs still hide road.
    """

    info: SegmentInfo
    center: tuple[float, float]
    radius_m: float
    leg_bearings_deg: tuple[float, ...]
    partial: bool

    @property
    def instance_id(self) -> int:
        return self.info.instance_id

    @property
    def legs(self) -> int:
        return len(self.leg_bearings_deg)


@dataclass(frozen=True)
class WindowReference:
    """Every label instance's true features in one window; geometry in ``frame``'s ENU (meters)."""

    frame: LocalFrame
    window: Polygon
    roads: tuple[ReferenceRoad, ...]
    intersections: tuple[ReferenceIntersection, ...]

    @property
    def whole_intersections(self) -> tuple[ReferenceIntersection, ...]:
        """The junctions whose circle lies entirely inside the window: the ones to show and score."""
        return tuple(j for j in self.intersections if not j.partial)

    def road(self, instance_id: int) -> ReferenceRoad:
        return next(r for r in self.roads if r.instance_id == instance_id)

    def intersection(self, instance_id: int) -> ReferenceIntersection:
        return next(j for j in self.intersections if j.instance_id == instance_id)


def _lines(geometry: BaseGeometry) -> list[LineString]:
    return [LineString(part) for part in shapes.line_parts(geometry)]


def _as_line(parts: Sequence[LineString]) -> BaseGeometry:
    return parts[0] if len(parts) == 1 else MultiLineString(list(parts))


def _junction_center(
    shape: LabelShape, lines: dict[str, BaseGeometry], window: Polygon, snap: float
) -> tuple[float, float]:
    """The junction point behind a label circle (the shape keeps only the clipped circle).

    Two streets can meet more than once, so every junction of the member
    segments is a candidate; the right one is whose circle, clipped to the
    window, reproduces the label's shape.
    """
    ids = [i for i in shape.info.intersection_segment_ids if i in lines]
    candidates = _derive_intersections([lines[i] for i in ids], ids, snap)

    def mismatch(candidate) -> float:
        circle = Point(candidate[0], candidate[1]).buffer(shape.info.radius_m).intersection(window)
        return circle.symmetric_difference(shape.geometry_enu).area

    east, north, _ = min(candidates, key=mismatch)
    return float(east), float(north)


def build_reference(
    builder: GroundTruthBuilder, streets: Sequence[StreetSegment], bounds: tuple[float, float, float, float]
) -> WindowReference:
    """The true features of every label instance inside WGS84 ``bounds`` (``(xmin, ymin, xmax, ymax)`` degrees).

    ``streets`` must be the candidates the label was rasterized from, in the
    same order, and ``builder`` the same builder: instance ids then match.
    """
    frame = LocalFrame.centered_on(bounds)
    window = shapes.to_enu(box(*bounds), frame)
    label_shapes = builder.build_shapes_enu(streets, frame, window)
    lines = {_segment_id(s, i): shapes.to_enu(segment_geometry(s), frame) for i, s in enumerate(streets)}

    def run_geometry(info: SegmentInfo) -> BaseGeometry:
        """The road's centerline, its CSJ rows chained end to end as the label chains them."""
        parts = [(i, part) for i, sid in enumerate(info.segment_ids) for part in _lines(lines[sid])]
        return _as_line([line for _, line in _chain_runs(parts, builder.intersection_snap_m)])

    roads = [s for s in label_shapes if s.info.class_id == int(PanopticClass.ROAD)]
    centerlines = {s.info.instance_id: run_geometry(s.info) for s in roads}
    run_of_segment = {sid: s.info.instance_id for s in roads for sid in s.info.segment_ids}

    junctions = []
    circles = []
    for shape in label_shapes:
        info = shape.info
        if info.class_id != int(PanopticClass.INTERSECTION):
            continue
        center = _junction_center(shape, lines, window, builder.intersection_snap_m)
        circle = Point(center).buffer(info.radius_m, quad_segs=32)
        circles.append(circle)
        # Legs follow the whole road run, so a CSJ row ending inside the
        # circle still counts if its street carries on. A member whose road
        # lies outside the window has no instance; its own row stands in.
        members = {}
        for sid in info.intersection_segment_ids:
            run = run_of_segment.get(sid)
            members[run if run is not None else sid] = centerlines[run] if run is not None else lines[sid]
        junctions.append(
            ReferenceIntersection(
                info=info,
                center=center,
                radius_m=float(info.radius_m),
                leg_bearings_deg=leg_bearings(members.values(), center, info.radius_m),
                partial=not window.contains(circle),
            )
        )

    covered = unary_union(circles)
    bands = {s.info.instance_id: s.geometry_enu for s in roads}

    def edge_in_view(info: SegmentInfo, side: float) -> float:
        others = [band for iid, band in bands.items() if iid != info.instance_id]
        edges = [part.offset_curve(side * info.width_m / 2.0) for part in _lines(centerlines[info.instance_id])]
        return float(unary_union(edges).intersection(window).difference(unary_union([covered, *others])).length)

    reference_roads = []
    for shape in roads:
        line = centerlines[shape.info.instance_id]
        inside = line.intersection(window)
        reference_roads.append(
            ReferenceRoad(
                info=shape.info,
                centerline=line,
                in_window=inside,
                measurable=inside.difference(covered),
                edges_in_view_m=(edge_in_view(shape.info, 1.0), edge_in_view(shape.info, -1.0)),
                rows=tuple(
                    ReferenceRow(sid, lines[sid], lines[sid].intersection(window),
                                 lines[sid].intersection(window).difference(covered))
                    for sid in shape.info.segment_ids
                ),  # fmt: skip
            )
        )
    return WindowReference(frame, window, tuple(reference_roads), tuple(junctions))
