"""The CSJ rows a window shows: the unit occlusion is counted in.

A row is one record of CSJ Streets (one ``OBJECTID``). The panoptic ground
truth chains touching rows of one street into one road instance; here they stay
apart, because the causal model keeps an occlusion state per row. Junction
circles come from `csnav.data.street_topology`, the same rule the manifest and
the labels use, and belong to the junction, not to the rows that meet in it.

Frame: geometry is in the window's local ENU (meters), anchored at its centre.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree

from csnav.data.arcgis.streets import StreetSegment, segment_geometry, street_name, street_width_m
from csnav.data.street_topology import Junction, StreetRules, derive_junctions
from csnav.geometry import shapes
from csnav.geometry.local_frame import LocalFrame
from csnav.segmentation.windows import Bounds, query_pad_degrees


@dataclass(frozen=True)
class WindowRow:
    """One CSJ row in one window (ENU meters).

    ``recorded_width_m`` is ``FOCWIDTH`` in meters, ``None`` when CSJ has none;
    ``width_m`` the width it is drawn at (the default then). ``visible`` is its
    centerline inside the window and outside every junction circle;
    ``centerline`` the whole row, beyond the window too.
    """

    object_id: str
    name: str | None
    recorded_width_m: float | None
    width_m: float
    centerline: BaseGeometry
    visible: BaseGeometry

    @property
    def visible_m(self) -> float:
        """Length of ``visible`` in meters."""
        return float(self.visible.length)


@dataclass(frozen=True)
class WindowRows:
    """A window's rows (sorted by ``object_id``) and the junctions whose circle reaches into it (ENU meters)."""

    frame: LocalFrame
    window: Polygon
    rows: tuple[WindowRow, ...]
    junctions: tuple[Junction, ...]

    @cached_property
    def circles(self) -> BaseGeometry:
        """Union of the junction circles (ENU meters)."""
        return unary_union([junction_circle(j) for j in self.junctions])

    @property
    def whole_junctions(self) -> tuple[Junction, ...]:
        """The junctions whose circle lies wholly inside the window: the ones to label."""
        return tuple(j for j in self.junctions if self.is_whole(j))

    def is_whole(self, junction: Junction) -> bool:
        """Whether a junction's circle lies wholly inside the window; one that is cut off is not labeled."""
        return self.window.contains(junction_circle(junction))


def window_region(bounds: Bounds) -> tuple[LocalFrame, Polygon]:
    """The local ENU frame anchored at the centre of WGS84 ``bounds``, and the window in it (meters)."""
    xmin, ymin, xmax, ymax = bounds
    frame = LocalFrame(origin_lat=(ymin + ymax) / 2.0, origin_lon=(xmin + xmax) / 2.0)
    return frame, shapes.to_enu(box(*bounds), frame)


def junction_circle(junction: Junction) -> Polygon:
    """A junction's disc (ENU meters)."""
    return Point(junction.east, junction.north).buffer(junction.radius_m, quad_segs=32)


def row_outline(found: WindowRows, row: WindowRow, shift_m: float = 0.0, width_m: float | None = None) -> BaseGeometry:
    """The row's curb-to-curb band inside the window and outside junction circles (ENU meters).

    ``shift_m`` moves it across the road first: positive to the left of the
    direction CSJ digitized the row in, for a row drawn beside the real road.
    ``width_m`` replaces CSJ's width where that is wrong.
    """
    line = row.centerline
    if shift_m:
        line = unary_union([LineString(part).offset_curve(shift_m) for part in shapes.line_parts(line)])
    band = line.buffer((width_m or row.width_m) / 2.0, cap_style="flat")
    return band.intersection(found.window).difference(found.circles)


def covered_share(outline: BaseGeometry, covering: BaseGeometry) -> float:
    """Share (0-1) of ``outline``'s area under ``covering``; both ENU meters in one frame."""
    if outline.area <= 0.0:
        raise ValueError("the outline has no area inside the window")
    return float(outline.intersection(covering).area / outline.area)


def lies_in_earlier_window(row: WindowRow, frame: LocalFrame, earlier: Sequence[Bounds]) -> bool:
    """Whether over half of the row's visible length is inside ``earlier`` windows (WGS84 bounds).

    Neighbouring windows share a strip of ground; such a row is counted in the
    window that comes first in the sampling order, and only there.
    """
    fresh = row.visible
    for bounds in earlier:
        fresh = fresh.difference(shapes.to_enu(box(*bounds), frame))
    return fresh.length < 0.5 * row.visible_m


def junction_ids(found: WindowRows) -> list[str]:
    """A name for each of ``found.junctions``: the rows meeting there, numbered where two streets meet twice."""
    out: list[str] = []
    for junction in found.junctions:
        name = "+".join(junction.segment_ids)
        times = sum(i == name or i.startswith(f"{name}#") for i in out)
        out.append(name if not times else f"{name}#{times + 1}")
    return out


def repeated_items(found: WindowRows, earlier: Sequence[Bounds]) -> tuple[str, ...]:
    """Ids of the rows and junctions that count in one of the ``earlier`` windows (WGS84 bounds) instead of this one.

    Rows by `lies_in_earlier_window`; a junction when its whole circle is inside the earlier window.
    """
    rows = [r.object_id for r in found.rows if lies_in_earlier_window(r, found.frame, earlier)]
    windows = [shapes.to_enu(box(*b), found.frame) for b in earlier]
    junctions = [i for i, j in zip(junction_ids(found), found.junctions, strict=True)
                 if any(w.contains(junction_circle(j)) for w in windows)]  # fmt: skip
    return (*rows, *junctions)


def shift_handle(row: WindowRow, shift_m: float = 0.0) -> tuple[tuple[float, float], tuple[float, float]]:
    """Where to grab a row to shift it: a point halfway along its visible line, and the unit vector to its left.

    ENU meters ``(east, north)``. "Left" is that of the direction CSJ digitized
    the row in, as for `row_outline`'s ``shift_m``, which has been applied to the point.
    """
    longest = max((LineString(p) for p in shapes.line_parts(row.visible)), key=lambda part: part.length)
    at = longest.interpolate(0.5, normalized=True)
    whole = min((LineString(p) for p in shapes.line_parts(row.centerline)), key=lambda part: part.distance(at))
    s = whole.project(at)
    a, b = whole.interpolate(max(s - 0.5, 0.0)), whole.interpolate(min(s + 0.5, whole.length))
    length = a.distance(b)
    left = (-(b.y - a.y) / length, (b.x - a.x) / length)
    return (at.x + shift_m * left[0], at.y + shift_m * left[1]), left


class StreetIndex:
    """Street rows with a spatial index in WGS84 degrees, queried one window at a time."""

    def __init__(self, segments: Sequence[StreetSegment]) -> None:
        self._segments = list(segments)
        self._tree = STRtree([segment_geometry(s) for s in self._segments])

    def near(self, bounds: Bounds) -> list[StreetSegment]:
        """Rows within the label builder's query margin of WGS84 ``bounds``."""
        pad = query_pad_degrees(bounds)
        xmin, ymin, xmax, ymax = bounds
        hits = self._tree.query(box(xmin - pad, ymin - pad, xmax + pad, ymax + pad))
        return [self._segments[i] for i in sorted(hits)]


def window_rows(streets: Sequence[StreetSegment], bounds: Bounds, rules: StreetRules) -> WindowRows:
    """The CSJ rows and junctions in WGS84 ``bounds``, from the candidate ``streets`` (`StreetIndex.near`)."""
    frame, window = window_region(bounds)
    lines = [shapes.to_enu(segment_geometry(s), frame) for s in streets]
    ids = [str(s.object_id) for s in streets]
    # A disc can reach in from a junction outside: look as far out as the largest disc these streets can have.
    reach = window.buffer(rules.junction_radius_m(rules.road_width_m(s.attributes) for s in streets))
    found = derive_junctions(lines, ids, [s.attributes for s in streets], rules, within=reach)
    junctions = tuple(j for j in found if junction_circle(j).intersects(window))
    circles = unary_union([junction_circle(j) for j in junctions])

    rows = []
    for segment, object_id, line in zip(streets, ids, lines, strict=True):
        visible = line.intersection(window).difference(circles)
        if visible.length <= 0.0:
            continue
        width = street_width_m(segment.attributes)
        rows.append(WindowRow(object_id, street_name(segment.attributes),
                              None if width is None or width <= 0.0 else float(width),
                              rules.road_width_m(segment.attributes), line, visible))  # fmt: skip
    return WindowRows(frame, window, tuple(sorted(rows, key=lambda r: r.object_id)), junctions)
