"""Stage A's features against the reference, road by road and junction by junction (plan §5, §8).

The same comparison runs on both extractions of a window: ``source="gt"``
(Stage A on the ground-truth mask: the extractor's own error) and
``source="pred"`` (Stage A on the model's mask: that plus segmentation error).
The yardstick is `csnav.segmentation.reference`, never the other extraction.

What is scored, and what is not:

* a road only over the stretch the window shows, and only if the window shows
  at least ``MIN_EDGE_IN_VIEW_M`` of **both** its edges - otherwise its width
  cannot be seen by anyone and its status is ``not_measurable``;
* junctions only when their whole circle is inside the window. Cut ones are
  removed before this module sees them (`drop_cut_intersections`).

Frame: distances in the reference's local ENU meters, angles in degrees on the
ground. Memory: `FeatureErrorSummary` keeps a few floats per scored instance,
and the number of windows is capped by the caller.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any, TextIO

import numpy as np
from rasterio.transform import Affine
from shapely.geometry import LineString

from csnav.geometry.local_frame import LocalFrame
from csnav.geometry.polyline import bearing_deg
from csnav.geometry.raster import equal_area_scale_m, pixels_to_enu
from csnav.segmentation.features import (
    FrameObservation,
    IntersectionObservation,
    RoadObservation,
)
from csnav.segmentation.reference import (
    ReferenceIntersection,
    ReferenceRoad,
    WindowReference,
)

#: A road showing less than this much (m) of either edge has no measurable width in the window.
MIN_EDGE_IN_VIEW_M = 2.0

NAN = float("nan")


@dataclass(frozen=True)
class RoadError:
    """One road against its reference. ``status`` is ``scored``, ``missed`` (no matching instance),
    ``unfitted`` (instance found, no centerline), ``not_measurable`` or ``false_positive``.
    When pieces are told apart, a road seen only in pieces is ``in_pieces`` instead of ``missed``, and each
    predicted piece is a ``piece`` instead of a ``false_positive``, with the road it lies on as ``gt_instance_id``.

    ``offset_*_m`` are distances from the extracted centerline to the true
    one; ``heading_error_deg`` the median angle between them; ``coverage`` the
    share of the road's true clear stretch that the extracted centerline runs
    along; ``width_rel_error`` is measured / recorded - 1 (nan for a CSJ
    default width).
    """

    key: str
    vintage: str
    source: str
    status: str
    instance_id: int
    gt_instance_id: int
    name: str
    poly_degree: int = 0
    offset_median_m: float = NAN
    offset_p95_m: float = NAN
    heading_error_deg: float = NAN
    coverage: float = NAN
    width_rel_error: float = NAN


@dataclass(frozen=True)
class IntersectionError:
    """One whole junction against its reference; ``status`` is ``scored``, ``missed`` or ``false_positive``.

    ``leg_bearing_error_deg`` is the worst distance from a true leg to the
    nearest extracted one, so a missing leg shows there as well as in ``legs``.
    """

    key: str
    vintage: str
    source: str
    status: str
    instance_id: int
    gt_instance_id: int
    legs: int = 0
    true_legs: int = 0
    position_error_m: float = NAN
    radius_error_m: float = NAN
    leg_bearing_error_deg: float = NAN


def _angle_between(a: float, b: float, period: float) -> float:
    return abs((a - b + period / 2) % period - period / 2)


def _road_measures(obs: RoadObservation, true: ReferenceRoad, transform: Affine, frame: LocalFrame, gsd_m: float):
    step = max(len(obs.polyline_px) // 200, 1)
    line = pixels_to_enu(np.vstack([obs.polyline_px[:-1:step], obs.polyline_px[-1:]]), transform, frame)
    offsets = true.offset_m(line)
    angles = []
    for a, b in zip(line[:-1], line[1:]):
        t = true.tangent_at((a + b) / 2)
        angles.append(_angle_between(bearing_deg(b - a), bearing_deg(t), 180.0))
    reach = LineString(line).buffer(true.width_m / 2)
    clear = true.measurable.length
    width = NAN
    if obs.n_width_samples and not true.info.default_width_used:
        width = obs.width_px_median * gsd_m / true.width_m - 1.0
    return {
        "poly_degree": obs.poly_degree,
        "offset_median_m": float(np.median(offsets)),
        "offset_p95_m": float(np.percentile(offsets, 95)),
        "heading_error_deg": float(np.median(angles)),
        "coverage": float(true.measurable.intersection(reach).length / clear) if clear > 0 else NAN,
        "width_rel_error": width,
    }


def _junction_measures(obs: IntersectionObservation, true: ReferenceIntersection, transform, frame, gsd_m):
    centre = np.array(obs.centroid_px)
    east, north = pixels_to_enu([centre], transform, frame)[0]
    worst = NAN
    if obs.leg_directions_px and true.leg_bearings_deg:
        tips = pixels_to_enu([centre + 50.0 * np.array(d) for d in obs.leg_directions_px], transform, frame)
        got = [bearing_deg((e - east, n - north)) for e, n in tips]
        worst = max(min(_angle_between(g, b, 360.0) for g in got) for b in true.leg_bearings_deg)
    return {
        "legs": obs.legs,
        "true_legs": true.legs,
        "position_error_m": math.hypot(east - true.center[0], north - true.center[1]),
        "radius_error_m": obs.radius_px * gsd_m - true.radius_m,
        "leg_bearing_error_deg": worst,
    }


def compare_to_reference(
    key: str,
    vintage: str,
    source: str,
    frame: FrameObservation,
    reference: WindowReference,
    transform: Affine,
    matches: Mapping[int, int] | None = None,
    pieces: Mapping[int, int] | None = None,
) -> tuple[list[RoadError], list[IntersectionError]]:
    """Score one extraction of one window against its reference.

    ``frame`` must already be without cut intersections. ``matches`` maps an
    instance id in ``frame`` to its ground-truth instance id; omit it for the
    ground-truth mask, whose ids are the reference's own. ``pieces`` maps an
    unmatched road prediction to the true road it lies on
    (`csnav.segmentation.features.containing_instances`). ``transform`` maps
    image pixels to WGS84 degrees.
    """
    gsd_m = equal_area_scale_m(frame.jacobian)
    to_gt = (lambda i: i) if matches is None else (lambda i: matches.get(i, 0))
    where = {"key": key, "vintage": vintage, "source": source}

    true_roads = {r.instance_id: r for r in reference.roads}
    true_junctions = {j.instance_id: j for j in reference.whole_intersections}
    road_of = {to_gt(o.instance_id): o for o in frame.roads if to_gt(o.instance_id) in true_roads}
    junction_of = {to_gt(o.instance_id): o for o in frame.intersections if to_gt(o.instance_id) in true_junctions}

    pieces = {i: g for i, g in (pieces or {}).items() if g in true_roads and to_gt(i) not in true_roads}
    broken = {pieces[o.instance_id] for o in frame.roads if o.instance_id in pieces}
    roads = []
    for gt_id, true in true_roads.items():
        obs = road_of.get(gt_id)
        ids = {"instance_id": obs.instance_id if obs else 0, "gt_instance_id": gt_id, "name": true.info.name or ""}
        if min(true.edges_in_view_m) < MIN_EDGE_IN_VIEW_M:
            roads.append(RoadError(**where, **ids, status="not_measurable"))
        elif obs is None:
            roads.append(RoadError(**where, **ids, status="in_pieces" if gt_id in broken else "missed"))
        elif not obs.poly_degree:
            roads.append(RoadError(**where, **ids, status="unfitted"))
        else:
            measures = _road_measures(obs, true, transform, reference.frame, gsd_m)
            roads.append(RoadError(**where, **ids, status="scored", **measures))
    for o in frame.roads:
        if to_gt(o.instance_id) in true_roads:
            continue
        on = pieces.get(o.instance_id, 0)
        roads.append(RoadError(**where, instance_id=o.instance_id, gt_instance_id=on,
                               name=(true_roads[on].info.name or "") if on else "",
                               status="piece" if on else "false_positive"))  # fmt: skip

    junctions = []
    for gt_id, true in true_junctions.items():
        obs = junction_of.get(gt_id)
        if obs is None:
            junctions.append(IntersectionError(**where, instance_id=0, gt_instance_id=gt_id, status="missed",
                                               true_legs=true.legs))  # fmt: skip
        else:
            junctions.append(IntersectionError(**where, instance_id=obs.instance_id, gt_instance_id=gt_id, status="scored",
                                               **_junction_measures(obs, true, transform, reference.frame, gsd_m)))  # fmt: skip
    junctions += [IntersectionError(**where, instance_id=o.instance_id, gt_instance_id=0, legs=o.legs,
                                    status="false_positive")
                  for o in frame.intersections if to_gt(o.instance_id) not in true_junctions]  # fmt: skip
    return roads, junctions


class ErrorWriter:
    """Streams `RoadError`s or `IntersectionError`s to a CSV, one row as each is made."""

    def __init__(self, fh: TextIO, record_type: type) -> None:
        self._writer = csv.DictWriter(fh, fieldnames=[f.name for f in fields(record_type)])
        self._writer.writeheader()

    def write(self, errors: Iterable[RoadError | IntersectionError]) -> None:
        self._writer.writerows(asdict(e) for e in errors)


_ROAD_MEASURES = ("offset_median_m", "offset_p95_m", "heading_error_deg", "coverage", "width_rel_error")
_JUNCTION_MEASURES = ("position_error_m", "radius_error_m", "leg_bearing_error_deg")


@dataclass
class FeatureErrorSummary:
    """Per source, pooled (``"all"``) and per vintage: how many of each status, and how large the errors are."""

    _status: dict[tuple[str, str, str], Counter] = field(default_factory=dict)
    _values: dict[tuple[str, str, str, str], list[float]] = field(default_factory=dict)

    def add(self, errors: Iterable[RoadError | IntersectionError]) -> None:
        for e in errors:
            kind, names = ("roads", _ROAD_MEASURES) if isinstance(e, RoadError) else ("intersections", _JUNCTION_MEASURES)
            for vintage in ("all", e.vintage):
                status = self._status.setdefault((e.source, vintage, kind), Counter())
                status[e.status] += 1
                if e.status != "scored":
                    continue
                if kind == "intersections":
                    status["leg_count_exact"] += e.legs == e.true_legs
                for name in names:
                    value = getattr(e, name)
                    if math.isfinite(value):
                        self._values.setdefault((e.source, vintage, kind, name), []).append(value)

    def to_dict(self) -> dict[str, Any]:
        """``{source: {vintage: {"roads"|"intersections": {"status": counts, <measure>: stats}}}}``.

        Stats are the median, mean and 90th percentile of the magnitude, plus
        the signed ``bias`` for measures that have a sign.
        """
        out: dict[str, Any] = {}
        for (source, vintage, kind), status in sorted(self._status.items()):
            entry: dict[str, Any] = {"status": dict(sorted(status.items()))}
            for name in _ROAD_MEASURES if kind == "roads" else _JUNCTION_MEASURES:
                values = np.array(self._values.get((source, vintage, kind, name), []))
                if not len(values):
                    continue
                size = np.abs(values)
                stats = {"n": len(values), "median": float(np.median(size)), "mean": float(size.mean()),
                         "p90": float(np.percentile(size, 90))}  # fmt: skip
                if name in ("width_rel_error", "radius_error_m"):
                    stats["bias"] = float(values.mean())
                entry[name] = stats
            out.setdefault(source, {}).setdefault(vintage, {})[kind] = entry
        return out
