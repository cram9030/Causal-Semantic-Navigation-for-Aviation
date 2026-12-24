"""V5 - Stage A feature-extraction review map (folium).

Plan reference: ``docs/phase3_feature_extraction_plan.md`` §8 (V5). The
geographic counterpart of the Phase 2 ground-truth review map
(`csnav.viz.ground_truth_view`, ``out/viz_ground_truth/current_map.html``):
the same basemaps, one toggleable ``GeoJson`` layer per kind of geometry and
tooltips on everything, but drawing what **N3 Stage A extracted** rather than
the rasterized labels alone. For every reviewed **window** (a stitched
held-out block of native imagery, `csnav.segmentation.windows`; any
georeferenced label raster works) it shows:

* the window's own imagery (the vintage it was labelled/predicted on, not the
  2025 basemap) as an image overlay, and its footprint;
* the **reference**: the true centerlines, widths (ticks perpendicular to the
  local centerline on the ground), junction circles and legs, taken from the
  CSJ geometry and never from a mask (`csnav.segmentation.reference`). One
  shared pair of layers for all vintages, on by default: the centerlines are
  drawn above every extracted line, so any Stage A layer can be read against
  them. Intersections the window edge cuts are left out of every layer, masks
  included (`drop_cut_intersections`, applied by the caller to the extracted
  frames). Vintages whose street geometry differs each get their own lines;
* the ground-truth label and, when a model ran, the predicted mask,
  vectorized back out of the rasters (what Stage A actually read);
* Stage A's output on each: road centerlines **coloured by width error**
  against the CSJ recorded width, measured-width ticks across the road,
  intersection rings with their extracted leg rays;
* for predictions, false-positive roads (no ground-truth match) and missed
  ground-truth roads (no prediction match).

Tooltips carry the numbers to check a feature against: measured width
(median / p75, meters and pixels), recorded width and relative error, length,
sample count, IQR / occlusion flag, IoU and score for predictions, legs and
radius for intersections, and the CSJ OBJECTID / name behind each instance.
A grey centerline's tooltip says why its width is not compared (no recorded
width, CSJ default fallback, or fewer than ``min_width_samples`` samples).

Frames: Stage A works in image pixels ``(u, v)`` with integer pixel centres;
every pixel coordinate is mapped to WGS84 (lon, lat) through the label's own
affine at ``(u + 0.5, v + 0.5)``. Meters come from the label affine's ENU
Jacobian (`csnav.geometry.raster.pixel_jacobian_enu`), never
from degrees.

Size: `FeatureMapBuilder` keeps only small per-window GeoJSON dicts and one
downsampled JPEG per window, and refuses windows beyond ``max_windows`` per
vintage - the caller streams windows through `add_window` (CLAUDE.md's
per-tile rule) and chooses the bounded subset (``scripts/calibrate_features.py``
takes the same held-out blocks in every vintage).
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rasterio.features import shapes as rio_shapes
from rasterio.transform import Affine
from shapely.geometry import LineString, MultiLineString, Point, mapping

from csnav.data.ground_truth.labels import PanopticClass, PanopticLabel, SegmentInfo
from csnav.geometry import shapes
from csnav.geometry.local_frame import LocalFrame
from csnav.geometry.raster import equal_area_scale_m, pixel_jacobian_enu, pixels_to_lonlat
from csnav.segmentation.feature_calibration import (
    TileMeta,
    WidthRecord,
)
from csnav.segmentation.feature_errors import IntersectionError, RoadError
from csnav.segmentation.features import (
    FrameObservation,
    IntersectionObservation,
    RoadObservation,
    match_instances,
)
from csnav.segmentation.reference import ReferenceIntersection, ReferenceRoad, WindowReference
from csnav.viz.style import INTERSECTION_COLOR, LANDMARK_COLOR, TILE_COLOR

#: Width-error colour bands: (upper bound on |measured / recorded - 1|, colour, label).
WIDTH_ERROR_BANDS: tuple[tuple[float, str, str], ...] = (
    (0.10, "#1a9850", "width error < 10 %"),
    (0.25, "#fdae61", "width error 10-25 %"),
    (math.inf, "#d73027", "width error >= 25 %"),
)
NOT_COMPARABLE_COLOR = "#9e9e9e"  # no recorded width, CSJ default fallback, or too few width samples
FALSE_POSITIVE_COLOR = "#e040fb"
PIECE_COLOR = "#7c4dff"
MISSED_COLOR = "#d73027"
TICK_COLOR = "#ffffff"
LEG_COLOR = "#00e5ff"
REFERENCE_COLOR = "#ffe600"  # the true features, from CSJ geometry
PRED_ROAD_FILL = "#0072B2"
PRED_INTERSECTION_FILL = "#56B4E9"

#: Deepest map zoom (basemaps are upscaled past their native levels; ~1 cm/px on screen).
MAX_ZOOM = 24

#: Width ticks drawn per road, evenly spaced over its width samples.
TICKS_PER_ROAD = 6


def _folium():
    try:
        import folium
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("csnav.viz.feature_map needs folium; install it with `uv sync --extra viz`") from exc
    return folium


def error_color(relative_error: float | None) -> str:
    """Colour for a relative width error (``measured / recorded - 1``); grey when not comparable."""
    if relative_error is None or not np.isfinite(relative_error):
        return NOT_COMPARABLE_COLOR
    for bound, color, _ in WIDTH_ERROR_BANDS:
        if abs(relative_error) < bound:
            return color
    return WIDTH_ERROR_BANDS[-1][1]


def _feature(geometry: dict[str, Any], info: str, **style: Any) -> dict[str, Any]:
    return {"type": "Feature", "geometry": geometry, "properties": {"info": info, **style}}


def _line(transform: Affine, points_px: Any) -> dict[str, Any]:
    return {"type": "LineString", "coordinates": pixels_to_lonlat(transform, points_px)}


def _row(name: str, value: Any) -> str:
    return f"<tr><td><b>{html.escape(name)}</b></td><td>{html.escape(str(value))}</td></tr>"


def _table(title: str, rows: list[tuple[str, Any]]) -> str:
    body = "".join(_row(k, v) for k, v in rows if v not in (None, ""))
    return f"<b>{html.escape(title)}</b><table>{body}</table>"


def _pct(v: float | None) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:+.1%}"


@dataclass
class _FrameGeometry:
    """Pixel -> metric helpers for one label raster (its affine; ENU Jacobian at the raster centre)."""

    transform: Affine
    jacobian: np.ndarray

    @classmethod
    def of(cls, label: PanopticLabel) -> _FrameGeometry:
        return cls(label.transform, pixel_jacobian_enu(label.transform, label.semantic.shape))

    @property
    def gsd_m(self) -> float:
        """Square-root pixel area in meters (the nominal GSD)."""
        return equal_area_scale_m(self.jacobian)


def _mask_features(
    semantic: np.ndarray,
    instance: np.ndarray,
    transform: Affine,
    describe: dict[int, str],
    road_fill: str,
    intersection_fill: str,
    shown_intersections: set[int],
) -> list[dict[str, Any]]:
    """Road/intersection polygons vectorized out of a panoptic raster, one GeoJSON Feature per piece.

    Intersection instances not in ``shown_intersections`` (those cut by the
    window edge, dropped from the extracted frame) are left out.
    """
    mask = semantic != int(PanopticClass.BACKGROUND)
    if not mask.any():
        return []
    features = []
    for geometry, value in rio_shapes(instance.astype(np.int32), mask=mask & (instance > 0), transform=transform):
        iid = int(value)
        pixels = instance == iid
        cls = int(np.bincount(semantic[pixels].astype(np.int64)).argmax()) if pixels.any() else 0
        if cls == int(PanopticClass.INTERSECTION) and iid not in shown_intersections:
            continue
        fill = road_fill if cls == int(PanopticClass.ROAD) else intersection_fill
        features.append(_feature(geometry, describe.get(iid, f"instance {iid}"), color=fill, fill=fill,
                                 weight=0.5, fill_opacity=0.35))  # fmt: skip
    return features


def _segment_rows(info: SegmentInfo | None) -> list[tuple[str, Any]]:
    if info is None:
        return []
    ids = ", ".join(info.segment_ids) if info.segment_ids else (info.segment_id or "")
    rows: list[tuple[str, Any]] = [("CSJ OBJECTID", ids), ("name", info.name or "")]
    if info.class_id == int(PanopticClass.ROAD):
        width = "-" if info.width_m is None else f"{info.width_m:.2f} m"
        rows.append(("recorded width", width + (" (CSJ default fallback)" if info.default_width_used else "")))
    else:
        rows.append(("intersection of", ", ".join(info.intersection_segment_ids)))
        if info.radius_m:
            rows.append(("rasterized radius", f"{info.radius_m:.2f} m"))
    return rows


@dataclass
class PredictionInput:
    """A model's output for one window: panoptic rasters (label pixel grid) and Stage A's features on them."""

    semantic: np.ndarray
    instance: np.ndarray
    frame: FrameObservation
    records: list[WidthRecord]
    scores: dict[int, float] = field(default_factory=dict)
    #: Unmatched road predictions lying on a true road: predicted id -> true road's instance id.
    pieces: dict[int, int] = field(default_factory=dict)


@dataclass
class _VintageLayers:
    imagery: list[tuple[str, list[list[float]]]] = field(default_factory=list)
    footprints: list[dict[str, Any]] = field(default_factory=list)
    gt_mask: list[dict[str, Any]] = field(default_factory=list)
    gt_features: list[dict[str, Any]] = field(default_factory=list)
    pred_mask: list[dict[str, Any]] = field(default_factory=list)
    pred_features: list[dict[str, Any]] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)


@dataclass
class _ReferenceFeature:
    """One true feature, drawn once however many vintages share it."""

    geometry: dict[str, Any]
    title: str
    rows: list[tuple[str, Any]]
    style: dict[str, Any]
    is_centerline: bool
    vintages: list[str] = field(default_factory=list)

    def to_feature(self) -> dict[str, Any]:
        shared = [("vintages", ", ".join(sorted(self.vintages)))]
        return _feature(self.geometry, _table(self.title, shared + self.rows), **self.style)


class FeatureMapBuilder:
    """Accumulates Stage A features window by window and renders the V5 review map.

    ``statistic`` (``"median"`` or ``"p75"``) is the width statistic used for
    colouring; tooltips show both. ``iou_thresh`` matches predicted to
    ground-truth instances (>= 0.5). ``min_width_samples`` is V6's
    threshold: a road with fewer width samples is drawn grey (not compared),
    as V6 excludes it. ``imagery_px`` is the longest side of the embedded
    per-window imagery (``0`` disables it). At most ``max_windows`` windows
    are kept **per vintage**; `add_window` returns ``False`` for a vintage
    that is already full.
    """

    def __init__(
        self,
        max_windows: int,
        statistic: str = "median",
        iou_thresh: float = 0.5,
        imagery_px: int = 1024,
        ticks_per_road: int = TICKS_PER_ROAD,
        min_width_samples: int = 5,
    ) -> None:
        if max_windows < 1:
            raise ValueError("max_windows must be >= 1")
        if statistic not in ("median", "p75"):
            raise ValueError(f"unknown width statistic {statistic!r}")
        self.max_windows = max_windows
        self.statistic = statistic
        self.iou_thresh = iou_thresh
        self.imagery_px = imagery_px
        self.ticks_per_road = ticks_per_road
        self.min_width_samples = min_width_samples
        self.windows = 0
        self._vintages: dict[str, _VintageLayers] = {}
        self._reference: dict[str, _ReferenceFeature] = {}  # keyed by title, geometry and facts
        self._errors: dict[tuple[str, bool, int], RoadError | IntersectionError] = {}  # the current window's
        self._bounds = [math.inf, math.inf, -math.inf, -math.inf]

    def full(self, vintage: str) -> bool:
        """Whether ``vintage`` already holds ``max_windows`` windows."""
        layers = self._vintages.get(vintage or "-")
        return layers is not None and layers.counts["windows"] >= self.max_windows

    # ------------------------------------------------------------------ windows

    def add_window(
        self,
        meta: TileMeta,
        label: PanopticLabel,
        gt_frame: FrameObservation,
        gt_records: list[WidthRecord],
        image: np.ndarray | None = None,
        prediction: PredictionInput | None = None,
        reference: WindowReference | None = None,
        errors: Iterable[RoadError | IntersectionError] = (),
    ) -> bool:
        """Add one window's features (WGS84 GeoJSON); ``False`` (nothing added) if its vintage is full.

        ``errors`` (`csnav.segmentation.feature_errors`, both sources) add each
        feature's distance from the reference to its tooltip.
        """
        if self.full(meta.vintage):
            return False
        self.windows += 1
        layers = self._vintages.setdefault(meta.vintage or "-", _VintageLayers())
        layers.counts["windows"] += 1
        geo = _FrameGeometry.of(label)
        segments = {s.instance_id: s for s in label.segments}
        rows, cols = label.semantic.shape
        corners = pixels_to_lonlat(label.transform, [[-0.5, -0.5], [cols - 0.5, -0.5], [cols - 0.5, rows - 0.5],
                                                     [-0.5, rows - 0.5], [-0.5, -0.5]])  # fmt: skip
        lons, lats = [c[0] for c in corners], [c[1] for c in corners]
        self._bounds = [min(self._bounds[0], *lons), min(self._bounds[1], *lats),
                        max(self._bounds[2], *lons), max(self._bounds[3], *lats)]  # fmt: skip

        if image is not None and self.imagery_px > 0:
            layers.imagery.append((self._jpeg(image), [[min(lats), min(lons)], [max(lats), max(lons)]]))

        if reference is not None:
            found = [f for road in reference.roads for f in self._reference_road(road, reference.frame)]
            found += [f for junction in reference.whole_intersections
                      for f in self._reference_intersection(junction, reference.frame)]  # fmt: skip
            block = meta.key.rsplit("/", 1)[-1]
            for item in found:
                item.rows.insert(0, ("window", block))
                key = json.dumps([item.title, item.geometry, item.rows])
                self._reference.setdefault(key, item).vintages.append(meta.vintage or "-")

        self._errors = {(e.source, isinstance(e, RoadError), e.instance_id): e for e in errors if e.instance_id}

        # Ground truth: mask + Stage A on the label.
        gt_by_id = {r.instance_id: r for r in gt_records}
        gt_desc = {iid: _table(f"GT label instance {iid}", _segment_rows(s)) for iid, s in segments.items()}
        layers.gt_mask.extend(_mask_features(label.semantic, label.instance, label.transform, gt_desc,
                                             LANDMARK_COLOR, INTERSECTION_COLOR,
                                             {j.instance_id for j in gt_frame.intersections}))  # fmt: skip
        for road in gt_frame.roads:
            layers.gt_features.extend(self._road(meta, "GT", road, geo, segments.get(road.instance_id),
                                                 gt_by_id.get(road.instance_id)))  # fmt: skip
        for junction in gt_frame.intersections:
            layers.gt_features.extend(self._intersection(meta, "GT", junction, geo, segments.get(junction.instance_id)))
        layers.counts["gt_roads"] += len(gt_frame.roads)
        layers.counts["gt_intersections"] += len(gt_frame.intersections)
        window_rows: list[tuple[str, Any]] = [
            ("vintage", meta.vintage), ("role", meta.role), ("spatial split", meta.spatial),
            ("GSD", f"{geo.gsd_m * 100:.1f} cm/px"), ("GT roads / intersections",
                                                        f"{len(gt_frame.roads)} / {len(gt_frame.intersections)}"),
            ("GT mean |width error|", self._mean_abs_error(gt_records)),
        ]  # fmt: skip

        if reference is not None:
            n_cut = len(reference.intersections) - len(reference.whole_intersections)
            window_rows.append(("intersections cut by the window edge (left out)", n_cut))

        if prediction is not None:
            self._add_prediction(meta, label, geo, segments, gt_frame, prediction, layers, window_rows, reference)

        layers.footprints.append(_feature({"type": "Polygon", "coordinates": [corners]}, _table(meta.key, window_rows),
                                     color=TILE_COLOR, fill=TILE_COLOR, weight=1.0, fill_opacity=0.0))  # fmt: skip
        return True

    def _add_prediction(self, meta, label, geo, segments, gt_frame, pred, layers, window_rows, reference) -> None:
        matches = match_instances(label.instance, pred.instance, self.iou_thresh)
        rec_by_id = {r.instance_id: r for r in pred.records}
        pred_desc = {}
        for pid in np.unique(pred.instance[pred.instance > 0]).tolist():
            gt_id, iou = matches.get(pid, (0, 0.0))
            rows = [("score", f"{pred.scores.get(pid, float('nan')):.2f}"),
                    ("matched GT instance", gt_id or "none (false positive)"),
                    ("IoU", f"{iou:.2f}" if gt_id else "")]  # fmt: skip
            pred_desc[pid] = _table(f"predicted instance {pid}", rows + _segment_rows(segments.get(gt_id)))
        layers.pred_mask.extend(_mask_features(pred.semantic, pred.instance, label.transform, pred_desc,
                                               PRED_ROAD_FILL, PRED_INTERSECTION_FILL,
                                               {j.instance_id for j in pred.frame.intersections}))  # fmt: skip
        matched_gt = set()
        for road in pred.frame.roads:
            gt_id, iou = matches.get(road.instance_id, (0, 0.0))
            matched_gt.add(gt_id)
            layers.pred_features.extend(
                self._road(meta, "prediction", road, geo, segments.get(gt_id), rec_by_id.get(road.instance_id),
                           match=(gt_id, iou), score=pred.scores.get(road.instance_id, road.score),
                           piece_of=pred.pieces.get(road.instance_id, 0))
            )  # fmt: skip
        for junction in pred.frame.intersections:
            gt_id, iou = matches.get(junction.instance_id, (0, 0.0))
            matched_gt.add(gt_id)
            gt_legs = None
            if gt_id:
                gt_legs = next((j.legs for j in gt_frame.intersections if j.instance_id == gt_id), None)
            layers.pred_features.extend(self._intersection(meta, "prediction", junction, geo, segments.get(gt_id),
                                                           match=(gt_id, iou), gt_legs=gt_legs))  # fmt: skip
        missed = [r for r in gt_frame.roads if r.instance_id not in matched_gt]
        for road in missed:
            info = _table(f"MISSED - GT road {road.instance_id} (no prediction with IoU >= {self.iou_thresh})",
                          [("window", meta.key)] + _segment_rows(segments.get(road.instance_id)))  # fmt: skip
            if reference is not None:  # where the road truly is
                line = shapes.to_wgs84(reference.road(road.instance_id).in_window, reference.frame)
                parts = [{"type": "LineString", "coordinates": part} for part in shapes.line_parts(line)]
            else:
                parts = [_line(geo.transform, road.polyline_px)] if len(road.polyline_px) else []
            for geometry in parts:
                layers.pred_features.append(_feature(geometry, info, color=MISSED_COLOR, weight=6, dash="2 6",
                                                     fill_opacity=0.0))  # fmt: skip
        n_pieces = sum(1 for r in pred.frame.roads if r.instance_id not in matches and r.instance_id in pred.pieces)
        n_fp = sum(1 for r in pred.frame.roads if r.instance_id not in matches) - n_pieces
        layers.counts["pred_roads"] += len(pred.frame.roads)
        layers.counts["pred_intersections"] += len(pred.frame.intersections)
        layers.counts["false_positive_roads"] += n_fp
        layers.counts["missed_roads"] += len(missed)
        layers.counts["road_pieces"] += n_pieces
        window_rows += [
            ("predicted roads / intersections", f"{len(pred.frame.roads)} / {len(pred.frame.intersections)}"),
            ("false-positive / missed roads", f"{n_fp} / {len(missed)}"),
            ("pieces of true roads", n_pieces),
            ("prediction mean |width error|", self._mean_abs_error(pred.records)),
        ]

    def reference_features(self, centerlines: bool) -> list[dict[str, Any]]:
        """The reference as GeoJSON features: its centerlines, or else its width ticks, junction circles and legs."""
        return [f.to_feature() for f in self._reference.values() if f.is_centerline == centerlines]

    def _reference_road(self, road: ReferenceRoad, frame: LocalFrame) -> list[_ReferenceFeature]:
        """True centerline inside the window, and true-width ticks perpendicular to it on the ground."""
        title = f"REFERENCE road {road.instance_id}"
        rows = [*_segment_rows(road.info), ("length in window", f"{road.in_window.length:.1f} m"),
                ("length clear of intersections", f"{road.measurable.length:.1f} m")]  # fmt: skip
        out = []
        ticks = road.width_ticks(self.ticks_per_road)
        if ticks:
            geometry = mapping(shapes.to_wgs84(MultiLineString([t.tolist() for t in ticks]), frame))
            out.append(_ReferenceFeature(geometry, title, list(rows),
                                         {"color": REFERENCE_COLOR, "weight": 1.5, "fill_opacity": 0.0}, False))  # fmt: skip
        for part in shapes.line_parts(road.in_window):
            geometry = mapping(shapes.to_wgs84(LineString(part), frame))
            out.append(_ReferenceFeature(geometry, title, list(rows),
                                         {"color": REFERENCE_COLOR, "weight": 2.5, "fill_opacity": 0.0}, True))  # fmt: skip
        return out

    def _reference_intersection(self, junction: ReferenceIntersection, frame: LocalFrame) -> list[_ReferenceFeature]:
        """True junction circle and a ray along each true leg, starting at the true centre."""
        color = REFERENCE_COLOR
        bearings = ", ".join(f"{b:.0f}" for b in junction.leg_bearings_deg)
        title = f"REFERENCE intersection {junction.instance_id}"
        rows = [("legs", junction.legs), ("leg bearings (deg from north)", bearings), *_segment_rows(junction.info)]
        east, north = junction.center
        circle = mapping(shapes.to_wgs84(Point(east, north).buffer(junction.radius_m), frame))
        out = [_ReferenceFeature(circle, title, list(rows), {"color": color, "fill": color, "weight": 2,
                                                             "fill_opacity": 0.15}, False)]  # fmt: skip
        reach = 1.6 * junction.radius_m
        rays = [[(east, north), (east + reach * math.sin(math.radians(b)), north + reach * math.cos(math.radians(b)))]
                for b in junction.leg_bearings_deg]  # fmt: skip
        if rays:
            geometry = mapping(shapes.to_wgs84(MultiLineString(rays), frame))
            out.append(_ReferenceFeature(geometry, title, list(rows), {"color": color, "weight": 2, "fill_opacity": 0.0},
                                         False))  # fmt: skip
        return out

    def _mean_abs_error(self, records: list[WidthRecord]) -> str:
        errs = [abs(r.relative_error(self.statistic)) for r in records
                if not r.default_width_used and r.n_width_samples >= self.min_width_samples]  # fmt: skip
        errs = [e for e in errs if np.isfinite(e)]
        return f"{np.mean(errs):.1%} over {len(errs)} roads" if errs else "-"

    def _road(self, meta, source, road: RoadObservation, geo: _FrameGeometry, info: SegmentInfo | None,
              record: WidthRecord | None, match: tuple[int, float] | None = None, score: float | None = None,
              piece_of: int = 0):  # fmt: skip
        gsd = geo.gsd_m
        is_fp = match is not None and not match[0]
        reason = None if is_fp else self._not_comparable(info, record, road)
        rel = record.relative_error(self.statistic) if (record is not None and reason is None) else None
        color = (PIECE_COLOR if piece_of else FALSE_POSITIVE_COLOR) if is_fp else error_color(rel)
        what = f" - PIECE of GT road {piece_of}" if piece_of else " - FALSE POSITIVE (no GT match)"
        title = f"{source} road {road.instance_id}" + (what if is_fp else "")
        rows: list[tuple[str, Any]] = [("window", meta.key), ("vintage", meta.vintage)]
        if match is not None:
            rows += [("score", f"{score:.2f}" if score is not None else ""),
                     ("matched GT instance", match[0] or "none"), ("IoU", f"{match[1]:.2f}" if match[0] else "")]  # fmt: skip
        rows += _segment_rows(info)
        rows += [
            ("measured width (median)", f"{road.width_px_median * gsd:.2f} m ({road.width_px_median:.1f} px)"),
            ("measured width (p75)", f"{road.width_px_p75 * gsd:.2f} m ({road.width_px_p75:.1f} px)"),
            (f"width error ({self.statistic})", _pct(rel) if rel is not None else "not compared"),
            ("why not compared (grey)", reason or ""),
            ("width IQR", f"{road.width_px_iqr * gsd:.2f} m" + ("  (occlusion suspected)"
                                                                   if road.occlusion_suspected else "")),
            ("width samples", road.n_width_samples),
            ("length", f"{road.length_px * gsd:.1f} m ({road.length_px:.0f} px)"),
            ("touches window edge", "yes" if road.touches_border else "no"),
            ("touches intersections", ", ".join(map(str, road.intersection_ids)) or "none"),
            ("centerline fit", f"degree {road.poly_degree}, residual {road.fit_rms_px * gsd:.2f} m"
                               + (" - POOR FIT (bend sharper than a cubic)" if road.poor_fit else "")),
        ]  # fmt: skip
        rows += self._error_rows(source, road)
        tip = _table(title, rows)
        out = []
        ticks = self._ticks(road, geo.transform)  # drawn first, so the coloured centerline stays on top
        if ticks:
            out.append(_feature({"type": "MultiLineString", "coordinates": ticks}, tip, color=TICK_COLOR,
                                weight=1.5, fill_opacity=0.0))  # fmt: skip
        if len(road.polyline_px) > 1:
            out.append(_feature(_line(geo.transform, road.polyline_px), tip, color=color, weight=5,
                                dash="8 6" if is_fp else None, fill_opacity=0.0))  # fmt: skip
        return out

    def _not_comparable(self, info: SegmentInfo | None, record: WidthRecord | None, road: RoadObservation) -> str | None:
        """Why a (non-false-positive) road's width is not compared with CSJ, or ``None`` when it is.

        Mirrors `WidthCalibrationSummary`'s exclusions, so grey on the map
        means "not in V6" too.
        """
        if info is None:
            return "no ground-truth segment behind this instance"
        if info.class_id != int(PanopticClass.ROAD):
            return "matched ground-truth instance is an intersection, not a road"
        if info.width_m is None:
            return "CSJ record has no width"
        if info.default_width_used:
            return "recorded width is the CSJ default fallback, not a measured width"
        if not road.poly_degree:
            return "too little of the road's own edges is in view to fit a centerline"
        if road.n_width_samples < self.min_width_samples:
            return (f"{road.n_width_samples} width sample(s) < min_width_samples ({self.min_width_samples}): "
                    "too little centerline clear of intersections and the window edge")  # fmt: skip
        if record is None or not np.isfinite(record.relative_error(self.statistic)):
            return "no width measurement"
        return None

    def _error_rows(self, source: str, obs: RoadObservation | IntersectionObservation) -> list[tuple[str, Any]]:
        """Tooltip rows: the feature's distance from the reference."""
        e = self._errors.get(("gt" if source == "GT" else "pred", isinstance(obs, RoadObservation), obs.instance_id))
        if e is None:
            return []
        if e.status != "scored":
            return [("vs. reference", e.status.replace("_", " "))]
        if isinstance(e, RoadError):
            return [("vs. reference: centerline offset", f"{e.offset_median_m:.2f} m median, {e.offset_p95_m:.2f} m p95"),
                    ("vs. reference: heading", f"{e.heading_error_deg:.1f} deg"),
                    ("vs. reference: length covered", f"{e.coverage:.0%}")]  # fmt: skip
        return [("vs. reference: centre offset", f"{e.position_error_m:.2f} m"),
                ("vs. reference: radius", f"{e.radius_error_m:+.2f} m"),
                ("vs. reference: legs", f"{e.legs} extracted, {e.true_legs} true"),
                ("vs. reference: worst leg bearing", f"{e.leg_bearing_error_deg:.0f} deg")]  # fmt: skip

    def _ticks(self, road: RoadObservation, transform: Affine) -> list[list[list[float]]]:
        sections = road.width_sections_px
        if not len(sections):
            return []
        idx = np.unique(np.linspace(0, len(sections) - 1, min(self.ticks_per_road, len(sections))).astype(int))
        return [pixels_to_lonlat(transform, sections[i]) for i in idx]

    def _intersection(self, meta, source, junction: IntersectionObservation, geo: _FrameGeometry,
                      info: SegmentInfo | None, match: tuple[int, float] | None = None, gt_legs: int | None = None):  # fmt: skip
        is_fp = match is not None and not match[0]
        color = FALSE_POSITIVE_COLOR if is_fp else LEG_COLOR
        title = f"{source} intersection {junction.instance_id}" + (" - FALSE POSITIVE" if is_fp else "")
        legs = f"{junction.legs}" + (f" (GT {gt_legs})" if gt_legs is not None else "")
        rows: list[tuple[str, Any]] = [("window", meta.key), ("vintage", meta.vintage), ("legs extracted", legs)]
        if match is not None:
            rows += [("score", f"{junction.score:.2f}"), ("matched GT instance", match[0] or "none"),
                     ("IoU", f"{match[1]:.2f}" if match[0] else "")]  # fmt: skip
        rows += [("equivalent radius", f"{junction.radius_px * geo.gsd_m:.2f} m ({junction.radius_px:.1f} px)"),
                 ("touches window edge", "yes" if junction.touches_border else "no")] + _segment_rows(info)  # fmt: skip
        rows += self._error_rows(source, junction)
        tip = _table(title, rows)
        c = np.asarray(junction.centroid_px, dtype=float)
        # A circle on the ground, so an ellipse in a raster whose pixels are not square.
        r, to_px = max(junction.radius_px * geo.gsd_m, 1e-6), np.linalg.inv(geo.jacobian).T
        theta = np.linspace(0.0, 2.0 * np.pi, 49)
        ring = c + r * np.column_stack([np.cos(theta), np.sin(theta)]) @ to_px
        out = [_feature({"type": "Polygon", "coordinates": [pixels_to_lonlat(geo.transform, ring)]}, tip,
                        color=color, fill=color, weight=2, fill_opacity=0.15)]  # fmt: skip
        if junction.leg_directions_px:
            rays = [pixels_to_lonlat(geo.transform, [c, c + 1.6 * r * np.asarray(d) / np.linalg.norm(geo.jacobian @ d)])
                    for d in junction.leg_directions_px]  # fmt: skip
            out.append(_feature({"type": "MultiLineString", "coordinates": rays}, tip, color=color, weight=3,
                                fill_opacity=0.0))  # fmt: skip
        return out

    def _jpeg(self, image: np.ndarray) -> str:
        img = Image.fromarray(np.ascontiguousarray(image[..., :3]).astype(np.uint8))
        scale = min(1.0, self.imagery_px / max(img.size))
        if scale < 1.0:
            img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # ------------------------------------------------------------------ render

    def build(self, title: str = "V5 - Stage A feature extraction"):
        """The folium map: basemaps, then per-vintage layer groups (only the first vintage shown initially)."""
        if not self.windows:
            raise ValueError("no windows added")
        folium = _folium()
        from folium.plugins import GroupedLayerControl

        from csnav.viz.map_view import base_map

        xmin, ymin, xmax, ymax = self._bounds
        fmap = base_map(((ymin + ymax) / 2, (xmin + xmax) / 2), zoom=18, include_imagery=True)
        # Native imagery is ~6 cm/px: allow zooming past the basemaps' native levels (upscaled).
        fmap.options["max_zoom"] = MAX_ZOOM
        for child in fmap._children.values():
            if isinstance(child, folium.TileLayer):
                child.options["max_native_zoom"] = child.options.get("max_native_zoom") or child.options.get("max_zoom", 18)
                child.options["max_zoom"] = MAX_ZOOM
        # Fixed stacking, whatever order layers are toggled in (Leaflet re-adds a toggled layer on top):
        # imagery < masks < footprints < reference widths and junctions < Stage A features (default
        # overlay pane, z 400) < reference centerlines. The junction circles stay below Stage A so
        # their fill does not take the hover from the extracted features.
        for pane, z in (("v5imagery", 250), ("v5masks", 350), ("v5tiles", 380), ("v5refshapes", 390),
                        ("v5reflines", 450)):  # fmt: skip
            folium.map.CustomPane(pane, z_index=z).add_to(fmap)
        groups: dict[str, list] = {}
        if self._reference:
            members = []
            for centerlines, name, pane in ((True, "reference centerlines", "v5reflines"),
                                            (False, "reference widths, intersections + legs", "v5refshapes")):  # fmt: skip
                fg = folium.FeatureGroup(name=name, show=True)
                self._geojson(folium, self.reference_features(centerlines), pane).add_to(fg)
                fg.add_to(fmap)
                members.append(fg)
            groups["REFERENCE (CSJ truth, all vintages)"] = members
        for i, (vintage, layers) in enumerate(sorted(self._vintages.items())):
            show = i == 0
            c = layers.counts
            members = []
            if layers.imagery:
                fg = folium.FeatureGroup(name=f"{vintage} imagery ({len(layers.imagery)} windows)", show=show)
                for url, bounds in layers.imagery:
                    folium.raster_layers.ImageOverlay(image=url, bounds=bounds, opacity=1.0, pane="v5imagery").add_to(fg)
                members.append(fg)
            spec = [
                (layers.footprints, f"{vintage} window footprints ({len(layers.footprints)})", show, "v5tiles"),
                (layers.gt_mask, f"{vintage} GT label mask", False, "v5masks"),
                (layers.gt_features, f"{vintage} GT Stage A ({c['gt_roads']} roads, "
                                     f"{c['gt_intersections']} intersections)", show and not self._reference, None),
            ]  # fmt: skip
            if layers.pred_features or layers.pred_mask:
                spec += [
                    (layers.pred_mask, f"{vintage} predicted mask", False, "v5masks"),
                    (layers.pred_features, f"{vintage} prediction Stage A ({c['pred_roads']} roads, "
                                           f"{c['false_positive_roads']} FP, {c['missed_roads']} missed"
                                           + (f", {c['road_pieces']} pieces)" if c['road_pieces'] else ")"), False, None),
                ]  # fmt: skip
            for features, name, visible, pane in spec:
                fg = folium.FeatureGroup(name=name, show=visible)
                self._geojson(folium, features, pane).add_to(fg)
                members.append(fg)
            for fg in members:
                fg.add_to(fmap)
            groups[f"vintage {vintage}"] = members
        folium.LayerControl(collapsed=False, position="topleft").add_to(fmap)
        GroupedLayerControl(groups=groups, exclusive_groups=False, collapsed=False, position="topright").add_to(fmap)
        fmap.get_root().html.add_child(folium.Element(self._legend(title)))
        fmap.fit_bounds([[ymin, xmin], [ymax, xmax]])
        return fmap

    @staticmethod
    def _geojson(folium, features: list[dict[str, Any]], pane: str | None = None):
        def style(feature):
            p = feature["properties"]
            return {"color": p.get("color", "#000"), "weight": p.get("weight", 2), "fillColor": p.get("fill", p.get("color")),
                    "fillOpacity": p.get("fill_opacity", 0.0), "dashArray": p.get("dash")}  # fmt: skip

        kwargs: dict[str, Any] = {"style_function": style}
        if pane:
            kwargs["pane"] = pane
        if features:  # GeoJsonTooltip needs at least one feature to check its field against
            kwargs["tooltip"] = folium.GeoJsonTooltip(fields=["info"], labels=False, sticky=True)
        return folium.GeoJson({"type": "FeatureCollection", "features": features}, **kwargs)

    def _legend(self, title: str) -> str:
        items = [
            ("REFERENCE (CSJ truth): centerline, width ticks, junction circle + legs", REFERENCE_COLOR, "line"),
        ]
        items += [(f"Stage A centerline, {label}", color, "line") for _, color, label in WIDTH_ERROR_BANDS]
        items += [
            ("width not compared (no recorded width / CSJ default / too few samples; see tooltip)",
             NOT_COMPARABLE_COLOR, "line"),
            ("Stage A width ticks (measured at a sample)", TICK_COLOR, "tick"),
            ("Stage A intersection ring + extracted legs", LEG_COLOR, "line"),
            ("false positive (prediction, no GT match)", FALSE_POSITIVE_COLOR, "dash"),
            ("piece of a GT road (prediction)", PIECE_COLOR, "dash"),
            ("missed GT road (no prediction match)", MISSED_COLOR, "dot"),
            ("GT label: road / intersection", LANDMARK_COLOR, "box"),
            ("predicted mask: road", PRED_ROAD_FILL, "box"),
        ]
        rows = "".join(
            f'<div><span style="display:inline-block;width:22px;height:{"10px" if kind == "box" else "0"};'
            f'margin:0 6px 3px 0;vertical-align:middle;'
            + (f"background:{c};border:1px solid #666" if kind == "box"
               else f"border-top:3px solid {c};outline:3px solid #555" if kind == "tick"
               else f"border-top:3px {'dashed' if kind == 'dash' else 'dotted' if kind == 'dot' else 'solid'} {c}")
            + f'"></span>{html.escape(label)}</div>'
            for label, c, kind in items
        )  # fmt: skip
        return (
            '<div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:white;padding:8px 10px;'
            'border:1px solid #999;font:12px sans-serif;color:#222;max-width:340px">'
            f"<b>{html.escape(title)}</b><div style='margin:2px 0 4px'>Centerline colour: {self.statistic} width "
            f"vs. CSJ recorded width. {self.windows} windows. Hover any feature for its numbers.</div>{rows}</div>"
        )


def save_feature_map(fmap: Any, path: str | Path) -> Path:
    """Write the map to a self-contained HTML file, creating parent directories."""
    from csnav.viz.map_view import save_map

    return save_map(fmap, path)
