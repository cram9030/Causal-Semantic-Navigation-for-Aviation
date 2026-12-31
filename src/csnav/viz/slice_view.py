"""V4, step-5 scope: projected vs. actual field of view, slice by slice (Phase 3 plan §8).

For each selected simulated slice this shows what N1-N3 hand to N4, next to
the truth the runtime never sees:

* **Footprints.** ``F`` at the predicted state x̂_t, the tube-dilated ``F⁺``
  that N2 queries, and the footprint at the true state x_t, with both states
  and the prediction error Δ = x̂_t - x_t between them.
* **N2 candidates.** Manifest roads and intersections returned for ``F⁺``;
  manifest roads just outside it are drawn grey for context.
* **N3 through x̂_t.** Stage A's centerlines and intersections projected
  through the predicted state: what N4 receives.
* **N3 through x_t.** The same pixels projected through the true state; they
  should lie on the manifest geometry, and their distance from it is Stage A's
  own error.
* **Frame panel** (click the x̂_t marker). The camera frame: imagery when
  tiles are available, the segmentation N3 used, Stage A's centerlines, and
  the candidate roads projected into the image through x̂_t and through x_t.

Every observed detection is scored against the exact flat-ground relation of
§6.4: on flat ground a point seen at ``p`` (true frame) is projected to
``ρ_h (p + Δ)`` in the slice frame of x̂_t, with ``ρ_h = ĥ_AGL / h_AGL``. So
the expected measurement of the detection's true landmark ``k`` is
``W = ρ_h W_k``, ``o = ρ_h (o_k(x̂_t) + n_k·Δ)``, ``q = ρ_h (q_j + Δ)``; the
residual from that is what Stage A, segmentation and terrain add. N4's
mechanisms are fitted to those residuals, so this is the view that says
whether the inputs to step 6 are sound.

This is offline review code: it uses the simulator and the true identities,
which the runtime path never may. The number of slices is bounded by the
caller (``causal_model.slice_view``), and only the selected slices' records
are kept.
"""

from __future__ import annotations

import base64
import html
import io
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, mapping

from csnav.data.ground_truth.labels import PanopticClass
from csnav.geometry.polyline import axial_difference_deg
from csnav.geometry.camera import Camera
from csnav.scene_graph.expected import (
    ExpectedFeatures,
    ExpectedIntersection,
    ExpectedRoad,
)
from csnav.scene_graph.metric import (
    MetricIntersection,
    MetricObservation,
    MetricRoad,
    to_metric,
)
from csnav.scene_graph.slice_builder import SliceBuilder, SliceEvidence
from csnav.scene_graph.slice_pose import SlicePose
from csnav.sim.frames import (
    CameraFrameLabel,
    StreetIndex,
    TileMosaic,
    camera_view,
    render_imagery_frame,
    render_label_frame,
)
from csnav.sim.segmenters import Segmentation, SegmentationSource
from csnav.sim.track_io import StoredSlice
from csnav.trajectory.manifest import LandmarkManifest, ManifestBundle

HAT_COLOR = "#ff7f0e"  # through x̂_t (what N4 receives)
TRUE_COLOR = "#17becf"  # through x_t
CANDIDATE_COLOR = "#2ca02c"
CONTEXT_COLOR = "#9e9e9e"
MISSED_COLOR = "#d62728"  # a real detection whose landmark N2 did not return
FALSE_POSITIVE_COLOR = "#e377c2"
TRACK_COLORS = ("#1f77b4", "#9467bd", "#8c564b", "#bcbd22", "#17becf", "#7f7f7f")

#: Detection status, against N2's candidate set.
MATCHED, NOT_CANDIDATE, FALSE_POSITIVE = "matched", "not_candidate", "false_positive"


@dataclass(frozen=True)
class DetectionRecord:
    """One detection of one slice, scored against its true landmark (meters, degrees; nan where N/A).

    ``kind`` is ``"road"`` or ``"intersection"``; ``status`` one of
    ``matched`` (its true landmark is an N2 candidate), ``not_candidate``
    (it is not: an N2 miss) or ``false_positive`` (no true landmark).
    ``landmark_id`` is the candidate it truly is. ``rho_h`` is
    ``ĥ_AGL / h_AGL``; ``delta_east_m``/``delta_north_m`` are Δ in the slice
    frame. Roads: ``width_m`` (the configured statistic), ``expected_width_m`` =
    ``ρ_h W_k``, ``width_error`` = relative error; ``offset_m`` (along
    ``n_k``), ``candidate_offset_m`` = ``o_k(x̂_t)``, ``innovation_m`` =
    their difference, ``expected_innovation_m`` = ``ρ_h (o_k + n_k·Δ) - o_k``,
    ``offset_residual_m``; ``bearing_error_deg``. Intersections: ``legs``,
    ``expected_legs``, ``position_residual_m`` = ``|q_d - ρ_h (q_j + Δ)|``,
    ``cut``.
    """

    track: int
    index: int
    kind: str
    instance_id: int
    status: str
    landmark_id: str
    true_segment_ids: str
    rho_h: float
    delta_east_m: float
    delta_north_m: float
    score: float
    width_m: float = math.nan
    expected_width_m: float = math.nan
    width_error: float = math.nan
    n_width_samples: int = 0
    offset_m: float = math.nan
    candidate_offset_m: float = math.nan
    innovation_m: float = math.nan
    expected_innovation_m: float = math.nan
    offset_residual_m: float = math.nan
    bearing_deg: float = math.nan
    bearing_error_deg: float = math.nan
    has_centerline: bool = False
    legs: int = 0
    expected_legs: int = 0
    position_residual_m: float = math.nan
    cut: bool = False

    @classmethod
    def columns(cls) -> list[str]:
        """CSV column order."""
        return [f.name for f in fields(cls)]


@dataclass(frozen=True)
class SliceReview:
    """Everything V4 shows for one slice.

    ``evidence`` is N1-N3 through x̂_t (what N4 receives); ``through_truth``
    the same pixels projected through the true state; ``truth_pose`` the true
    state's pose; ``delta_enu`` Δ = x̂_t - x_t in x̂_t's slice frame (m);
    ``rho_h`` = ĥ_AGL / h_AGL; ``context`` manifest roads near ``F⁺`` that are
    not candidates; ``image`` the rendered imagery (``None`` without tiles).
    """

    stored: StoredSlice
    label: CameraFrameLabel
    segmentation: Segmentation
    evidence: SliceEvidence
    truth_pose: SlicePose
    through_truth: MetricObservation
    delta_enu: np.ndarray
    rho_h: float
    context: tuple[ExpectedRoad, ...]
    records: tuple[DetectionRecord, ...]
    image: np.ndarray | None


def _truth_pose(stored: StoredSlice, evidence: SliceEvidence) -> SlicePose:
    truth = stored.truth
    prediction = replace(truth.prediction, waypoint=truth.state)
    return SlicePose.from_prediction(prediction, evidence.pose.camera, truth.attitude, stored.ground_height_m)


def _road_records(review_base: dict[str, Any], evidence: SliceEvidence, label: CameraFrameLabel,
                  seg: Segmentation, delta: np.ndarray, rho: float, statistic: str) -> list[DetectionRecord]:  # fmt: skip
    info = {s.instance_id: s for s in label.segments}
    candidates = {r.segment_id: r for r in evidence.candidates.roads}
    out = []
    for road in evidence.observation.roads:
        true_id = seg.true_instance.get(road.instance_id, 0)
        truth = info.get(true_id)
        ids = tuple(truth.segment_ids or ((truth.segment_id,) if truth.segment_id else ())) if truth else ()
        base = dict(review_base, kind="road", instance_id=road.instance_id, score=road.score,
                    true_segment_ids=" ".join(ids), has_centerline=road.has_centerline,
                    n_width_samples=road.n_width_samples, width_m=road.width_m(statistic),
                    bearing_deg=road.bearing_deg)  # fmt: skip
        if truth is None:
            out.append(DetectionRecord(status=FALSE_POSITIVE, landmark_id="", **base))
            continue
        matches = [candidates[i] for i in ids if i in candidates]
        if not matches:
            out.append(DetectionRecord(status=NOT_CANDIDATE, landmark_id="", **base))
            continue

        def scored(k: ExpectedRoad, road: MetricRoad = road) -> dict[str, Any]:
            offset = road.offset_along(k.normal_enu) if road.has_centerline else math.nan
            expected = rho * (k.offset_m + float(k.normal_enu @ delta))
            width = rho * k.width_m
            return {
                "landmark_id": k.segment_id, "expected_width_m": width,
                "width_error": road.width_m(statistic) / width - 1.0 if width > 0 else math.nan,
                "offset_m": offset, "candidate_offset_m": k.offset_m, "innovation_m": offset - k.offset_m,
                "expected_innovation_m": expected - k.offset_m, "offset_residual_m": offset - expected,
                "bearing_error_deg": axial_difference_deg(road.bearing_deg, k.bearing_deg)
                if road.has_centerline else math.nan,
            }  # fmt: skip

        options = [scored(k) for k in matches]
        best = min(options, key=lambda o: abs(o["offset_residual_m"]) if math.isfinite(o["offset_residual_m"]) else math.inf)
        out.append(DetectionRecord(status=MATCHED, **base, **best))
    return out


def _junction_records(review_base: dict[str, Any], evidence: SliceEvidence, label: CameraFrameLabel,
                      seg: Segmentation, delta: np.ndarray, rho: float) -> list[DetectionRecord]:  # fmt: skip
    info = {s.instance_id: s for s in label.segments}
    out = []
    for q in evidence.observation.intersections:
        truth = info.get(seg.true_instance.get(q.instance_id, 0))
        ids = set(truth.intersection_segment_ids) if truth else set()
        base = dict(review_base, kind="intersection", instance_id=q.instance_id, score=q.score,
                    true_segment_ids=" ".join(sorted(ids)), legs=q.legs, cut=q.cut)  # fmt: skip
        if truth is None:
            out.append(DetectionRecord(status=FALSE_POSITIVE, landmark_id="", **base))
            continue
        sharing = [j for j in evidence.candidates.intersections if ids & set(j.segment_ids)]
        if not sharing:
            out.append(DetectionRecord(status=NOT_CANDIDATE, landmark_id="", **base))
            continue

        def residual(j: ExpectedIntersection, q: MetricIntersection = q) -> float:
            return float(np.linalg.norm(q.position_enu - rho * (j.position_enu + delta)))

        best = min(sharing, key=lambda j: (-len(ids & set(j.segment_ids)), residual(j)))
        out.append(DetectionRecord(status=MATCHED, landmark_id=" ".join(best.segment_ids),
                                   expected_legs=best.legs, position_residual_m=residual(best), **base))  # fmt: skip
    return out


@dataclass(frozen=True)
class RenderedSlice:
    """The camera's view of one stored slice from its true state, segmented. ``image`` is ``None`` without tiles."""

    label: CameraFrameLabel
    segmentation: Segmentation
    image: np.ndarray | None


def render_slice(
    stored: StoredSlice, streets: StreetIndex, segmenter: SegmentationSource, camera: Camera, gt_builder: Any,
    mosaic: TileMosaic | None = None,
) -> RenderedSlice:  # fmt: skip
    """Render the frame at the true state over ``stored.ground_height_m``, and segment it."""
    truth = stored.truth
    view = camera_view(camera, truth.state, truth.attitude, stored.ground_height_m)
    label = render_label_frame(gt_builder, streets, view)
    image = None
    if mosaic is not None:
        rgb, covered = render_imagery_frame(mosaic, view)
        image = rgb if covered.any() else None
    return RenderedSlice(label, segmenter.segment(label, image), image)


def review_slice(
    stored: StoredSlice,
    streets: StreetIndex,
    segmenter: SegmentationSource,
    builder: SliceBuilder,
    manifests: ManifestBundle | LandmarkManifest,
    gt_builder: Any,
    mosaic: TileMosaic | None = None,
    width_statistic: str = "p75",
) -> SliceReview:
    """Render, segment and run N1-N3 for one stored slice, then score it against the truth.

    N2 and N3 run through the stored prediction x̂_t with the true attitude
    (a known input) and ``builder``'s ground. ``manifests`` is the pinned
    bundle (the window is picked by arc length) or one manifest.
    """
    rendered = render_slice(stored, streets, segmenter, builder.camera, gt_builder, mosaic)
    prediction = stored.truth.prediction
    manifest = manifests if isinstance(manifests, LandmarkManifest) else SliceBuilder.manifest_for(manifests, prediction)
    evidence = builder.build(prediction, stored.truth.attitude, manifest, rendered.segmentation)
    return review_evidence(stored, rendered, evidence, manifest, width_statistic)


def review_evidence(
    stored: StoredSlice, rendered: RenderedSlice, evidence: SliceEvidence, manifest: LandmarkManifest,
    width_statistic: str = "p75",
) -> SliceReview:  # fmt: skip
    """Score evidence against the truth, whichever prediction it was built through."""
    truth, label, seg = stored.truth, rendered.label, rendered.segmentation
    pose = evidence.pose
    truth_pose = _truth_pose(stored, evidence)
    through_truth = to_metric(evidence.observation.pixels, truth_pose)
    delta = -pose.from_wgs84(np.array([[truth.state.lon, truth.state.lat]]))[0]
    rho = pose.agl_m / truth_pose.agl_m
    nearby = pose.to_wgs84_polygon(evidence.candidates.dilated_footprint_enu.buffer(evidence.candidates.tube_radius_m))
    chosen = {r.segment_id for r in evidence.candidates.roads}
    context = tuple(ExpectedFeatures.for_road(r, pose) for r in manifest.query(nearby) if r.segment_id not in chosen)
    base = {"track": stored.track, "index": truth.index, "rho_h": rho,
            "delta_east_m": float(delta[0]), "delta_north_m": float(delta[1])}  # fmt: skip
    records = (*_road_records(base, evidence, label, seg, delta, rho, width_statistic),
               *_junction_records(base, evidence, label, seg, delta, rho))  # fmt: skip
    return SliceReview(stored, label, seg, evidence, truth_pose, through_truth, delta, rho, context, records, rendered.image)


# --------------------------------------------------------------------------- summary


def _finite(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    return arr[np.isfinite(arr)]


def _stat(values: np.ndarray, fn) -> float | None:
    return None if values.size == 0 else round(float(fn(values)), 4)


class SliceSummary:
    """Running totals over the reviewed slices (constant memory beyond the records of shown slices)."""

    def __init__(self, min_width_samples: int = 5) -> None:
        self.min_width_samples = min_width_samples
        self.records: list[DetectionRecord] = []
        self.slices = 0
        self.candidates = 0
        self.delta_m: list[float] = []

    def add(self, review: SliceReview) -> None:
        self.slices += 1
        self.candidates += len(review.evidence.candidates.roads)
        self.delta_m.append(float(np.linalg.norm(review.delta_enu)))
        self.records.extend(review.records)

    def to_dict(self) -> dict[str, Any]:
        """The metrics ``dvc metrics show`` reports (meters, degrees, fractions)."""
        roads = [r for r in self.records if r.kind == "road"]
        junctions = [r for r in self.records if r.kind == "intersection"]

        def recall(rs: list[DetectionRecord]) -> float | None:
            real = [r for r in rs if r.status != FALSE_POSITIVE]
            return None if not real else round(sum(r.status == MATCHED for r in real) / len(real), 4)

        measured = [r for r in roads if r.status == MATCHED and r.has_centerline
                    and r.n_width_samples >= self.min_width_samples]  # fmt: skip
        width = _finite(r.width_error for r in measured)
        offset = _finite(r.offset_residual_m for r in measured)
        bearing = _finite(abs(r.bearing_error_deg) for r in measured)
        whole = _finite(r.position_residual_m for r in junctions if r.status == MATCHED and not r.cut)
        legs = [r for r in junctions if r.status == MATCHED and not r.cut]
        delta = np.asarray(self.delta_m)
        return {
            "slices": self.slices,
            "roads_observed": len(roads),
            "intersections_observed": len(junctions),
            "false_positives": sum(r.status == FALSE_POSITIVE for r in self.records),
            "candidate_roads_per_slice": round(self.candidates / self.slices, 2) if self.slices else None,
            "prediction_error_m": {"mean": _stat(delta, np.mean), "max": _stat(delta, np.max)},
            "n2_recall": {"roads": recall(roads), "intersections": recall(junctions)},
            "road_width_error": {"n": int(width.size), "median": _stat(width, np.median),
                                 "p90_abs": _stat(np.abs(width), lambda a: np.percentile(a, 90))},
            "road_offset_residual_m": {"n": int(offset.size), "rms": _stat(offset, lambda a: np.sqrt(np.mean(a**2))),
                                       "p90_abs": _stat(np.abs(offset), lambda a: np.percentile(a, 90))},
            "road_bearing_error_deg": {"p90_abs": _stat(bearing, lambda a: np.percentile(a, 90))},
            "intersection_position_residual_m": {"n": int(whole.size), "median": _stat(whole, np.median),
                                                 "p90": _stat(whole, lambda a: np.percentile(a, 90))},
            "intersection_legs_exact": round(sum(r.legs == r.expected_legs for r in legs) / len(legs), 4)
            if legs else None,
        }  # fmt: skip


# --------------------------------------------------------------------------- frame panel


def _draw_parts(draw: ImageDraw.ImageDraw, pose: SlicePose, parts_enu: Iterable[np.ndarray], scale: float,
                color: str, width: int) -> None:  # fmt: skip
    cam = pose.camera
    for part in parts_enu:
        part = np.asarray(part, dtype=float).reshape(-1, 2)
        if len(part) < 2:
            continue
        u, v = cam.ground_to_pixel(part[:, 0], part[:, 1], pose.position_enu, pose.attitude, pose.ground_height_m)
        pts = [(float(a) * scale, float(b) * scale) for a, b in zip(u, v) if math.isfinite(a) and math.isfinite(b)]
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=width)


def frame_panel(review: SliceReview, image_px: int = 640) -> str:
    """The frame as a JPEG data URI: imagery (or grey), the segmentation, Stage A centerlines,
    and the candidate roads projected through x̂_t (orange) and x_t (cyan)."""
    seg = review.segmentation
    rows, cols = seg.semantic.shape
    base = review.image.astype(float) if review.image is not None else np.full((rows, cols, 3), 70.0)
    for cls, tint in ((int(PanopticClass.ROAD), (255, 230, 0)), (int(PanopticClass.INTERSECTION), (220, 0, 220))):
        mask = seg.semantic == cls
        base[mask] = 0.6 * base[mask] + 0.4 * np.asarray(tint, dtype=float)
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    scale = min(1.0, image_px / max(rows, cols))
    if scale < 1.0:
        img = img.resize((max(1, round(cols * scale)), max(1, round(rows * scale))), Image.BILINEAR)
    draw = ImageDraw.Draw(img)
    for road in review.evidence.observation.pixels.roads:
        pts = [(float(u) * scale, float(v) * scale) for u, v in np.asarray(road.polyline_px).reshape(-1, 2)]
        if len(pts) >= 2:
            draw.line(pts, fill="white", width=1)
    for k in review.evidence.candidates.roads:
        truth_parts = [review.truth_pose.from_wgs84(np.asarray(p, dtype=float)) for p in k.landmark.parts]
        _draw_parts(draw, review.truth_pose, truth_parts, scale, TRUE_COLOR, 2)
        _draw_parts(draw, review.evidence.pose, k.parts_enu, scale, HAT_COLOR, 2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# --------------------------------------------------------------------------- map


def _fmt(v: Any, unit: str = "", digits: int = 2) -> str:
    if isinstance(v, float):
        return "n/a" if not math.isfinite(v) else f"{v:.{digits}f}{unit}"
    return f"{v}{unit}"


def _table(title: str, rows: list[tuple[str, Any]]) -> str:
    body = "".join(f"<tr><td>{html.escape(k)}</td><td><b>{html.escape(str(v))}</b></td></tr>" for k, v in rows)
    return f"<b>{html.escape(title)}</b><table>{body}</table>"


def _lonlat_line(pose: SlicePose, points_enu: np.ndarray) -> list[list[float]]:
    return [[float(lon), float(lat)] for lon, lat in pose.to_wgs84(points_enu)]


def _feature(geometry: dict[str, Any], info: str, **style: Any) -> dict[str, Any]:
    return {"type": "Feature", "geometry": geometry, "properties": {"info": info, **style}}


def _polygon_feature(pose: SlicePose, polygon_enu: Polygon, info: str, **style: Any) -> dict[str, Any]:
    return _feature(mapping(pose.to_wgs84_polygon(polygon_enu)), info, **style)


class SliceViewBuilder:
    """Collects reviewed slices and renders the V4 page. ``image_px`` bounds the frame panel's longest side."""

    def __init__(self, image_px: int = 640, width_statistic: str = "p75", min_width_samples: int = 5) -> None:
        self.image_px = image_px
        self.width_statistic = width_statistic
        self.summary = SliceSummary(min_width_samples)
        self._slices: list[dict[str, Any]] = []
        self._bounds: list[float] | None = None

    def add(self, review: SliceReview) -> None:
        """Turn one review into map features now, keeping only those (not the frames)."""
        self.summary.add(review)
        pose, cands = review.evidence.pose, review.evidence.candidates
        truth = review.stored.truth
        records = {(r.kind, r.instance_id): r for r in review.records}
        dist = float(np.linalg.norm(review.delta_enu))
        head = [("track / slice", f"{review.stored.track} / {truth.index}"), ("|Δ| (x̂ - x)", _fmt(dist, " m")),
                ("Δ east, north", f"{review.delta_enu[0]:.1f}, {review.delta_enu[1]:.1f} m"),
                ("ρ_h = ĥ_AGL / h_AGL", _fmt(review.rho_h, "", 4)), ("r_tube", _fmt(cands.tube_radius_m, " m")),
                ("candidates", f"{len(cands.roads)} roads, {len(cands.intersections)} intersections"),
                ("window", cands.window_id)]  # fmt: skip

        foot = [
            _polygon_feature(pose, cands.dilated_footprint_enu, _table("F⁺ = F ⊕ B(r_tube): N2's query", head),
                             color=HAT_COLOR, weight=1, fill_opacity=0.06, dash="2 6"),
            _polygon_feature(pose, cands.footprint_enu, _table("F at x̂_t", head), color=HAT_COLOR, weight=2,
                             dash="8 5"),
            _polygon_feature(review.truth_pose, review.truth_pose.footprint_enu(), _table("F at x_t (truth)", head),
                             color=TRUE_COLOR, weight=2),
            _feature({"type": "LineString", "coordinates": [[truth.prediction.waypoint.lon, truth.prediction.waypoint.lat],
                                                            [truth.state.lon, truth.state.lat]]},
                     _table("prediction error Δ", head), color="#ffffff", weight=2, dash="3 4"),
        ]  # fmt: skip
        cand = []
        for k in cands.roads:
            rows = [("segment", k.segment_id), ("name", k.landmark.name or ""), ("W_k", _fmt(k.width_m, " m")),
                    ("β_k", _fmt(k.bearing_deg, "°", 1)), ("o_k(x̂_t)", _fmt(k.offset_m, " m")),
                    ("sqrt(n_kᵀΣn_k)", _fmt(k.offset_sigma_m, " m"))]  # fmt: skip
            for part in k.parts_enu:
                cand.append(_feature({"type": "LineString", "coordinates": _lonlat_line(pose, part)},
                                     _table("N2 candidate road", rows), color=CANDIDATE_COLOR, weight=4))  # fmt: skip
        for j in cands.intersections:
            rows = [("segments", " ".join(j.segment_ids)), ("L_j", j.legs), ("|q_j| from nadir", _fmt(j.distance_m, " m"))]
            disc = Polygon([(j.position_enu[0] + 4 * math.cos(a), j.position_enu[1] + 4 * math.sin(a))
                            for a in np.linspace(0, 2 * math.pi, 17)[:-1]])  # fmt: skip
            cand.append(_polygon_feature(pose, disc, _table("N2 candidate intersection", rows), color=CANDIDATE_COLOR,
                                         weight=2, fill_opacity=0.5))  # fmt: skip
        context = [
            _feature({"type": "LineString", "coordinates": _lonlat_line(pose, part)},
                     _table("manifest road outside F⁺ (not a candidate)", [("segment", k.segment_id)]),
                     color=CONTEXT_COLOR, weight=2, dash="4 4")
            for k in review.context for part in k.parts_enu
        ]  # fmt: skip
        observed = self._observed(review.evidence.observation, records, HAT_COLOR, "N3 through x̂_t", review)
        true_obs = self._observed(review.through_truth, records, TRUE_COLOR, "N3 through x_t (truth)", review)
        n2_miss = sum(r.status == NOT_CANDIDATE for r in review.records)
        detail = f"|Δ| {dist:.1f} m, {len(cands.roads)} candidates, {len(review.records)} detections"
        detail += f", {n2_miss} not candidates" if n2_miss else ""
        self._slices.append({
            "track": review.stored.track, "index": truth.index, "label": f"slice {truth.index}"
            + (" ⚠" if n2_miss else ""), "detail": detail, "layers": {"footprints": foot, "candidates": cand,
            "context": context, "observed": observed, "truth": true_obs},
            "hat": (truth.prediction.waypoint.lat, truth.prediction.waypoint.lon), "true": (truth.state.lat, truth.state.lon),
            "panel": frame_panel(review, self.image_px), "head": head,
        })  # fmt: skip
        xmin, ymin, xmax, ymax = pose.to_wgs84_polygon(cands.dilated_footprint_enu).bounds
        b = self._bounds
        self._bounds = [xmin, ymin, xmax, ymax] if b is None else [min(b[0], xmin), min(b[1], ymin),
                                                                     max(b[2], xmax), max(b[3], ymax)]  # fmt: skip

    def _observed(self, obs: MetricObservation, records: dict, color: str, title: str, review: SliceReview) -> list:
        pose = obs.pose
        out = []
        for road in obs.roads:
            rec = records.get(("road", road.instance_id))
            status = rec.status if rec else ""
            c = {NOT_CANDIDATE: MISSED_COLOR, FALSE_POSITIVE: FALSE_POSITIVE_COLOR}.get(status, color)
            rows = [("instance", road.instance_id), ("status", status), ("true segments", rec.true_segment_ids if rec else ""),
                    ("width median / p75", f"{_fmt(road.width_m_median, ' m')} / {_fmt(road.width_m_p75, ' m')}"),
                    ("sections", road.n_width_samples), ("bearing", _fmt(road.bearing_deg, "°", 1)),
                    ("offset from nadir", _fmt(road.offset_m, " m"))]  # fmt: skip
            if rec and rec.status == MATCHED and obs is review.evidence.observation:
                rows += [("candidate", rec.landmark_id), ("ρ_h W_k", _fmt(rec.expected_width_m, " m")),
                         ("width error", _fmt(100 * rec.width_error, " %", 1)),
                         ("o_d − o_k(x̂) (innovation)", _fmt(rec.innovation_m, " m")),
                         ("expected from Δ, ρ_h", _fmt(rec.expected_innovation_m, " m")),
                         ("offset residual", _fmt(rec.offset_residual_m, " m")),
                         ("bearing error", _fmt(rec.bearing_error_deg, "°", 2))]  # fmt: skip
            flags = [n for n, f in (("no centerline", not road.has_centerline), ("border", road.touches_border),
                                    ("poor fit", road.poor_fit), ("occlusion?", road.occlusion_suspected)) if f]  # fmt: skip
            rows.append(("flags", ", ".join(flags) or "none"))
            if road.has_centerline:
                out.append(_feature({"type": "LineString", "coordinates": _lonlat_line(pose, road.polyline_enu)},
                                    _table(f"{title}: road", rows), color=c, weight=3))  # fmt: skip
        for q in obs.intersections:
            rec = records.get(("intersection", q.instance_id))
            status = rec.status if rec else ""
            c = {NOT_CANDIDATE: MISSED_COLOR, FALSE_POSITIVE: FALSE_POSITIVE_COLOR}.get(status, color)
            rows = [("instance", q.instance_id), ("status", status), ("legs", q.legs),
                    ("leg bearings", ", ".join(f"{b:.0f}°" for b in q.leg_bearings_deg)), ("radius", _fmt(q.radius_m, " m")),
                    ("cut at the frame edge", q.cut)]  # fmt: skip
            if rec and rec.status == MATCHED and obs is review.evidence.observation:
                rows += [("candidate segments", rec.landmark_id), ("L_j", rec.expected_legs),
                         ("position residual", _fmt(rec.position_residual_m, " m"))]  # fmt: skip
            circle = Polygon([(q.position_enu[0] + q.radius_m * math.cos(a), q.position_enu[1] + q.radius_m * math.sin(a))
                              for a in np.linspace(0, 2 * math.pi, 25)[:-1]])  # fmt: skip
            out.append(_polygon_feature(pose, circle, _table(f"{title}: intersection", rows), color=c, weight=2,
                                        dash="4 3" if q.cut else None, fill_opacity=0.1))  # fmt: skip
        return out

    def build(self, title: str = "V4 - slice evidence (N1-N3) at x̂_t vs. truth"):
        """The folium map: one selectable entry per slice (solo one to study it), layers by category."""
        if not self._slices:
            raise ValueError("no slices added")
        from csnav.viz.map_view import _folium, base_map
        from csnav.viz.window_selector import (
            WindowCategory,
            WindowGroup,
            WindowLayers,
            WindowSelector,
        )

        folium = _folium()
        xmin, ymin, xmax, ymax = self._bounds
        fmap = base_map(((ymin + ymax) / 2, (xmin + xmax) / 2), zoom=17)
        groups: dict[int, list[WindowLayers]] = {}
        for s in self._slices:
            layers = {}
            for key, features in s["layers"].items():
                group = folium.FeatureGroup(name=f"{s['track']}:{s['index']}:{key}", control=False)
                if features:
                    _geojson(folium, features).add_to(group)
                if key == "footprints":
                    popup = folium.Popup(f'{_table("frame at x_t", s["head"])}<br><img src="{s["panel"]}" '
                                         f'style="max-width:{self.image_px}px">', max_width=self.image_px + 40)  # fmt: skip
                    folium.CircleMarker(s["hat"], radius=6, color=HAT_COLOR, fill=True, fill_opacity=1.0,
                                        tooltip="x̂_t (click for the frame)", popup=popup).add_to(group)  # fmt: skip
                    folium.CircleMarker(s["true"], radius=5, color=TRUE_COLOR, fill=True, fill_opacity=1.0,
                                        tooltip="x_t (truth)").add_to(group)  # fmt: skip
                group.add_to(fmap)
                layers[key] = group
            groups.setdefault(s["track"], []).append(
                WindowLayers(f"{s['track']}:{s['index']}", s["label"], layers, s["detail"]))
        selector_groups = [
            WindowGroup(f"track-{t}", f"track {t}", TRACK_COLORS[i % len(TRACK_COLORS)], tuple(ws))
            for i, (t, ws) in enumerate(sorted(groups.items()))
        ]
        categories = [WindowCategory("footprints", "footprints"), WindowCategory("candidates", "N2 candidates"),
                      WindowCategory("context", "other manifest roads", enabled=False),
                      WindowCategory("observed", "N3 through x̂_t"), WindowCategory("truth", "N3 through x_t")]  # fmt: skip
        folium.LayerControl(collapsed=True, position="topleft").add_to(fmap)
        WindowSelector(selector_groups, categories, title=f"Slices ({len(self._slices)})").add_to(fmap)
        fmap.get_root().html.add_child(folium.Element(self._legend(title)))
        fmap.fit_bounds([[ymin, xmin], [ymax, xmax]])
        return fmap

    def _legend(self, title: str) -> str:
        s = self.summary.to_dict()
        items = [
            ("F at x̂_t (dashed) and F⁺ = F ⊕ B(r_tube) (dotted, shaded)", HAT_COLOR, "dash"),
            ("F at x_t (truth); white dashes: Δ from x̂_t to x_t", TRUE_COLOR, "line"),
            ("N2 candidate road / intersection (manifest)", CANDIDATE_COLOR, "line"),
            ("other manifest road near F⁺ (off by default)", CONTEXT_COLOR, "dash"),
            ("N3 detection projected through x̂_t (what N4 gets)", HAT_COLOR, "line"),
            ("same pixels projected through x_t (should lie on the manifest)", TRUE_COLOR, "line"),
            ("real detection whose landmark N2 did not return", MISSED_COLOR, "line"),
            ("false positive (no true landmark)", FALSE_POSITIVE_COLOR, "line"),
        ]
        rows = "".join(
            f'<div><span style="display:inline-block;width:22px;margin:0 6px 3px 0;vertical-align:middle;'
            f'border-top:3px {"dashed" if kind == "dash" else "solid"} {c}"></span>{html.escape(label)}</div>'
            for label, c, kind in items
        )
        stats = [
            ("N2 recall, roads / intersections", f"{s['n2_recall']['roads']} / {s['n2_recall']['intersections']}"),
            (f"width error ({self.width_statistic}) median, p90 |·|",
             f"{s['road_width_error']['median']}, {s['road_width_error']['p90_abs']}"),
            ("offset residual RMS, p90 |·| (m)",
             f"{s['road_offset_residual_m']['rms']}, {s['road_offset_residual_m']['p90_abs']}"),
            ("bearing error p90 |·| (°)", s["road_bearing_error_deg"]["p90_abs"]),
            ("intersection residual median, p90 (m)",
             f"{s['intersection_position_residual_m']['median']}, {s['intersection_position_residual_m']['p90']}"),
            ("whole intersections with exact legs", s["intersection_legs_exact"]),
        ]  # fmt: skip
        return (
            '<div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:white;padding:8px 10px;'
            'border:1px solid #999;font:12px sans-serif;color:#222;max-width:380px">'
            f"<b>{html.escape(title)}</b><div style='margin:2px 0 4px'>{s['slices']} slices. Residuals are measured "
            "against ρ_h·(truth + Δ), the exact flat-ground effect of the prediction error, so they show Stage A, "
            "segmentation and terrain error only. Pick a slice on the right (solo isolates it); click the orange "
            f"x̂_t marker for the camera frame.</div>{rows}{_table('over these slices', stats)}</div>"
        )


def _geojson(folium, features: list[dict[str, Any]]):
    def style(feature):
        p = feature["properties"]
        return {"color": p.get("color", "#000"), "weight": p.get("weight", 2), "fillColor": p.get("color"),
                "fillOpacity": p.get("fill_opacity", 0.0), "dashArray": p.get("dash")}  # fmt: skip

    return folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        style_function=style,
        tooltip=folium.GeoJsonTooltip(fields=["info"], labels=False, sticky=True),
    )


def write_records(records: Iterable[DetectionRecord], path: str | Path) -> Path:
    """Write detection records as CSV (one row per detection), creating parent directories."""
    import csv

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=DetectionRecord.columns())
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))
    return destination
