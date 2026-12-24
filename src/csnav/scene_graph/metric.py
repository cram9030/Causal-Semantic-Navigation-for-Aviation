"""N3 Stage B: Stage A's image-frame features in meters, through the predicted state.

Phase 3 plan §6.4. Stage A (`csnav.segmentation.features`) measures each
detection in camera pixels. Stage B projects those pixels to the ground with
π⁻¹(u; x̂_t, a_t), always through the **predicted** state, never the true one,
and measures the same features in meters:

* **Roads.** Width ``W_d`` from each cross-section's two edge points; the
  offset ``o_d``, normal ``n_d`` and bearing ``β_d`` at the foot of the
  perpendicular from nadir(x̂_t) to the projected centerline
  (`csnav.geometry.polyline.line_foot`, the same definition the expected
  features use). A road for which Stage A fitted no centerline
  (``poly_degree == 0``) keeps its record with nan width, bearing and offset:
  it is passed on as such, not filled in.
* **Intersections.** Position ``q_d`` = π⁻¹ of the fitted circle's centre,
  radius, legs and leg bearings. Without a reference to compare with at
  runtime, an intersection is flagged ``cut`` when its mask touches the image
  border or its fitted circle reaches past it: its legs may be undercounted.

Why widths are not plain chord lengths: Stage A runs on the camera image with
square pixels, so its sections are perpendicular to the road *in the image*.
Off nadir the image is a perspective view of the ground and a section is not
perpendicular to the road on the ground. Both ends still lie on the road's
two parallel edges, so the curb-to-curb width is the component of the chord
along the road's ground normal. For a nadir camera this equals the chord.

Because everything goes through x̂_t, the errors of x̂_t pass into the
features in a known way (plan §6.5, §10 test 4). On flat ground every
projected point is ``nadir(x̂_t) + (ĥ_AGL / h_AGL) (p - nadir(x_t))``: a
height error scales widths and positions about nadir by ``ĥ_AGL / h_AGL``, and
a horizontal error ``Δ = (x̂_t - x_t)_EN`` moves every projected point by
exactly ``Δ``, so the offset measured from nadir(x̂_t) does not change.

**Frames.** Inputs in image pixels ``(u, v)``; outputs in the slice frame of
`csnav.scene_graph.slice_pose` (meters, nadir(x̂_t) at the origin), bearings
in degrees clockwise from north.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from csnav.geometry.polyline import aligned_offset, bearing_deg, line_foot
from csnav.scene_graph.slice_pose import SlicePose
from csnav.segmentation.features import (
    FrameObservation,
    IntersectionObservation,
    RoadObservation,
)

_NAN2 = np.full(2, np.nan)


@dataclass(frozen=True)
class MetricRoad:
    """One road detection in meters, slice frame (`csnav.scene_graph.metric`).

    ``polyline_enu`` is Stage A's fitted centerline projected to the ground,
    ``centerline_enu`` its subsample (what N5 reprojects). ``width_samples_m``
    holds one width per cross-section; ``width_m_median``/``width_m_p75``/
    ``width_m_iqr`` summarise them. ``foot_enu``, ``normal_enu``,
    ``bearing_deg`` (``[0, 180)``) and ``offset_m`` follow
    `csnav.geometry.polyline.LineFoot`, measured from nadir(x̂_t);
    ``foot_extended`` says the foot lies past the visible stretch.
    Everything metric is nan (``normal_enu`` nan too) when Stage A fitted no
    centerline (``poly_degree == 0``). ``length_m`` is the visible length.
    """

    instance_id: int
    score: float
    poly_degree: int
    polyline_enu: np.ndarray
    centerline_enu: np.ndarray
    length_m: float
    width_samples_m: np.ndarray
    width_m_median: float
    width_m_p75: float
    width_m_iqr: float
    foot_enu: np.ndarray
    normal_enu: np.ndarray
    bearing_deg: float
    offset_m: float
    foot_extended: bool
    poor_fit: bool
    touches_border: bool
    occlusion_suspected: bool
    intersection_ids: tuple[int, ...]

    @property
    def has_centerline(self) -> bool:
        """Whether Stage A fitted a centerline, so width, bearing and offset exist."""
        return self.poly_degree > 0 and len(self.polyline_enu) >= 2

    @property
    def n_width_samples(self) -> int:
        """Number of cross-sections behind the width."""
        return len(self.width_samples_m)

    def width_m(self, statistic: str = "median") -> float:
        """The width statistic ``"median"`` or ``"p75"`` (plan §6.4; V6 decides which), meters."""
        if statistic == "median":
            return self.width_m_median
        if statistic == "p75":
            return self.width_m_p75
        raise ValueError(f"unknown width statistic {statistic!r} (expected 'median' or 'p75')")

    def offset_along(self, reference_normal_enu: np.ndarray) -> float:
        """``offset_m`` with its sign taken along ``reference_normal_enu`` (e.g. a candidate's ``n_k``), meters."""
        return aligned_offset(self.offset_m, self.normal_enu, reference_normal_enu)


@dataclass(frozen=True)
class MetricIntersection:
    """One intersection detection in meters, slice frame.

    ``position_enu`` is ``q_d``, ``radius_m`` the fitted circle's radius,
    ``leg_bearings_deg`` the direction of each leg from the centre (degrees
    clockwise from north, ``[0, 360)``). ``cut`` flags a junction that is not
    whole in the image (border contact, or circle past the border).
    """

    instance_id: int
    score: float
    position_enu: np.ndarray
    radius_m: float
    legs: int
    leg_bearings_deg: tuple[float, ...]
    cut: bool
    touches_border: bool


@dataclass(frozen=True)
class MetricObservation:
    """N3's output for one slice: every detection in meters, plus the pixel features it came from."""

    pose: SlicePose
    roads: tuple[MetricRoad, ...]
    intersections: tuple[MetricIntersection, ...]
    pixels: FrameObservation

    def road(self, instance_id: int) -> MetricRoad:
        """The road detection with ``instance_id``; ``KeyError`` if absent."""
        for r in self.roads:
            if r.instance_id == instance_id:
                return r
        raise KeyError(instance_id)

    def intersection(self, instance_id: int) -> MetricIntersection:
        """The intersection detection with ``instance_id``; ``KeyError`` if absent."""
        for q in self.intersections:
            if q.instance_id == instance_id:
                return q
        raise KeyError(instance_id)


def _local_normals(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Unit ground normal of ``polyline`` (ENU) at the segment nearest each of ``points`` (ENU)."""
    a, b = polyline[:-1], polyline[1:]
    d = b - a
    length2 = np.einsum("ij,ij->i", d, d)
    keep = length2 > 0.0
    a, d, length2 = a[keep], d[keep], length2[keep]
    t = np.clip(((points[:, None, :] - a[None]) * d[None]).sum(-1) / length2[None], 0.0, 1.0)
    nearest = a[None] + t[..., None] * d[None]
    i = np.argmin(np.linalg.norm(nearest - points[:, None, :], axis=-1), axis=1)
    tangent = d[i] / np.sqrt(length2[i])[:, None]
    return np.column_stack([-tangent[:, 1], tangent[:, 0]])


def _metric_road(obs: RoadObservation, pose: SlicePose) -> MetricRoad:
    polyline = pose.project(obs.polyline_px) if obs.poly_degree > 0 else np.zeros((0, 2))
    centerline = pose.project(obs.centerline_px) if obs.poly_degree > 0 else np.zeros((0, 2))
    widths = np.zeros(0)
    foot = None
    if len(polyline) >= 2:
        sections = np.asarray(obs.width_sections_px, dtype=float).reshape(-1, 2, 2)
        if len(sections):
            ends = pose.project(sections.reshape(-1, 2)).reshape(-1, 2, 2)
            chords = ends[:, 1] - ends[:, 0]
            normals = _local_normals(ends.mean(axis=1), polyline)
            widths = np.abs(np.einsum("ij,ij->i", chords, normals))
        foot = line_foot([polyline], pose.nadir_enu)
    if len(widths):
        q1, median, q3 = np.percentile(widths, [25, 50, 75])
    else:
        q1 = median = q3 = math.nan
    length = float(np.linalg.norm(np.diff(polyline, axis=0), axis=1).sum()) if len(polyline) >= 2 else math.nan
    return MetricRoad(
        instance_id=obs.instance_id,
        score=obs.score,
        poly_degree=obs.poly_degree,
        polyline_enu=polyline,
        centerline_enu=centerline,
        length_m=length,
        width_samples_m=widths,
        width_m_median=float(median),
        width_m_p75=float(q3),
        width_m_iqr=float(q3 - q1),
        foot_enu=_NAN2 if foot is None else foot.point_enu,
        normal_enu=_NAN2 if foot is None else foot.normal_enu,
        bearing_deg=math.nan if foot is None else foot.bearing_deg,
        offset_m=math.nan if foot is None else foot.offset_m,
        foot_extended=False if foot is None else foot.extended,
        poor_fit=obs.poor_fit,
        touches_border=obs.touches_border,
        occlusion_suspected=obs.occlusion_suspected,
        intersection_ids=obs.intersection_ids,
    )


def _circle_cut(obs: IntersectionObservation, shape: tuple[int, int]) -> bool:
    """Whether the junction is not whole in an image of ``shape`` = (rows, cols)."""
    rows, cols = shape
    u, v = obs.centroid_px
    r = obs.radius_px
    past = u - r < -0.5 or v - r < -0.5 or u + r > cols - 0.5 or v + r > rows - 0.5
    return bool(obs.touches_border or past)


def _metric_intersection(obs: IntersectionObservation, pose: SlicePose, shape: tuple[int, int]) -> MetricIntersection:
    centre_px = np.asarray(obs.centroid_px, dtype=float)
    centre = pose.project(centre_px)[0]
    radius_m = float(obs.radius_px * pose.gsd_at(centre_px)[0])
    bearings = []
    if obs.leg_directions_px:
        tips_px = centre_px + obs.radius_px * np.asarray(obs.leg_directions_px, dtype=float).reshape(-1, 2)
        bearings = [bearing_deg(tip - centre) for tip in pose.project(tips_px)]
    return MetricIntersection(
        instance_id=obs.instance_id,
        score=obs.score,
        position_enu=centre,
        radius_m=radius_m,
        legs=obs.legs,
        leg_bearings_deg=tuple(sorted(bearings)),
        cut=_circle_cut(obs, shape),
        touches_border=obs.touches_border,
    )


def to_metric(pixels: FrameObservation, pose: SlicePose) -> MetricObservation:
    """N3 Stage B: project one frame's Stage A features through ``pose`` (x̂_t) into the slice frame.

    ``pixels`` must come from the camera image ``pose.camera`` describes:
    same size, and extracted without a raster ``jacobian`` (a camera image
    has square pixels; the ground scale comes from the projection). Raises
    ``ValueError`` otherwise.
    """
    rows, cols = pixels.shape
    if (cols, rows) != (pose.camera.image_width_px, pose.camera.image_height_px):
        raise ValueError(
            f"frame is {cols}x{rows} px but the camera is {pose.camera.image_width_px}x{pose.camera.image_height_px}"
        )
    if not np.allclose(pixels.jacobian, np.eye(2)):
        raise ValueError("Stage B takes camera-image features (no raster jacobian); this frame was a WGS84 raster")
    roads = tuple(_metric_road(r, pose) for r in pixels.roads)
    junctions = tuple(_metric_intersection(q, pose, pixels.shape) for q in pixels.intersections)
    return MetricObservation(pose=pose, roads=roads, intersections=junctions, pixels=pixels)
