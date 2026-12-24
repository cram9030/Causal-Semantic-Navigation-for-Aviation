"""N3 Stage A: road and intersection features from a panoptic mask, in the image frame.

Phase 3 plan (`docs/phase3_feature_extraction_plan.md`) §4-§5. This module
turns a panoptic segmentation - Mask2Former's `PanopticResult`, or a
rasterized `PanopticLabel` - into the per-instance features the slice SCM
matches against the manifest. The same code and settings serve both, so a
ground-truth mask measures the extractor itself and a predicted mask adds only
segmentation error.

* **Roads** (F1, F2) are measured on **cross-sections**: the mask is cut
  across the road, and a section's end counts only when it is the road's own
  edge against background - not the image border, an intersection or another
  road. Where both ends count, the section gives a width and a midpoint; where
  one does, that edge and the road's width give the midpoint, so a road cut at
  a slant is followed up to the cut. The centerline is a robust polynomial of
  degree 1-3 through the midpoints; a higher degree is used only when it fits
  clearly better. Sections are then retaken perpendicular to the curve. A road
  with too little of its own edge in view gets no centerline and no width.
* **Intersections** (F4-F6) are circles fitted to the part of the disc's
  outline that is its own edge. Legs come from the fitted roads that leave
  the circle, not from pixels around it.
* **Topology** (F7): which intersection instances each road touches.

**Frame: image pixels.** Coordinates are ``(u, v)`` = (column, row). Nothing
here knows the aircraft state; converting through the predicted state is
Stage B (`csnav.scene_graph.metric`). But "perpendicular" and "circle" only
mean something where both axes have the same scale, and a WGS84 raster's
pixels are not square on the ground. A caller with such a raster passes its
``jacobian`` (meters per pixel, 2x2), and all fitting happens in that metric
plane. Scalar lengths and widths are reported in **equal-area pixels**: ground
length / ``sqrt(|det jacobian|)``. For square pixels that is plain pixels.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage, optimize

from csnav.data.ground_truth.labels import PanopticClass
from csnav.geometry.angles import merge_bearings

ROAD = int(PanopticClass.ROAD)
INTERSECTION = int(PanopticClass.INTERSECTION)

_EIGHT = np.ones((3, 3), dtype=bool)

# What a cross-section sample sees, for one road.
_BACKGROUND, _SELF, _CUT = 0, 1, 2  # _CUT: another instance, or outside the image


@dataclass(frozen=True)
class FeatureConfig:
    """Extraction parameters.

    * ``max_degree`` - highest centerline polynomial degree tried.
    * ``degree_rel_tol``, ``degree_abs_tol_m`` - the lowest degree whose
      residual is within this fraction, or this many meters, of the best is
      used. Without a ``jacobian`` the absolute tolerance is one pixel.
    * ``min_curve_aspect`` - a road whose valid sections span less than this
      many widths is fitted with a straight line only.
    * ``section_spacing_px`` - distance between cross-sections along the road.
    * ``cut_gap_px`` - a section end this close to another instance or the
      image border is cut, not a road edge.
    * ``min_sections`` - fewest valid sections a centerline is fitted to.
    * ``width_tol`` - sections whose width differs from the road's upper
      quartile by more than this fraction do not steer the centerline
      (one-sided occlusion narrows a section and moves its midpoint).
    * ``poor_fit_frac`` - the fit is flagged when its residual exceeds this
      fraction of the road's width (a bend no cubic follows).
    * ``max_outside_frac`` - it is also flagged when more than this fraction
      of the road's pixels lie outside the fitted band (the curve follows one
      arm of a corner and misses the other).
    * ``min_road_area_px`` - smaller road instances are not reported.
    * ``max_centerline_points`` - centerline samples kept for N5.
    * ``leg_ring`` - inner/outer radius, in disc radii, of the ring where a
      road must be seen for its centerline to count as a leg.
    * ``leg_merge_deg`` - legs closer together than this are one leg.
    """

    max_degree: int = 3
    degree_rel_tol: float = 0.10
    degree_abs_tol_m: float = 0.05
    min_curve_aspect: float = 1.5
    section_spacing_px: float = 4.0
    cut_gap_px: float = 3.0
    min_sections: int = 5
    width_tol: float = 0.15
    poor_fit_frac: float = 0.05
    max_outside_frac: float = 0.2
    min_road_area_px: int = 64
    max_centerline_points: int = 40
    leg_ring: tuple[float, float] = (1.1, 1.5)
    leg_merge_deg: float = 15.0

    def __post_init__(self) -> None:
        if not 1 <= self.max_degree <= 3:
            raise ValueError(f"max_degree must be 1, 2 or 3, got {self.max_degree}")
        for name in ("degree_rel_tol", "degree_abs_tol_m", "min_curve_aspect", "cut_gap_px", "width_tol",
                     "poor_fit_frac", "max_outside_frac", "leg_merge_deg"):  # fmt: skip
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.section_spacing_px <= 0:
            raise ValueError("section_spacing_px must be > 0")
        if self.min_sections < 3 or self.min_road_area_px < 1 or self.max_centerline_points < 2:
            raise ValueError("min_sections must be >= 3, min_road_area_px >= 1, max_centerline_points >= 2")
        inner, outer = self.leg_ring
        if not 1.0 <= inner < outer:
            raise ValueError(f"leg_ring must satisfy 1 <= inner < outer, got {self.leg_ring}")

    @classmethod
    def from_dict(cls, raw: dict | None) -> "FeatureConfig":
        """From ``params.yaml``'s ``causal_model.features`` mapping; unknown keys are an error."""
        raw = dict(raw or {})
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown FeatureConfig keys: {sorted(unknown)}")
        if "leg_ring" in raw:
            raw["leg_ring"] = tuple(float(x) for x in raw["leg_ring"])
        return cls(**raw)


#: Defaults used when no config is passed (one shared frozen instance).
DEFAULT_FEATURE_CONFIG = FeatureConfig()


@dataclass(frozen=True)
class RoadObservation:
    """One detected road instance's features, image frame.

    ``polyline_px`` is the fitted centerline, ordered ``(M, 2)`` ``(u, v)``
    points over the road's visible stretch; ``centerline_px`` an even
    subsample of it (what N5 reprojects). ``direction_px`` is the unit
    direction ``(du, dv)`` from its first to its last point.
    ``poly_degree`` is the degree used, 0 when too little of the road's own
    edges is in view to fit one: the centerline is then empty, and direction,
    length and widths are nan. ``fit_rms_px`` the fit's residual and ``poor_fit`` whether the
    road is not one cubic band (`FeatureConfig`). ``width_sections_px`` holds each
    width sample's two ends, ``(N, 2, 2)``, perpendicular to the centerline on
    the ground. Lengths and widths are equal-area pixels (module docstring).
    ``intersection_ids`` are the intersection instances the road touches.
    """

    instance_id: int
    score: float
    area_px: int
    centerline_px: np.ndarray
    polyline_px: np.ndarray
    direction_px: tuple[float, float]
    length_px: float
    poly_degree: int
    fit_rms_px: float
    poor_fit: bool
    width_px_median: float
    width_px_p75: float
    width_px_iqr: float
    n_width_samples: int
    width_samples_px: np.ndarray
    width_sections_px: np.ndarray
    touches_border: bool
    intersection_ids: tuple[int, ...]

    @property
    def occlusion_suspected(self) -> bool:
        """Whether the width spread suggests partial occlusion (IQR above a quarter of the median)."""
        return self.n_width_samples > 0 and self.width_px_iqr > 0.25 * self.width_px_median

    def width_px(self, statistic: str = "median") -> float:
        """The width statistic named by ``statistic`` (``"median"`` or ``"p75"``), equal-area pixels."""
        if statistic == "median":
            return self.width_px_median
        if statistic == "p75":
            return self.width_px_p75
        raise ValueError(f"unknown width statistic {statistic!r} (expected 'median' or 'p75')")


@dataclass(frozen=True)
class IntersectionObservation:
    """One detected intersection instance's features, image frame.

    ``centroid_px`` is the fitted circle's centre ``(u, v)`` and ``radius_px``
    its radius (equal-area pixels); both fall back to the mask's centroid and
    equivalent-area radius when its own outline is too short to fit.
    ``leg_directions_px`` are unit ``(du, dv)`` vectors from the centre along
    each leg.
    """

    instance_id: int
    score: float
    area_px: int
    centroid_px: tuple[float, float]
    radius_px: float
    legs: int
    leg_directions_px: tuple[tuple[float, float], ...]
    touches_border: bool


@dataclass(frozen=True)
class FrameObservation:
    """Everything Stage A extracts from one frame. ``shape`` is ``(rows, cols)`` in pixels.

    ``jacobian`` is the plane the features were fitted in (ground units per
    pixel, 2x2; identity when none was given).
    """

    shape: tuple[int, int]
    roads: tuple[RoadObservation, ...]
    intersections: tuple[IntersectionObservation, ...]
    jacobian: np.ndarray = field(default_factory=lambda: np.eye(2))

    def road(self, instance_id: int) -> RoadObservation:
        for road in self.roads:
            if road.instance_id == instance_id:
                return road
        raise KeyError(instance_id)

    def intersection(self, instance_id: int) -> IntersectionObservation:
        for junction in self.intersections:
            if junction.instance_id == instance_id:
                return junction
        raise KeyError(instance_id)


# ----------------------------------------------------------------------------- the metric plane


@dataclass(frozen=True)
class _Plane:
    """Pixels <-> the plane fitting happens in. ``unit`` is one equal-area pixel in plane units."""

    jacobian: np.ndarray
    inverse: np.ndarray
    unit: float
    abs_tol: float

    @classmethod
    def of(cls, jacobian: np.ndarray | None, abs_tol_m: float) -> _Plane:
        j = np.eye(2) if jacobian is None else np.asarray(jacobian, dtype=float)
        unit = math.sqrt(abs(np.linalg.det(j)))
        if unit <= 0:
            raise ValueError("degenerate pixel Jacobian")
        return cls(j, np.linalg.inv(j), unit, 1.0 if jacobian is None else abs_tol_m)

    def to_plane(self, px: np.ndarray) -> np.ndarray:
        return np.asarray(px, dtype=float) @ self.jacobian.T

    def to_px(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(q, dtype=float) @ self.inverse.T


class _RoadMask:
    """One road's surroundings as `_BACKGROUND`/`_SELF`/`_CUT` codes, sampled at plane coordinates."""

    def __init__(self, instance: np.ndarray, semantic: np.ndarray, idx: int, crop: tuple[slice, slice], plane: _Plane):
        sub = instance[crop]
        other = (sub != idx) & (semantic[crop] != int(PanopticClass.BACKGROUND))
        self.codes = np.where(sub == idx, _SELF, np.where(other, _CUT, _BACKGROUND)).astype(np.uint8)
        self.row0, self.col0 = crop[0].start, crop[1].start
        self.shape = instance.shape
        self.plane = plane

    def at(self, q: np.ndarray) -> np.ndarray:
        """Codes at plane points ``(..., 2)``; background outside the crop, `_CUT` outside the image."""
        px = np.rint(self.plane.to_px(q)).astype(np.int64)
        u, v = px[..., 0], px[..., 1]
        outside = (u < 0) | (v < 0) | (u >= self.shape[1]) | (v >= self.shape[0])
        r, c = v - self.row0, u - self.col0
        known = (r >= 0) & (c >= 0) & (r < self.codes.shape[0]) & (c < self.codes.shape[1])
        out = np.full(u.shape, _BACKGROUND, dtype=np.uint8)
        out[known] = self.codes[r[known], c[known]]
        out[outside] = _CUT
        return out


def _cut_sections(
    mask: _RoadMask, centers: np.ndarray, normals: np.ndarray, reach: float, step: float, gap: float, whole_span: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut the road along ``normals`` through ``centers`` (plane units): ``(lo, hi, lo_ok, hi_ok)`` per section.

    ``lo``/``hi`` are the signed offsets of the road's two edges along the
    normal. With ``whole_span`` they are the outermost road samples within
    ``reach`` (so a hole under a tree does not split the road), else the ends
    of the longest unbroken run. An edge is ``ok`` when there is background,
    and nothing `_CUT`, for ``gap`` beyond it.
    """
    k = max(int(math.ceil(reach / step)), 1)
    offsets = np.arange(-k, k + 1) * step
    codes = mask.at(centers[:, None, :] + offsets[None, :, None] * normals[:, None, :])
    on = codes == _SELF
    n, m = on.shape
    rows = np.arange(n)
    columns = np.arange(m)
    if whole_span:
        start, end = on.argmax(axis=1), m - 1 - on[:, ::-1].argmax(axis=1)
    else:
        last_off = np.maximum.accumulate(np.where(on, -1, columns), axis=1)
        run = np.where(on, columns - last_off, 0)
        end = run.argmax(axis=1)
        start = end - run[rows, end] + 1
    g = max(int(math.ceil(gap / step)), 1)
    seen = on.any(axis=1)
    cut = np.cumsum(np.pad(codes == _CUT, ((0, 0), (1, 0))), axis=1)
    before = cut[rows, start] - cut[rows, np.maximum(start - g, 0)]
    after = cut[rows, np.minimum(end + 1 + g, m)] - cut[rows, np.minimum(end + 1, m)]
    lo_ok = seen & (start >= g) & (before == 0)
    hi_ok = seen & (end < m - g) & (after == 0)
    return offsets[start] - step / 2, offsets[end] + step / 2, lo_ok, hi_ok


# ----------------------------------------------------------------------------- curve fitting


@dataclass(frozen=True)
class _Curve:
    """``c = poly(s)`` in an axis frame of the plane: ``origin + s * axis + c * normal``.

    Outside ``[s0, s1]`` (the stretch it was fitted on) it continues along its
    end tangents, so a cubic cannot swing away where there is no data.
    """

    origin: np.ndarray
    axis: np.ndarray
    coefficients: np.ndarray  # highest power first, in u = (s - mid) / half
    s0: float
    s1: float
    rms: float

    @property
    def degree(self) -> int:
        return len(self.coefficients) - 1

    @property
    def normal(self) -> np.ndarray:
        return np.array([-self.axis[1], self.axis[0]])

    def _offset_slope(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mid, half = (self.s0 + self.s1) / 2, max((self.s1 - self.s0) / 2, 1e-9)
        inside = np.clip(s, self.s0, self.s1)
        u = (inside - mid) / half
        slope = np.polyval(np.polyder(self.coefficients), u) / half
        return np.polyval(self.coefficients, u) + slope * (s - inside), slope

    def points(self, s: np.ndarray) -> np.ndarray:
        c, _ = self._offset_slope(s)
        return self.origin + s[:, None] * self.axis + c[:, None] * self.normal

    def normals(self, s: np.ndarray) -> np.ndarray:
        _, slope = self._offset_slope(s)
        t = self.axis + slope[:, None] * self.normal
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        return np.column_stack([-t[:, 1], t[:, 0]])


def _robust_lstsq(design: np.ndarray, c: np.ndarray, floor: float) -> np.ndarray:
    """Huber regression by reweighting. ``floor`` is the smallest residual scale believed (pixel quantisation).

    Residuals keep a bounded pull rather than being discarded: a road's bend
    at one end looks like outliers to a line, and must still argue for a
    higher degree.
    """
    weights = np.ones_like(c)
    coefficients = np.zeros(design.shape[1])
    for _ in range(30):
        root = np.sqrt(weights)
        new = np.linalg.lstsq(design * root[:, None], c * root, rcond=None)[0]
        r = np.abs(c - design @ new)
        scale = max(1.4826 * float(np.median(r)), floor)
        weights = np.minimum(1.0, 1.345 * scale / np.maximum(r, 1e-12))
        done = np.allclose(new, coefficients, atol=1e-3 * floor)
        coefficients = new
        if done:
            break
    return coefficients


def fit_centerline(
    s: np.ndarray, c: np.ndarray, max_degree: int, rel_tol: float, abs_tol: float, floor: float, cap: float
) -> tuple[np.ndarray, float, float, float]:
    """Lowest-degree robust polynomial ``c(s)`` whose residual is close to the best of degrees 1..``max_degree``.

    "Close" is within ``rel_tol`` (fraction) or ``abs_tol`` (units of ``c``) of
    the best. The residual is the RMS with each point's share capped at
    ``cap``, so one bad section cannot decide the degree. Returns
    ``(coefficients, s0, s1, rms)``, coefficients highest power first in
    ``u``, which runs over [-1, 1] across the data's span ``[s0, s1]``.
    """
    s0, s1 = float(s.min()), float(s.max())
    u = (s - (s0 + s1) / 2) / max((s1 - s0) / 2, 1e-9)
    fits = []
    for degree in range(1, max_degree + 1):
        design = np.vander(u, degree + 1)
        coefficients = _robust_lstsq(design, c, floor)
        residual = np.minimum(np.abs(c - design @ coefficients), cap)
        fits.append((coefficients, float(np.sqrt(np.mean(residual**2)))))
    best = min(rms for _, rms in fits)
    coefficients, rms = next(f for f in fits if f[1] <= max(best * (1 + rel_tol), best + abs_tol))
    return coefficients, s0, s1, rms


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _principal_axis(q: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(np.cov(q.T))
    return vectors[:, int(np.argmax(values))]


def _road_axis(
    mask: _RoadMask, q: np.ndarray, gap: float, min_sections: int
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """``(origin, unit axis, width)`` of the straight band that best explains the road's own edges, or ``None``.

    The principal axis is wrong for a road cut short (wider than its visible
    length), so every 15 degrees is tried as well. Each start is refined by
    fitting two parallel lines, one to each side's visible edge - the two need
    not be visible at the same place. A road's ends are cut by the border,
    intersections or other roads while its sides meet background, so only its
    true direction shows long edges on both sides: the winner has the most
    edge per unit of width.
    """
    unit = mask.plane.unit
    first = _principal_axis(q)
    angles = [math.atan2(first[1], first[0])] + [math.radians(a) for a in range(0, 180, 15)]
    best, best_score = None, 0.0
    for angle in angles:
        origin, axis = q.mean(axis=0), np.array([math.cos(angle), math.sin(angle)])
        score = width = 0.0
        for _ in range(5):
            normal = np.array([-axis[1], axis[0]])
            along, across = (q - origin) @ axis, (q - origin) @ normal
            spacing = max((along.max() - along.min()) / 80, unit)
            s = np.arange(along.min() + spacing / 2, along.max(), spacing)
            reach = float(np.abs(across).max()) + gap + 3 * unit
            lo, hi, lo_ok, hi_ok = _cut_sections(mask, origin + s[:, None] * axis, np.tile(normal, (len(s), 1)),
                                                 reach, max(reach / 250, unit), gap, whole_span=False)  # fmt: skip
            n_lo, n_hi = int(lo_ok.sum()), int(hi_ok.sum())
            if min(n_lo, n_hi) < min_sections:
                score = 0.0
                break
            # edge = slope * s + offset of its own side
            design = np.zeros((n_lo + n_hi, 3))
            design[:, 0] = np.concatenate([s[lo_ok], s[hi_ok]])
            design[:n_lo, 1] = design[n_lo:, 2] = 1.0
            edges = np.concatenate([lo[lo_ok], hi[hi_ok]])
            slope, low, high = _robust_lstsq(design, edges, unit)
            width = high - low
            if width <= unit:
                score = 0.0
                break
            residual = np.minimum(np.abs(edges - design @ [slope, low, high]), width)
            score = 0.5 * (n_lo + n_hi) * spacing / (width + 4 * float(np.sqrt(np.mean(residual**2))))
            origin = origin + (low + high) / 2 * normal
            axis = _unit(axis + slope * normal)
            width = width / math.hypot(1.0, slope)
        if score > best_score:
            best, best_score = (origin, axis, width), score
    return best


# ----------------------------------------------------------------------------- roads


@dataclass(frozen=True)
class _RoadFit:
    """A fitted road in plane units: its curve, and each width sample's two ends ``(N, 2, 2)``."""

    curve: _Curve
    sections: np.ndarray


def _fit_road(mask: _RoadMask, q: np.ndarray, config: FeatureConfig) -> _RoadFit | None:
    """Fit one road's centerline and width samples; ``None`` when too little of its edges is in view."""
    plane = mask.plane
    unit = plane.unit
    gap = config.cut_gap_px * unit
    found = _road_axis(mask, q, gap, config.min_sections)
    if found is None:
        return None
    origin, axis, full = found
    normal = np.array([-axis[1], axis[0]])
    along, across = (q - origin) @ axis, (q - origin) @ normal
    s = np.arange(along.min(), along.max() + unit, config.section_spacing_px * unit)
    centers, normals = origin + s[:, None] * axis, np.tile(normal, (len(s), 1))
    reach, whole_span = float(np.abs(across).max()) + gap + 3 * unit, False

    curve = None
    for _ in range(5):
        lo, hi, lo_ok, hi_ok = _cut_sections(mask, centers, normals, reach, unit / 2, gap, whole_span)
        both = lo_ok & hi_ok
        if both.sum() >= config.min_sections:
            full = float(np.percentile((hi - lo)[both], 75))
        tolerance = max(config.width_tol * full, 3 * unit)
        steer = both & (np.abs(hi - lo - full) <= tolerance)
        # Where one edge is cut off, the other places the centre half a width in from it - provided
        # the section is not wider than the road, i.e. really is this road's.
        single = (lo_ok ^ hi_ok) & (hi - lo <= full + tolerance)
        middle = np.where(both, (lo + hi) / 2, np.where(lo_ok, lo + full / 2, hi - full / 2))
        use = steer | single
        if use.sum() < config.min_sections or np.ptp(s[use]) < 0.6 * np.ptp(s[both | single] if (both | single).any() else s):
            use = both | single  # full-width sections are too few to speak for the whole road
        if use.sum() < config.min_sections:
            return None
        at = centers[use] + middle[use, None] * normals[use] - origin
        ms, mc = at @ axis, at @ normal
        degree = config.max_degree if np.ptp(ms) >= config.min_curve_aspect * full else 1
        curve = _Curve(origin, axis, *fit_centerline(ms, mc, degree, config.degree_rel_tol, plane.abs_tol,
                                                     unit / 4, full / 4))  # fmt: skip
        centers, normals = curve.points(s), curve.normals(s)
        reach, whole_span = full, True

    lo, hi, lo_ok, hi_ok = _cut_sections(mask, centers, normals, reach, unit / 2, gap, whole_span)
    keep = lo_ok & hi_ok
    if keep.sum() < config.min_sections:
        # Both edges are in view, but never side by side: measure each against the other's fitted line.
        if min(lo_ok.sum(), hi_ok.sum()) < config.min_sections:
            return _RoadFit(curve, np.empty((0, 2, 2)))
        low, high = float(np.median(lo[lo_ok])), float(np.median(hi[hi_ok]))
        lo, hi = np.where(lo_ok, lo, low), np.where(hi_ok, hi, high)
        keep = lo_ok | hi_ok
    ends = np.stack([centers[keep] + lo[keep, None] * normals[keep],
                     centers[keep] + hi[keep, None] * normals[keep]], axis=1)  # fmt: skip
    return _RoadFit(curve, ends)


def _visible_stretch(mask: _RoadMask, points: np.ndarray) -> slice:
    """The part of an ordered plane polyline from its first to its last point on the road."""
    on = np.flatnonzero(mask.at(points) == _SELF)
    return slice(int(on[0]), int(on[-1]) + 1) if len(on) else slice(0, 0)


def _road_features(idx, score, area, border, mask: _RoadMask, pixels, semantic, thing_ids, crop, config):
    plane = mask.plane
    q = plane.to_plane(pixels)
    q = q[:: max(len(q) // 20000, 1)]  # enough for extents and directions
    fit = _fit_road(mask, q, config)
    dense = np.empty((0, 2))
    if fit is not None:
        along = (q - fit.curve.origin) @ fit.curve.axis
        dense = fit.curve.points(np.arange(along.min() - plane.unit, along.max() + 2 * plane.unit, plane.unit))
        dense = dense[_visible_stretch(mask, dense)]

    nan = float("nan")
    degree, rms, length, direction, outside = 0, nan, nan, (nan, nan), 0.0
    polyline, sections, widths = np.empty((0, 2)), np.empty((0, 2, 2)), np.empty(0)
    if len(dense) > 1:
        degree, rms = fit.curve.degree, fit.curve.rms / plane.unit
        length = float(np.linalg.norm(np.diff(dense, axis=0), axis=1).sum()) / plane.unit + 1.0
        every = max(int(round(config.section_spacing_px)), 1)
        polyline = plane.to_px(np.vstack([dense[:-1:every], dense[-1:]]))
        du, dv = _unit(polyline[-1] - polyline[0])
        direction = (float(du), float(dv))
        sections = plane.to_px(fit.sections)
        widths = np.linalg.norm(fit.sections[:, 1] - fit.sections[:, 0], axis=1) / plane.unit
        s = (q - fit.curve.origin) @ fit.curve.axis
        across = np.abs(np.sum((q - fit.curve.points(s)) * fit.curve.normals(s), axis=1))
        if widths.size:
            outside = float(np.mean(across > 0.6 * np.percentile(widths, 75) * plane.unit))
    q25, med, q75 = (float(x) for x in np.percentile(widths, [25, 50, 75])) if widths.size else (nan, nan, nan)
    picks = np.unique(np.linspace(0, max(len(polyline) - 1, 0), config.max_centerline_points).round().astype(int))

    own = thing_ids[crop] == idx
    grown = ndimage.binary_dilation(own, structure=_EIGHT, iterations=2)
    touching = thing_ids[crop][grown & (semantic[crop] == INTERSECTION)]
    return RoadObservation(
        instance_id=idx,
        score=score,
        area_px=area,
        centerline_px=polyline[picks] if len(polyline) else polyline,
        polyline_px=polyline,
        direction_px=direction,
        length_px=length,
        poly_degree=degree,
        fit_rms_px=rms,
        poor_fit=bool(degree and widths.size and (rms > config.poor_fit_frac * med or outside > config.max_outside_frac)),
        width_px_median=med,
        width_px_p75=q75,
        width_px_iqr=q75 - q25,
        n_width_samples=int(widths.size),
        width_samples_px=widths,
        width_sections_px=sections,
        touches_border=border,
        intersection_ids=tuple(sorted(int(i) for i in np.unique(touching) if i != 0)),
    )


# ----------------------------------------------------------------------------- intersections


def fit_circle(points: np.ndarray, scale: float) -> tuple[np.ndarray, float] | None:
    """Robust circle through ``(N, 2)`` points: ``(centre, radius)``, or ``None`` when they barely bend.

    Starts from the algebraic (Kasa) fit, then minimises the geometric
    distance under a soft-L1 loss of scale ``scale`` (the points' units).
    """
    if len(points) < 8:
        return None
    mean = points.mean(axis=0)
    p = points - mean
    (a, b, k), *_ = np.linalg.lstsq(np.column_stack([2 * p, np.ones(len(p))]), (p**2).sum(axis=1), rcond=None)
    start = np.array([a, b, math.sqrt(max(k + a * a + b * b, 1e-12))])
    result = optimize.least_squares(lambda x: np.hypot(p[:, 0] - x[0], p[:, 1] - x[1]) - x[2], start,
                                    loss="soft_l1", f_scale=scale)  # fmt: skip
    centre, radius = result.x[:2], abs(float(result.x[2]))
    angles = np.sort(np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0]))
    widest_gap = float(np.max(np.diff(np.append(angles, angles[0] + 2 * np.pi))))
    if 2 * np.pi - widest_gap < math.radians(120):
        return None
    return centre + mean, radius


def _intersection_circle(own: np.ndarray, others: np.ndarray, crop, shape, plane: _Plane, area: int):
    """``(centre in plane units, radius in plane units)`` of a disc, from its own outline only."""
    outline = own & ~ndimage.binary_erosion(own, structure=ndimage.generate_binary_structure(2, 1))
    outline &= ~ndimage.binary_dilation(others, structure=_EIGHT)  # cut by another disc
    r, c = np.nonzero(outline)
    r, c = r + crop[0].start, c + crop[1].start
    inner = (r > 0) & (c > 0) & (r < shape[0] - 1) & (c < shape[1] - 1)  # cut by the image border
    rr, cc = np.nonzero(own)
    centroid = plane.to_plane(np.array([[cc.mean() + crop[1].start, rr.mean() + crop[0].start]]))[0]
    equivalent = math.sqrt(area / math.pi) * plane.unit
    fitted = fit_circle(plane.to_plane(np.column_stack([c[inner], r[inner]])), plane.unit)
    if fitted is None:
        return centroid, equivalent
    centre, radius = fitted[0], fitted[1] + plane.unit / 2  # outline pixel centres sit half a pixel inside
    if not 0.5 * equivalent <= radius <= 2.5 * equivalent or np.linalg.norm(centre - centroid) > 1.5 * equivalent:
        return centroid, equivalent
    return centre, radius


def _leg_angles(road: RoadObservation, mask: _RoadMask, centre: np.ndarray, radius: float, ring) -> list[float]:
    """Plane angles (degrees) at which one road leaves a circle: none, one, or both ways along its centerline.

    The centerline is extended across the circle along its end tangents; each
    way out counts when the road itself is seen along it through ``ring``.
    """
    plane = mask.plane
    inner, outer = ring[0] * radius, ring[1] * radius
    if road.poly_degree:
        line = plane.to_plane(road.polyline_px)
        # Half-pixel steps, so the ring around a small disc still holds enough samples.
        step = plane.unit / 2
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        at = np.linspace(0.0, run[-1], max(int(run[-1] / step), 2))
        line = np.column_stack([np.interp(at, run, line[:, 0]), np.interp(at, run, line[:, 1])])
        k = np.arange(1, int(3 * outer / step) + 1)[:, None] * step
        back = min(10, len(line) - 1)
        line = np.vstack([line[0] + k[::-1] * _unit(line[0] - line[back]), line,
                          line[-1] + k * _unit(line[-1] - line[-1 - back])])  # fmt: skip
        distance = np.linalg.norm(line - centre, axis=1)
        nearest = int(distance.argmin())
        if distance[nearest] < radius:
            angles = []
            for way in (line[nearest::-1], line[nearest:]):
                d = np.linalg.norm(way - centre, axis=1)
                out = np.flatnonzero(d >= inner)
                if not len(out):
                    continue
                past = np.flatnonzero(d[out[0] :] > outer)
                seen = mask.at(way[out[0] : out[0] + (int(past[0]) if len(past) else len(d))])
                inside = seen != _CUT  # beyond the image border or under another road there is nothing to see
                if inside.sum() >= 2 and (seen[inside] == _SELF).mean() >= 0.5:
                    d0 = way[out[0]] - centre
                    angles.append(math.degrees(math.atan2(d0[1], d0[0])))
            if angles:
                return angles
    # No centerline through the circle (a stub cut short by the border). Any edge of its own still runs
    # parallel to it; without one, point at its pixels.
    own = mask.codes == _SELF
    r, c = np.nonzero(own)
    q = plane.to_plane(np.column_stack([c + mask.col0, r + mask.row0])) - centre
    near = q[np.linalg.norm(q, axis=1) < outer]
    if len(near) < 8:
        return []
    towards = near.mean(axis=0)
    edge = _longest_edge(mask, own)
    if edge is not None:
        towards = edge if edge @ towards > 0 else -edge
    return [math.degrees(math.atan2(towards[1], towards[0]))]


def _longest_edge(mask: _RoadMask, own: np.ndarray, min_px: int = 15) -> np.ndarray | None:
    """Unit direction (plane) of the road's longest stretch of edge against background, or ``None`` if all are short."""
    full = np.pad(mask.codes, 1, constant_values=_CUT)  # beyond the crop: the image border, or nothing of this road
    near_cut = ndimage.binary_dilation(full == _CUT, structure=_EIGHT, iterations=2)[1:-1, 1:-1]
    edge = own & ndimage.binary_dilation(mask.codes == _BACKGROUND, structure=_EIGHT) & ~near_cut
    labels, n = ndimage.label(edge, structure=_EIGHT)
    if not n:
        return None
    sizes = np.bincount(labels.ravel())[1:]
    if sizes.max() < min_px:
        return None
    r, c = np.nonzero(labels == int(sizes.argmax()) + 1)
    return _unit(_principal_axis(mask.plane.to_plane(np.column_stack([c, r]).astype(float))))


# ----------------------------------------------------------------------------- extraction


def extract_frame_features(
    semantic: np.ndarray,
    instance: np.ndarray,
    scores: Mapping[int, float] | None = None,
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    jacobian: np.ndarray | None = None,
) -> FrameObservation:
    """Extract road and intersection features from one panoptic mask (image frame).

    ``semantic``/``instance`` are same-shape 2-D arrays using `PanopticClass`
    ids and instance ids (0 = background). ``scores`` maps instance id to the
    segmenter's confidence; missing ids (e.g. a ground-truth label) score 1.0.
    ``jacobian`` is d(east, north)/d(u, v) in meters per pixel for a raster
    whose pixels are not square on the ground; omit it for a camera image.
    """
    semantic = np.asarray(semantic)
    instance = np.asarray(instance)
    if semantic.shape != instance.shape or semantic.ndim != 2:
        raise ValueError(f"semantic/instance must be same-shape 2-D arrays, got {semantic.shape} / {instance.shape}")
    scores = scores or {}
    shape = semantic.shape
    plane = _Plane.of(jacobian, config.degree_abs_tol_m)

    thing_ids = instance.astype(np.int64)
    max_id = int(thing_ids.max()) if thing_ids.size else 0
    slices = ndimage.find_objects(thing_ids, max_label=max_id) if max_id > 0 else []

    roads: list[RoadObservation] = []
    masks: dict[int, _RoadMask] = {}
    discs = []
    pad = int(math.ceil(config.cut_gap_px)) + 3
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        crop = (slice(max(sl[0].start - pad, 0), min(sl[0].stop + pad, shape[0])),
                slice(max(sl[1].start - pad, 0), min(sl[1].stop + pad, shape[1])))  # fmt: skip
        own = thing_ids[crop] == idx
        cls = int(np.bincount(semantic[crop][own].astype(np.int64)).argmax())
        score, area = float(scores.get(idx, 1.0)), int(own.sum())
        border = bool(sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == shape[0] or sl[1].stop == shape[1])
        if cls == ROAD and area >= config.min_road_area_px:
            mask = _RoadMask(thing_ids, semantic, idx, crop, plane)
            r, c = np.nonzero(own)
            pixels = np.column_stack([c + crop[1].start, r + crop[0].start])
            road = _road_features(idx, score, area, border, mask, pixels, semantic, thing_ids, crop, config)
            roads.append(road)
            masks[idx] = mask
        elif cls == INTERSECTION:
            others = (semantic[crop] == INTERSECTION) & ~own
            discs.append((idx, score, area, border, *_intersection_circle(own, others, crop, shape, plane, area)))

    intersections = []
    for idx, score, area, border, centre, radius in discs:
        angles = [a for road in roads if idx in road.intersection_ids
                  for a in _leg_angles(road, masks[road.instance_id], centre, radius, config.leg_ring)]  # fmt: skip
        rad = np.radians(merge_bearings(angles, config.leg_merge_deg))
        legs = [_unit(d) for d in plane.to_px(np.column_stack([np.cos(rad), np.sin(rad)]))]
        legs.sort(key=lambda d: math.atan2(d[1], d[0]))
        u, v = plane.to_px(centre)
        intersections.append(
            IntersectionObservation(
                instance_id=idx,
                score=score,
                area_px=area,
                centroid_px=(float(u), float(v)),
                radius_px=radius / plane.unit,
                legs=len(legs),
                leg_directions_px=tuple((float(d[0]), float(d[1])) for d in legs),
                touches_border=border,
            )
        )
    return FrameObservation(shape, tuple(roads), tuple(intersections), plane.jacobian)


def extract_from_result(
    result: Any, config: FeatureConfig = DEFAULT_FEATURE_CONFIG, jacobian: np.ndarray | None = None
) -> FrameObservation:
    """Stage A for a `csnav.segmentation.model.PanopticResult` (duck-typed, so torch isn't imported here)."""
    return extract_frame_features(result.semantic, result.instance, result.scores, config, jacobian)


def extract_from_label(
    label: Any, config: FeatureConfig = DEFAULT_FEATURE_CONFIG, jacobian: np.ndarray | None = None
) -> FrameObservation:
    """Stage A for a `csnav.data.ground_truth.labels.PanopticLabel` (every instance scores 1.0)."""
    return extract_frame_features(label.semantic, label.instance, None, config, jacobian)


def match_instances(
    gt_instance: np.ndarray, pred_instance: np.ndarray, iou_thresh: float = 0.5
) -> dict[int, tuple[int, float]]:
    """``{pred_id: (gt_id, iou)}`` for instance pairs with IoU above ``iou_thresh`` (>= 0.5, so unique).

    Class-agnostic, image frame. Used to give a predicted instance the
    identity (and recorded width) of the ground-truth instance it overlaps.
    """
    if iou_thresh < 0.5:
        raise ValueError("iou_thresh must be >= 0.5 so matches are unique")
    g = gt_instance.astype(np.int64).ravel()
    p = pred_instance.astype(np.int64).ravel()
    sel = (g > 0) | (p > 0)
    g, p = g[sel], p[sel]
    if g.size == 0:
        return {}
    stride = int(p.max()) + 1
    joint, inter = np.unique(g * stride + p, return_counts=True)
    gt_area = dict(zip(*np.unique(g, return_counts=True)))
    pr_area = dict(zip(*np.unique(p, return_counts=True)))
    out: dict[int, tuple[int, float]] = {}
    for key, count in zip(joint.tolist(), inter.tolist()):
        gid, pid = key // stride, key % stride
        if gid == 0 or pid == 0:
            continue
        iou = count / (gt_area[gid] + pr_area[pid] - count)
        if iou > iou_thresh:
            out[int(pid)] = (int(gid), float(iou))
    return out


def containing_instances(
    gt_instance: np.ndarray, pred_instance: np.ndarray, min_inside: float = 0.5
) -> dict[int, tuple[int, float]]:
    """``{pred_id: (gt_id, share)}`` for predictions with at least ``min_inside`` of their own pixels in one instance.

    Class-agnostic, image frame. `match_instances` asks whether a prediction
    *is* the whole object, so a correct piece of an occluded road fails it.
    This asks whether the prediction lies *on* the object, however little of
    it is seen; several predictions may lie on one. ``min_inside`` >= 0.5
    (at exactly 0.5, a tie goes to the lower id).
    """
    if min_inside < 0.5:
        raise ValueError("min_inside must be >= 0.5 so the containing instance is unique")
    g, p = gt_instance.astype(np.int64).ravel(), pred_instance.astype(np.int64).ravel()
    g, p = g[p > 0], p[p > 0]
    if p.size == 0:
        return {}
    area = np.bincount(p)
    stride = int(p.max()) + 1
    out: dict[int, tuple[int, float]] = {}
    for key, count in zip(*(a.tolist() for a in np.unique(g * stride + p, return_counts=True))):
        gid, pid = divmod(key, stride)
        share = count / area[pid]
        if gid and share >= min_inside and pid not in out:
            out[pid] = (gid, float(share))
    return out
