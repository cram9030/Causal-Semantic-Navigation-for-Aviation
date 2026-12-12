"""N3 Stage A: road and intersection features from a panoptic mask, in the image frame.

Phase 3 plan (`docs/phase3_feature_extraction_plan.md`) §4-§5. This module
turns a panoptic segmentation - Mask2Former's `PanopticResult`, or a
rasterized `PanopticLabel` - into the per-instance features the slice SCM
matches against the manifest:

* **Roads** (F1, F2): centerline samples and a simplified polyline, principal
  direction, visible length, border contact, and width samples taken from the
  distance transform at interior skeleton pixels (pixels across the band).
* **Intersections** (F4-F6): centroid, equivalent radius, leg count and leg
  directions (from the road skeleton crossing a ring around the disc - the
  disc itself carries no leg information, because the labels draw every
  junction as a circle).
* **Topology** (F7): which intersection instances each road touches.

**Frame: image pixels only.** Every coordinate here is ``(u, v)`` = (column,
row) in pixels, every width is in pixels. Nothing in this module knows the
aircraft state; converting to meters through the predicted state is Stage B
(`csnav.scene_graph.metric`). That split is deliberate: extraction runs once
per frame, while projection runs once per candidate state.

The skeleton is computed on the **drivable** mask (road ∪ intersection) so
topology runs continuously through junction discs, and short spurs (mask-edge
artefacts) are pruned before anything is measured.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from csnav.data.ground_truth.labels import PanopticClass

ROAD = int(PanopticClass.ROAD)
INTERSECTION = int(PanopticClass.INTERSECTION)

_EIGHT = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class FeatureConfig:
    """Extraction parameters. Dimensionless factors multiply a road's local half-width (pixels).

    * ``spur_factor`` - a free-ended skeleton branch that protrudes less than
      ``spur_factor`` x the local half-width past the road body (see
      :func:`prune_spurs`) is a mask-edge artefact and is pruned.
    * ``spur_slack_px`` - pixels added to that threshold, so pixel-scale clumps
      near a mask edge (half-width ~1-2 px, where a ratio is meaningless) are
      pruned too.
    * ``end_trim_factor`` - centerline and width samples skip this many
      half-widths of skeleton at each free end, where the medial axis tapers
      into a corner (see :func:`trim_free_ends`). Intersection legs still use
      the untrimmed skeleton, so a short stub keeps its leg.
    * ``junction_exclusion_factor`` - width samples closer than this many
      half-widths to an intersection pixel are dropped (the drivable mask
      widens there).
    * ``border_exclusion_factor`` - width samples closer than this many
      half-widths to the image border are dropped.
    * ``min_road_pixels`` - roads with fewer pruned skeleton pixels are not
      reported (too little to measure).
    * ``max_centerline_points`` - centerline samples kept per road for N5's
      point-to-line residuals.
    * ``leg_ring`` - inner/outer radius of the ring (multiples of the disc's
      equivalent radius) where leg crossings are counted.
    * ``min_leg_pixels`` - smallest skeleton component in the ring counted as a leg.
    """

    spur_factor: float = 0.5
    spur_slack_px: float = 2.0
    end_trim_factor: float = 1.25
    junction_exclusion_factor: float = 2.0
    border_exclusion_factor: float = 1.0
    min_road_pixels: int = 8
    max_centerline_points: int = 40
    leg_ring: tuple[float, float] = (1.2, 2.0)
    min_leg_pixels: int = 2

    def __post_init__(self) -> None:
        for name in ("spur_factor", "spur_slack_px", "end_trim_factor", "junction_exclusion_factor",
                     "border_exclusion_factor"):  # fmt: skip
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.min_road_pixels < 1 or self.max_centerline_points < 2 or self.min_leg_pixels < 1:
            raise ValueError("min_road_pixels and min_leg_pixels must be >= 1, max_centerline_points >= 2")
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
    """One detected road instance's features, image frame (pixels).

    ``centerline_px`` is an ``(N, 2)`` array of ``(u, v)`` skeleton samples
    (unordered, evenly spread along the road) - what N5 reprojects.
    ``polyline_px`` is an ordered, simplified ``(M, 2)`` centerline for display
    and length. ``direction_px`` is the unit principal direction ``(du, dv)``.
    Width statistics are full widths in pixels (``2 x`` distance transform ``- 1``,
    i.e. the number of pixels across the band).
    ``intersection_ids`` are the intersection instances the road touches.
    """

    instance_id: int
    score: float
    area_px: int
    centerline_px: np.ndarray
    polyline_px: np.ndarray
    direction_px: tuple[float, float]
    length_px: float
    width_px_median: float
    width_px_p75: float
    width_px_iqr: float
    n_width_samples: int
    width_samples_px: np.ndarray
    width_sample_points_px: np.ndarray
    touches_border: bool
    intersection_ids: tuple[int, ...]

    @property
    def occlusion_suspected(self) -> bool:
        """Whether the width spread suggests partial occlusion (IQR above a quarter of the median)."""
        return self.n_width_samples > 0 and self.width_px_iqr > 0.25 * self.width_px_median

    def width_px(self, statistic: str = "median") -> float:
        """The width statistic named by ``statistic`` (``"median"`` or ``"p75"``), pixels."""
        if statistic == "median":
            return self.width_px_median
        if statistic == "p75":
            return self.width_px_p75
        raise ValueError(f"unknown width statistic {statistic!r} (expected 'median' or 'p75')")


@dataclass(frozen=True)
class IntersectionObservation:
    """One detected intersection instance's features, image frame (pixels).

    ``centroid_px`` is ``(u, v)``; ``radius_px`` is the equivalent-area radius;
    ``leg_directions_px`` are unit ``(du, dv)`` vectors from the centroid along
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
    """Everything Stage A extracts from one frame. ``shape`` is ``(rows, cols)`` in pixels."""

    shape: tuple[int, int]
    roads: tuple[RoadObservation, ...]
    intersections: tuple[IntersectionObservation, ...]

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


# ----------------------------------------------------------------------------- skeleton


def _neighbour_count(skeleton: np.ndarray) -> np.ndarray:
    counts = ndimage.convolve(skeleton.astype(np.uint8), _EIGHT.astype(np.uint8), mode="constant") - 1
    return np.where(skeleton, counts, 0)


def prune_spurs(
    skeleton: np.ndarray,
    distance: np.ndarray,
    spur_factor: float,
    spur_slack_px: float = 2.0,
    max_passes: int = 4,
) -> np.ndarray:
    """Remove free-ended skeleton branches that protrude less than ``spur_factor`` x the local half-width.

    ``skeleton`` is boolean; ``distance`` is the distance transform of the
    mask the skeleton came from (pixels). A branch is a connected run of
    skeleton pixels between junction pixels (>= 3 neighbours). It is a spur
    when it is attached to exactly one junction cluster (free at the other end)
    and its *protrusion* - pixel count + distance at its tip - distance at the
    junction it leaves (the road's half-width there) - is below ``spur_factor`` x that
    half-width + ``spur_slack_px``. Branch length alone cannot tell a spur from a real road end:
    a road ending a little past a junction is short too, but keeps its full
    half-width all the way to the tip, so it protrudes. Repeats until nothing
    changes (at most ``max_passes``): removing one fork can expose another,
    e.g. the nested corner forks of a diagonal ribbon's flat end.
    """
    skeleton = skeleton.copy()
    for _ in range(max_passes):
        pruned = _prune_once(skeleton, distance, spur_factor, spur_slack_px)
        if np.array_equal(pruned, skeleton):
            break
        skeleton = pruned
    return skeleton


def _prune_once(
    skeleton: np.ndarray, distance: np.ndarray, spur_factor: float, spur_slack_px: float
) -> np.ndarray:
    """One spur-pruning pass of :func:`prune_spurs`; returns a new array.

    A branch counts as free-ended when it is attached to exactly one junction
    cluster. That is more robust than looking for a pixel with one neighbour:
    a spur into a small edge bump often ends in a two-pixel-wide tip, where
    neither pixel has exactly one neighbour.
    """
    skeleton = skeleton.copy()
    counts = _neighbour_count(skeleton)
    junctions = skeleton & (counts >= 3)
    if not junctions.any():
        return skeleton
    branches = skeleton & ~junctions
    labels, n = ndimage.label(branches, structure=_EIGHT)
    if n == 0:
        return skeleton
    junction_labels, _ = ndimage.label(junctions, structure=_EIGHT)
    attached = np.zeros(n + 1, dtype=int)
    junction_width = np.zeros(n + 1, dtype=float)  # half-width where the branch leaves its junction
    for j, sl in enumerate(ndimage.find_objects(junction_labels), start=1):
        rows = slice(max(sl[0].start - 1, 0), sl[0].stop + 1)
        cols = slice(max(sl[1].start - 1, 0), sl[1].stop + 1)
        own = junction_labels[rows, cols] == j
        zone = ndimage.binary_dilation(own, structure=_EIGHT)
        touched = np.unique(labels[rows, cols][zone])
        touched = touched[touched != 0]
        attached[touched] += 1
        junction_width[touched] = np.maximum(junction_width[touched], distance[rows, cols][own].max())
    index = np.arange(1, n + 1)
    sizes = ndimage.sum(np.ones_like(labels), labels, index)
    tip_width = ndimage.minimum(distance, labels, index)
    half_width = np.maximum(junction_width[1:], 1.0)
    # How far the branch reaches past the road body: its length, plus the
    # clearance still left at its tip, minus the half-width at the junction it
    # leaves. ~0 for medial-axis forks into a flat end's corners, ~bump height
    # for a spur into an edge bump, ~the true remaining length for a real road
    # end (which keeps its full half-width to the tip).
    protrusion = sizes + tip_width - half_width
    spur = (attached[1:] == 1) & (protrusion < spur_factor * half_width + spur_slack_px)
    if spur.any():
        skeleton[np.isin(labels, index[spur])] = False
    return skeleton


def trim_free_ends(skeleton: np.ndarray, distance: np.ndarray, end_trim_factor: float) -> np.ndarray:
    """Drop the tapering tail at each free end of a skeleton (image frame, pixels).

    The medial axis of a flat-ended band does not stop at the end's midpoint:
    it bends into one of the corners over roughly one half-width, with the
    distance value decaying to ~1 px. Those pixels are not on the centerline
    and their widths are not the road's. From every endpoint (1 neighbour) this
    walks inward until the distance value plateaus at the road's half-width
    (or a junction pixel, >= 3 neighbours, is met) and removes the first
    ``end_trim_factor`` x that half-width pixels of the walk; junction pixels
    are kept. Returns a new array; the input is not modified.
    """
    trimmed = skeleton.copy()
    counts = _neighbour_count(skeleton)
    rows, cols = skeleton.shape
    for r, c in np.argwhere(skeleton & (counts == 1)):
        # Walk inward until the distance value has plateaued (the walk is
        # 2.5x longer than the largest value seen) or a junction/branch end is
        # met, then drop the first end_trim_factor x that plateau pixels.
        path: list[tuple[int, int]] = []
        reach = 0.0
        prev: tuple[int, int] | None = None
        cur: tuple[int, int] | None = (int(r), int(c))
        visited: set[tuple[int, int]] = set()
        while cur is not None and counts[cur] < 3:
            path.append(cur)
            reach = max(reach, float(distance[cur]))
            if len(path) > 2.5 * reach:
                break
            visited.add(cur)
            candidates = [
                (rr, cc)
                for rr in range(max(cur[0] - 1, 0), min(cur[0] + 2, rows))
                for cc in range(max(cur[1] - 1, 0), min(cur[1] + 2, cols))
                if skeleton[rr, cc] and (rr, cc) not in visited
            ]
            # Prefer stepping away from the previous pixel; a pixel touching
            # both is a corner of the same 8-connected step, not the way on.
            onward = [p for p in candidates if prev is None or max(abs(p[0] - prev[0]), abs(p[1] - prev[1])) > 1]
            prev, cur = cur, (onward or candidates or [None])[0]
        n_trim = min(len(path), int(np.ceil(end_trim_factor * reach)))
        for px in path[:n_trim]:
            trimmed[px] = False
    return trimmed


def drivable_skeleton(
    semantic: np.ndarray, spur_factor: float, spur_slack_px: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """``(pruned_skeleton, distance)`` of the drivable mask (road ∪ intersection), both image-sized."""
    from skimage.morphology import medial_axis

    drivable = (semantic == ROAD) | (semantic == INTERSECTION)
    if not drivable.any():
        empty = np.zeros(semantic.shape, dtype=bool)
        return empty, np.zeros(semantic.shape, dtype=float)
    # medial_axis breaks ties in a random order; seed it so extraction is deterministic.
    skeleton, distance = medial_axis(drivable, return_distance=True, rng=0)
    return prune_spurs(skeleton, distance, spur_factor, spur_slack_px), distance


# ----------------------------------------------------------------------------- geometry helpers


def _principal_axis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(mean, unit_direction)`` of ``(N, 2)`` points; direction sign fixed so its first non-zero component is > 0."""
    mean = points.mean(axis=0)
    if len(points) < 2:
        return mean, np.array([1.0, 0.0])
    cov = np.cov((points - mean).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    direction = eigvecs[:, int(np.argmax(eigvals))]
    if direction[0] < 0 or (direction[0] == 0 and direction[1] < 0):
        direction = -direction
    return mean, direction / np.linalg.norm(direction)


def _binned_polyline(points: np.ndarray, mean: np.ndarray, direction: np.ndarray, bin_px: float) -> np.ndarray:
    """Ordered centerline: median perpendicular offset per bin along the principal axis."""
    normal = np.array([-direction[1], direction[0]])
    along = (points - mean) @ direction
    across = (points - mean) @ normal
    lo, hi = float(along.min()), float(along.max())
    n_bins = max(2, int(np.ceil((hi - lo) / max(bin_px, 1.0))))
    edges = np.linspace(lo, hi, n_bins + 1)
    which = np.clip(np.searchsorted(edges, along, side="right") - 1, 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        sel = which == b
        if sel.any():
            a = float(np.median(along[sel]))
            c = float(np.median(across[sel]))
            out.append(mean + a * direction + c * normal)
    return np.array(out)


def _even_subsample(points: np.ndarray, along: np.ndarray, k: int) -> np.ndarray:
    if len(points) <= k:
        return points[np.argsort(along)]
    order = np.argsort(along)
    picks = np.linspace(0, len(points) - 1, k).round().astype(int)
    return points[order[picks]]


def _touches_border(rows: np.ndarray, cols: np.ndarray, shape: tuple[int, int]) -> bool:
    return bool((rows.min() == 0) or (cols.min() == 0) or (rows.max() == shape[0] - 1) or (cols.max() == shape[1] - 1))


# ----------------------------------------------------------------------------- extraction


def extract_frame_features(
    semantic: np.ndarray,
    instance: np.ndarray,
    scores: Mapping[int, float] | None = None,
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
) -> FrameObservation:
    """Extract road and intersection features from one panoptic mask (image frame, pixels).

    ``semantic``/``instance`` are same-shape 2-D arrays using `PanopticClass`
    ids and instance ids (0 = background). ``scores`` maps instance id to the
    segmenter's confidence; missing ids (e.g. a ground-truth label) score 1.0.
    """
    semantic = np.asarray(semantic)
    instance = np.asarray(instance)
    if semantic.shape != instance.shape or semantic.ndim != 2:
        raise ValueError(f"semantic/instance must be same-shape 2-D arrays, got {semantic.shape} / {instance.shape}")
    scores = scores or {}
    shape = semantic.shape

    skeleton, distance = drivable_skeleton(semantic, config.spur_factor, config.spur_slack_px)
    intersection_mask = semantic == INTERSECTION
    dist_to_intersection = (
        ndimage.distance_transform_edt(~intersection_mask) if intersection_mask.any() else np.full(shape, np.inf)
    )
    rows_idx, cols_idx = np.indices(shape)
    dist_to_border = np.minimum.reduce([rows_idx, cols_idx, shape[0] - 1 - rows_idx, shape[1] - 1 - cols_idx])
    road_skeleton = skeleton & (semantic == ROAD)
    road_core = trim_free_ends(skeleton, distance, config.end_trim_factor) & (semantic == ROAD)

    thing_ids = instance.astype(np.int64)
    max_id = int(thing_ids.max()) if thing_ids.size else 0
    slices = ndimage.find_objects(thing_ids, max_label=max_id) if max_id > 0 else []

    roads: list[RoadObservation] = []
    intersections: list[IntersectionObservation] = []
    pad = 3
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        r0, r1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, shape[0])
        c0, c1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, shape[1])
        crop = (slice(r0, r1), slice(c0, c1))
        mask = thing_ids[crop] == idx
        classes = semantic[crop][mask]
        if classes.size == 0:
            continue
        cls = int(np.bincount(classes.astype(np.int64)).argmax())
        score = float(scores.get(idx, 1.0))
        area = int(mask.sum())
        rr, cc = np.nonzero(mask)
        border = _touches_border(rr + r0, cc + c0, shape)

        if cls == ROAD:
            road = _road_features(
                idx, score, area, border, mask, crop, road_core, distance, dist_to_intersection,
                dist_to_border, thing_ids, semantic, config,
            )
            if road is not None:
                roads.append(road)
        elif cls == INTERSECTION:
            intersections.append(_intersection_features(idx, score, area, border, rr + r0, cc + c0, road_skeleton, config))

    return FrameObservation(shape=shape, roads=tuple(roads), intersections=tuple(intersections))


def _road_features(
    idx: int,
    score: float,
    area: int,
    border: bool,
    mask: np.ndarray,
    crop: tuple[slice, slice],
    road_skeleton: np.ndarray,
    distance: np.ndarray,
    dist_to_intersection: np.ndarray,
    dist_to_border: np.ndarray,
    thing_ids: np.ndarray,
    semantic: np.ndarray,
    config: FeatureConfig,
) -> RoadObservation | None:
    sk = road_skeleton[crop] & mask
    sr, sc = np.nonzero(sk)
    if len(sr) < config.min_road_pixels:
        return None
    r0, c0 = crop[0].start, crop[1].start
    points = np.column_stack([sc + c0, sr + r0]).astype(float)  # (u, v)
    dt = distance[crop][sk]
    half_width = float(np.median(dt))

    keep = (dist_to_intersection[crop][sk] >= config.junction_exclusion_factor * half_width) & (
        dist_to_border[crop][sk] >= config.border_exclusion_factor * half_width
    )
    # A band n pixels across has distance n/2 + 1/2 at its centre pixel (the
    # distance transform measures to the nearest *background* pixel centre), so
    # the pixel-count width is 2*DT - 1.
    widths = 2.0 * dt[keep] - 1.0
    if widths.size:
        q25, med, q75 = (float(x) for x in np.percentile(widths, [25, 50, 75]))
    else:
        q25 = med = q75 = float("nan")

    mean, direction = _principal_axis(points)
    along = (points - mean) @ direction
    polyline = _binned_polyline(points, mean, direction, bin_px=2.0 * max(half_width, 1.0))
    # Visible length is the instance's extent along its axis, from the mask
    # rather than the skeleton: the medial axis stops about a half-width short
    # of each free end.
    mr, mc = np.nonzero(mask)
    extent = (np.column_stack([mc + c0, mr + r0]).astype(float) - mean) @ direction
    length = float(extent.max() - extent.min() + 1.0)

    grown = ndimage.binary_dilation(mask, structure=_EIGHT, iterations=2)
    touching = thing_ids[crop][grown & (semantic[crop] == INTERSECTION)]
    intersection_ids = tuple(sorted(int(i) for i in np.unique(touching) if i != 0))

    return RoadObservation(
        instance_id=idx,
        score=score,
        area_px=area,
        centerline_px=_even_subsample(points, along, config.max_centerline_points),
        polyline_px=polyline,
        direction_px=(float(direction[0]), float(direction[1])),
        length_px=length,
        width_px_median=med,
        width_px_p75=q75,
        width_px_iqr=q75 - q25,
        n_width_samples=int(widths.size),
        width_samples_px=widths,
        width_sample_points_px=points[keep],
        touches_border=border,
        intersection_ids=intersection_ids,
    )


def _intersection_features(
    idx: int,
    score: float,
    area: int,
    border: bool,
    rows: np.ndarray,
    cols: np.ndarray,
    road_skeleton: np.ndarray,
    config: FeatureConfig,
) -> IntersectionObservation:
    cu, cv = float(cols.mean()), float(rows.mean())
    radius = float(np.sqrt(area / np.pi))
    inner, outer = config.leg_ring[0] * radius, config.leg_ring[1] * radius
    shape = road_skeleton.shape
    r0, r1 = max(int(cv - outer) - 1, 0), min(int(cv + outer) + 2, shape[0])
    c0, c1 = max(int(cu - outer) - 1, 0), min(int(cu + outer) + 2, shape[1])
    rr, cc = np.mgrid[r0:r1, c0:c1]
    dist = np.hypot(cc - cu, rr - cv)
    ring = (dist >= inner) & (dist <= outer) & road_skeleton[r0:r1, c0:c1]
    labels, n = ndimage.label(ring, structure=_EIGHT)
    directions: list[tuple[float, float]] = []
    for leg in range(1, n + 1):
        sel = labels == leg
        if sel.sum() < config.min_leg_pixels:
            continue
        du = float((cc[sel] - cu).mean())
        dv = float((rr[sel] - cv).mean())
        norm = float(np.hypot(du, dv)) or 1.0
        directions.append((du / norm, dv / norm))
    directions.sort(key=lambda d: np.arctan2(d[1], d[0]))
    return IntersectionObservation(
        instance_id=idx,
        score=score,
        area_px=area,
        centroid_px=(cu, cv),
        radius_px=radius,
        legs=len(directions),
        leg_directions_px=tuple(directions),
        touches_border=border,
    )


def extract_from_result(result: Any, config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> FrameObservation:
    """Stage A for a `csnav.segmentation.model.PanopticResult` (duck-typed, so torch isn't imported here)."""
    return extract_frame_features(result.semantic, result.instance, result.scores, config)


def extract_from_label(label: Any, config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> FrameObservation:
    """Stage A for a `csnav.data.ground_truth.labels.PanopticLabel` (every instance scores 1.0)."""
    return extract_frame_features(label.semantic, label.instance, None, config)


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
