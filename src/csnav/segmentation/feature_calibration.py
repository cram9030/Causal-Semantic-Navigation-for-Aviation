"""Width calibration for N3 Stage A (V6): measured road width vs. the CSJ record, streaming.

Plan reference: ``docs/phase3_feature_extraction_plan.md`` §5 (F2) and §8 (V6).

Stage A measures a road's width in pixels (`csnav.segmentation.features`).
This module turns that into meters for a labelled raster - a stitched
calibration window of native imagery (`csnav.segmentation.windows`) in the
calibration stage, though any georeferenced label works - and compares it
with the width the ground-truth label recorded for the same instance
(`SegmentInfo.width_m`, from CSJ ``FOCWIDTH``-style fields). Two passes use
the same record type:

* **GT pass** - Stage A on the ground-truth label itself. The label was
  rasterized from the recorded width, so this should be near-exact; a bias
  here is an extractor bug, not a segmentation error.
* **Prediction pass** - Stage A on a Mask2Former prediction, with each
  predicted road matched to the ground-truth instance it overlaps (IoU >= 0.5)
  to get that instance's recorded width.

The pixel-to-meter scale comes from the label's affine transform (WGS84
degrees per pixel) linearised in a local ENU frame at the tile centre
(`csnav.geometry.local_frame`), and is taken *perpendicular to the road*:
degree-grid pixels are not square in meters (cos(latitude)), so an
east-west road and a north-south road on the same tile have different
meters-per-pixel across them.

Memory: every function here consumes its input as a single-pass iterator
and keeps only fixed-size state (`WidthCalibrationSummary` holds running
sums per group plus a bounded reservoir sample), per CLAUDE.md's per-tile
dataset rule. Records are meant to be streamed to a CSV as they are made.
"""

from __future__ import annotations

import csv
import math
import random
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np
from rasterio.transform import Affine

from csnav.data.ground_truth.labels import PanopticClass, PanopticLabel
from csnav.geometry.local_frame import LocalFrame
from csnav.segmentation.features import (
    DEFAULT_FEATURE_CONFIG,
    FeatureConfig,
    FrameObservation,
    RoadObservation,
    extract_frame_features,
    match_instances,
)

if TYPE_CHECKING:
    from csnav.segmentation.reference import WindowReference

#: Width statistics Stage A reports; V6 picks which one N3 Stage B uses.
WIDTH_STATISTICS = ("median", "p75")


# ----------------------------------------------------------------------------- pixel scale


def pixel_jacobian_enu(transform: Affine, shape: tuple[int, int]) -> np.ndarray:
    """2x2 Jacobian d(east, north)/d(u, v) in meters per pixel at the raster centre.

    ``transform`` maps pixel (col, row) to WGS84 (lon, lat) degrees
    (rasterio convention); ``shape`` is ``(rows, cols)``. Linearised with
    one-pixel central differences in a `LocalFrame` anchored at the raster
    centre, so the metric math happens in ENU, never on raw degrees. Column 0
    is the image-right (``+u``) direction, column 1 image-down (``+v``).
    """
    rows, cols = shape
    uc, vc = cols / 2.0, rows / 2.0
    lon0, lat0 = transform @ (uc, vc)
    frame = LocalFrame(origin_lat=lat0, origin_lon=lon0)

    def enu(u: float, v: float) -> np.ndarray:
        lon, lat = transform @ (u, v)
        p = frame.to_enu(lat, lon)
        return np.array([p.east, p.north])

    du = (enu(uc + 1.0, vc) - enu(uc - 1.0, vc)) / 2.0
    dv = (enu(uc, vc + 1.0) - enu(uc, vc - 1.0)) / 2.0
    return np.column_stack([du, dv])


def perpendicular_scale_m(jacobian: np.ndarray, direction_px: tuple[float, float]) -> float:
    """Meters per pixel *across* a road whose image-frame axis is ``direction_px`` (unit ``(du, dv)``).

    A band ``w`` px wide along the pixel-space perpendicular maps to two
    parallel lines in ENU whose separation is ``w * |det J| / |J d|``; this
    returns that factor. Equal to the GSD for square pixels.
    """
    d = np.asarray(direction_px, dtype=float)
    d = d / np.linalg.norm(d)
    along = np.linalg.norm(jacobian @ d)
    if along <= 0.0:
        raise ValueError("degenerate pixel Jacobian")
    return float(abs(np.linalg.det(jacobian)) / along)


# ----------------------------------------------------------------------------- config


@dataclass(frozen=True)
class CalibrationConfig:
    """``params.yaml`` ``causal_model.calibration``: which ground V5/V6 read, and how they summarise.

    Stage A runs on stitched **windows** (`csnav.segmentation.windows`), not
    single tiles: a held-out spatial block widened by ``window_margin_cells``
    canonical cells (<= the split's ``buffer_tiles``, so no trained-on
    pixel), about 150 m across with the default split. ``roles`` are the
    split-manifest roles a window's block must hold (never ``train``: a
    width learned from the tiles the segmenter trained on would flatter it).
    ``max_windows_per_vintage`` bounds the pass (CLAUDE.md's large-N rule).
    A window whose stitched imagery covers less than ``min_window_coverage``
    of its pixels (missing tiles) is skipped. The V5 review map shows the
    first ``map_windows_per_vintage`` windows of each vintage (the same
    blocks in every vintage where they have imagery), each with its imagery
    embedded at ``map_imagery_px`` on its longest side (0 = none).
    ``gsd_edges_m`` are the V6 GSD band edges (m/px).
    """

    roles: tuple[str, ...] = ("test", "holdout")
    max_windows_per_vintage: int = 20
    window_margin_cells: int = 1
    min_window_coverage: float = 0.98
    map_windows_per_vintage: int = 10
    map_imagery_px: int = 1024
    gsd_edges_m: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4)
    min_width_samples: int = 5
    reservoir_size: int = 5000
    seed: int = 0

    def __post_init__(self) -> None:
        if "train" in self.roles:
            raise ValueError("calibration must not read training tiles (role 'train')")
        if self.max_windows_per_vintage < 1:
            raise ValueError("max_windows_per_vintage must be >= 1")
        if self.window_margin_cells < 0:
            raise ValueError("window_margin_cells must be >= 0")
        if not 0.0 < self.min_window_coverage <= 1.0:
            raise ValueError("min_window_coverage must be in (0, 1]")
        if self.map_windows_per_vintage < 0:
            raise ValueError("map_windows_per_vintage must be >= 0")
        if self.map_imagery_px < 0:
            raise ValueError("map_imagery_px must be >= 0")
        if list(self.gsd_edges_m) != sorted(self.gsd_edges_m):
            raise ValueError("gsd_edges_m must be ascending")

    @classmethod
    def from_dict(cls, raw: dict | None) -> "CalibrationConfig":
        raw = dict(raw or {})
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown CalibrationConfig keys: {sorted(unknown)}")
        for key in ("roles", "gsd_edges_m"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(**raw)

    def summary(self) -> "WidthCalibrationSummary":
        return WidthCalibrationSummary(
            gsd_edges=tuple(self.gsd_edges_m),
            min_width_samples=self.min_width_samples,
            reservoir_size=self.reservoir_size,
            seed=self.seed,
        )


# ----------------------------------------------------------------------------- records


@dataclass(frozen=True)
class TileMeta:
    """Where a calibration record came from: tile or window key, vintage, split role and spatial split."""

    key: str
    vintage: str = ""
    role: str = ""
    spatial: str = ""


@dataclass(frozen=True)
class WidthRecord:
    """One road instance's measured vs. recorded width. Lengths in meters unless suffixed ``_px``.

    ``source`` is ``"gt"`` (Stage A on the label) or ``"pred"`` (Stage A on a
    prediction, matched to ``gt_instance_id`` at ``iou``). ``recorded_width_m``
    is the label's `SegmentInfo.width_m`; ``default_width_used`` marks a
    recorded width that was a fallback, not a CSJ value, which calibration
    summaries exclude. ``scale_m_per_px`` is the across-road scale
    (`perpendicular_scale_m`).
    """

    key: str
    vintage: str
    role: str
    spatial: str
    source: str
    instance_id: int
    gt_instance_id: int
    iou: float
    score: float
    segment_id: str
    name: str
    recorded_width_m: float
    default_width_used: bool
    scale_m_per_px: float
    width_px_median: float
    width_px_p75: float
    width_px_iqr: float
    n_width_samples: int
    length_px: float
    touches_border: bool
    n_intersections: int

    @property
    def measured_width_m(self) -> float:
        """Median width in meters."""
        return self.width_px_median * self.scale_m_per_px

    def measured(self, statistic: str) -> float:
        """Width in meters by ``statistic`` (``"median"`` or ``"p75"``)."""
        if statistic == "median":
            return self.width_px_median * self.scale_m_per_px
        if statistic == "p75":
            return self.width_px_p75 * self.scale_m_per_px
        raise ValueError(f"unknown width statistic {statistic!r}; expected one of {WIDTH_STATISTICS}")

    def relative_error(self, statistic: str = "median") -> float:
        """``measured / recorded - 1`` (dimensionless); nan when either is missing."""
        if not self.recorded_width_m or not math.isfinite(self.recorded_width_m):
            return float("nan")
        return self.measured(statistic) / self.recorded_width_m - 1.0

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["measured_width_m"] = self.measured("median")
        row["measured_width_m_p75"] = self.measured("p75")
        row["rel_error_median"] = self.relative_error("median")
        row["rel_error_p75"] = self.relative_error("p75")
        return row


CSV_FIELDS = tuple(f.name for f in fields(WidthRecord)) + (
    "measured_width_m", "measured_width_m_p75", "rel_error_median", "rel_error_p75",
)  # fmt: skip


def _record(
    meta: TileMeta,
    source: str,
    road: RoadObservation,
    label: PanopticLabel,
    gt_instance_id: int,
    iou: float,
    jacobian: np.ndarray,
) -> WidthRecord | None:
    info = next((s for s in label.segments if s.instance_id == gt_instance_id), None)
    if info is None or info.class_id != int(PanopticClass.ROAD) or info.width_m is None:
        return None
    return WidthRecord(
        key=meta.key,
        vintage=meta.vintage,
        role=meta.role,
        spatial=meta.spatial,
        source=source,
        instance_id=road.instance_id,
        gt_instance_id=gt_instance_id,
        iou=iou,
        score=road.score,
        segment_id=info.segment_id or "",
        name=info.name or "",
        recorded_width_m=float(info.width_m),
        default_width_used=bool(info.default_width_used),
        scale_m_per_px=perpendicular_scale_m(jacobian, road.direction_px),
        width_px_median=road.width_px_median,
        width_px_p75=road.width_px_p75,
        width_px_iqr=road.width_px_iqr,
        n_width_samples=road.n_width_samples,
        length_px=road.length_px,
        touches_border=road.touches_border,
        n_intersections=len(road.intersection_ids),
    )


def label_width_records(
    meta: TileMeta, label: PanopticLabel, config: FeatureConfig = DEFAULT_FEATURE_CONFIG
) -> tuple[FrameObservation, list[WidthRecord]]:
    """GT pass for one labelled raster (tile or window): Stage A on the label, one record per road with a recorded width."""
    frame = extract_frame_features(label.semantic, label.instance, None, config)
    jac = pixel_jacobian_enu(label.transform, label.semantic.shape)
    records = [
        r
        for road in frame.roads
        if (r := _record(meta, "gt", road, label, road.instance_id, 1.0, jac)) is not None
    ]
    return frame, records


def prediction_width_records(
    meta: TileMeta,
    label: PanopticLabel,
    semantic: np.ndarray,
    instance: np.ndarray,
    scores: Mapping[int, float] | None = None,
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    iou_thresh: float = 0.5,
) -> tuple[FrameObservation, list[WidthRecord]]:
    """Prediction pass for one labelled raster (tile or window): Stage A on a prediction, each road matched to its GT instance.

    Unmatched predicted roads (false positives at this IoU) produce no record.
    """
    frame = extract_frame_features(semantic, instance, scores, config)
    matches = match_instances(label.instance, instance, iou_thresh)
    jac = pixel_jacobian_enu(label.transform, label.semantic.shape)
    records = []
    for road in frame.roads:
        if road.instance_id not in matches:
            continue
        gt_id, iou = matches[road.instance_id]
        rec = _record(meta, "pred", road, label, gt_id, iou, jac)
        if rec is not None:
            records.append(rec)
    return frame, records


def drop_cut_intersections(
    frame: FrameObservation, transform: Affine, reference: WindowReference
) -> tuple[FrameObservation, int]:
    """``frame`` without the intersections the window edge cuts, and how many were dropped.

    A cut disc has the wrong centroid and radius and is missing legs whatever
    the extractor does, so it is neither shown nor scored. The same rule
    serves the ground-truth mask and a prediction: an intersection goes when
    its own pixels touch the window edge, or when its centroid lies in a true
    junction circle the edge cuts (`ReferenceIntersection.partial`), so a
    predicted disc that stops just short of the edge is not compared with a
    junction that was left out. ``transform`` maps image pixels to WGS84
    degrees. Dropped ids are removed from the roads' ``intersection_ids`` too.
    """
    partial = [j for j in reference.intersections if j.partial]

    def is_cut(junction) -> bool:
        if junction.touches_border:
            return True
        u, v = junction.centroid_px
        lon, lat = transform @ (u + 0.5, v + 0.5)
        p = reference.frame.to_enu(lat, lon)
        return any(math.hypot(p.east - j.center[0], p.north - j.center[1]) <= j.radius_m for j in partial)

    cut = {j.instance_id for j in frame.intersections if is_cut(j)}
    if not cut:
        return frame, 0
    roads = tuple(replace(r, intersection_ids=tuple(i for i in r.intersection_ids if i not in cut)) for r in frame.roads)
    kept = tuple(j for j in frame.intersections if j.instance_id not in cut)
    return replace(frame, roads=roads, intersections=kept), len(cut)


def iter_label_width_records(
    tiles: Iterable[tuple[TileMeta, PanopticLabel]], config: FeatureConfig = DEFAULT_FEATURE_CONFIG
) -> Iterator[WidthRecord]:
    """GT pass over a stream of ``(meta, label)``; one tile resident at a time."""
    for meta, label in tiles:
        yield from label_width_records(meta, label, config)[1]


# ----------------------------------------------------------------------------- summary


@dataclass
class _Moments:
    n: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    total_abs: float = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        self.total += x
        self.total_sq += x * x
        self.total_abs += abs(x)

    def to_dict(self) -> dict[str, float | int | None]:
        if self.n == 0:
            return {"n": 0, "bias": None, "rmse": None, "mae": None}
        return {
            "n": self.n,
            "bias": self.total / self.n,
            "rmse": math.sqrt(self.total_sq / self.n),
            "mae": self.total_abs / self.n,
        }


def gsd_band(scale_m_per_px: float, edges: tuple[float, ...]) -> str:
    """Label for the GSD band ``scale_m_per_px`` falls in, given ascending band ``edges`` (m/px)."""
    lo = 0.0
    for hi in edges:
        if scale_m_per_px < hi:
            return f"{lo:g}-{hi:g}"
        lo = hi
    return f">={lo:g}"


@dataclass
class WidthCalibrationSummary:
    """Fixed-size running summary of `WidthRecord`s (relative width error), grouped for V6.

    Groups: ``(source, vintage, gsd band)`` for each width statistic, plus
    ``(source, "all", "all")``. Records with a fallback recorded width, too
    few width samples, or no finite measurement are counted as excluded,
    not summarised. ``reservoir`` keeps a uniform random sample of at most
    ``reservoir_size`` accepted records for the scatter plot.
    """

    gsd_edges: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4)
    min_width_samples: int = 5
    reservoir_size: int = 5000
    seed: int = 0
    groups: dict[tuple[str, str, str, str], _Moments] = field(default_factory=dict)
    excluded: dict[str, int] = field(default_factory=dict)
    seen: int = 0
    reservoir: list[WidthRecord] = field(default_factory=list)
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def _exclusion(self, rec: WidthRecord) -> str | None:
        if rec.default_width_used:
            return "default_width"
        if rec.n_width_samples < self.min_width_samples:
            return "few_samples"
        if not math.isfinite(rec.relative_error("median")):
            return "no_measurement"
        return None

    def add(self, rec: WidthRecord) -> None:
        reason = self._exclusion(rec)
        if reason is not None:
            self.excluded[reason] = self.excluded.get(reason, 0) + 1
            return
        self.seen += 1
        band = gsd_band(rec.scale_m_per_px, self.gsd_edges)
        for stat in WIDTH_STATISTICS:
            err = rec.relative_error(stat)
            for key in ((rec.source, rec.vintage, band, stat), (rec.source, "all", "all", stat)):
                self.groups.setdefault(key, _Moments()).add(err)
        if len(self.reservoir) < self.reservoir_size:
            self.reservoir.append(rec)
        else:
            j = self._rng.randrange(self.seen)
            if j < self.reservoir_size:
                self.reservoir[j] = rec

    def recommended_statistic(self) -> str | None:
        """Width statistic with the lower relative-error RMSE: prediction records first, else GT."""
        for source in ("pred", "gt"):
            scored = {
                stat: m.to_dict()["rmse"]
                for (src, vin, band, stat), m in self.groups.items()
                if src == source and vin == "all" and band == "all" and m.n
            }
            if scored:
                return min(scored, key=lambda s: scored[s])
        return None

    def to_dict(self) -> dict[str, Any]:
        rows = [
            {"source": s, "vintage": v, "gsd_band_m": b, "statistic": stat, **m.to_dict()}
            for (s, v, b, stat), m in sorted(self.groups.items())
        ]
        return {
            "metric": "relative width error, measured / recorded - 1",
            "accepted": self.seen,
            "excluded": dict(self.excluded),
            "gsd_edges_m": list(self.gsd_edges),
            "recommended_statistic": self.recommended_statistic(),
            "groups": rows,
        }


class WidthRecordWriter:
    """Streams `WidthRecord`s to a CSV as they arrive (one row each), feeding a summary on the way."""

    def __init__(self, handle: TextIO, summary: WidthCalibrationSummary | None = None) -> None:
        self._writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        self._writer.writeheader()
        self.summary = summary
        self.rows = 0

    def write(self, records: Iterable[WidthRecord]) -> None:
        for rec in records:
            self._writer.writerow(rec.to_row())
            self.rows += 1
            if self.summary is not None:
                self.summary.add(rec)


def iter_manifest_labels(
    records: Iterable[Any], labels_dirs: Mapping[str, Path], limit: int | None = None
) -> Iterator[tuple[TileMeta, PanopticLabel]]:
    """``(TileMeta, PanopticLabel)`` for split-manifest records, loading one label at a time.

    ``records`` are `csnav.segmentation.splits.TileRecord`s (duck-typed: ``key``,
    ``vintage``, ``stem``, ``role``, ``spatial``); ``labels_dirs`` maps vintage
    to its label directory. Stops after ``limit`` tiles when given.
    """
    for i, rec in enumerate(records):
        if limit is not None and i >= limit:
            return
        label = PanopticLabel.load(Path(labels_dirs[rec.vintage]) / f"{rec.stem}.tif")
        yield TileMeta(key=rec.key, vintage=rec.vintage, role=rec.role, spatial=rec.spatial), label


def read_width_records(path: str | Path) -> Iterator[dict[str, str]]:
    """Stream rows of a CSV written by `WidthRecordWriter` (strings, as `csv` gives them)."""
    with Path(path).open(encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh)
