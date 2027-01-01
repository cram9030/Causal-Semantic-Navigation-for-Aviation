#!/usr/bin/env python3
"""Measure the segmenter's noise on the hand-labeled windows (stage ``measure_noise``, no GPU).

Input: the masks of ``scripts/predict_labeled_windows.py`` and the occlusion
labels. Stage A runs on each mask and on the ground-truth mask, and both are compared
with the CSJ geometry (`csnav.segmentation.feature_errors`). The tables hold raw
measurements, so the fits of the slice model's mechanisms can apply any rule for a clean
detection without running this again. All are at ``native_6cm``.

* ``roads.csv``      one line per true road and per detection: offset, bearing and width errors
* ``rows.csv``       one line per CSJ row and detection on it, with the row's labeled occlusion state
* ``junctions.csv``  one line per whole junction and per false one, with its labeled state
* ``windows.csv``    one line per window: the area looked at, the denominator of false-positive rates
* ``noise_summary.json``  the errors per vintage, and what was left out

``key`` (vintage and block) joins the tables; ``source`` is ``pred`` or ``gt``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field, fields, make_dataclass
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.data.ground_truth.labels import PanopticClass
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.data.street_topology import StreetRules
from csnav.geometry.raster import pixel_jacobian_enu
from csnav.occlusion_labels.project import LabelingProject, NotReadyError
from csnav.occlusion_labels.sampler import not_counted_because
from csnav.segmentation.config import load_params
from csnav.segmentation.feature_calibration import CalibrationConfig, drop_cut_intersections
from csnav.segmentation.feature_errors import (
    ErrorWriter,
    FeatureErrorSummary,
    IntersectionError,
    RoadError,
    RowSighting,
    compare_to_reference,
    match_predictions,
    row_sightings,
)
from csnav.segmentation.features import FeatureConfig, extract_frame_features
from csnav.segmentation.window_prediction import WindowMasks
from csnav.segmentation.windows import WindowGroundTruth, blank_uncovered, gsd_m, window_grid

#: A labeled junction is the reference's when their centres are this close (meters): both follow the same rule.
SAME_JUNCTION_M = 0.5


@dataclass(frozen=True)
class Seen:
    """What the person labeling recorded. ``left_out``: why the row is in no occlusion rate, empty when it is.

    ``covered_share`` 0-1; ``shift_m`` and ``mismatch`` as in `csnav.occlusion_labels.storage.RowLabel`.
    """

    state: str = ""
    covered_share: float = math.nan
    unsure: bool = False
    map_error: bool = False
    mismatch: str = ""
    shift_m: float = 0.0
    left_out: str = "not labeled"


@dataclass(frozen=True)
class WindowLine:
    """One window: ``area_m2`` of ground with imagery, and its centre in WGS84 degrees."""

    key: str
    vintage: str
    area_m2: float
    center_lat: float
    center_lon: float


def _with_label(record_type: type) -> type:
    """``record_type`` with `Seen`'s columns after its own."""
    columns = [(f.name, f.type, field(default=f.default)) for f in (*fields(record_type), *fields(Seen))]
    return make_dataclass(f"Labeled{record_type.__name__}", columns, frozen=True)


LabeledRow, LabeledJunction = _with_label(RowSighting), _with_label(IntersectionError)


def _merged(record, seen: Seen, cls: type):
    return cls(**vars(record), **vars(seen))


def _row_labels(project: LabelingProject, window, label) -> dict[str, Seen]:
    recorded = {r.object_id: r for r in label.rows}
    return {s.key: Seen(s.state, s.share, s.unsure, s.map_error, recorded[s.key].mismatch, recorded[s.key].shift_m,
                        not_counted_because(s, project.config) or "")
            for s in project.labeled(window.vintage, window.block).rows}  # fmt: skip


def _junction_labels(project: LabelingProject, window, label, reference) -> dict[int, Seen]:
    """By the reference's instance id."""
    centers = {j.junction_id: reference.frame.to_enu(j.center[1], j.center[0]) for j in label.junctions}
    out = {}
    for s in project.labeled(window.vintage, window.block).junctions:
        at = centers[s.key]
        for j in reference.whole_intersections:
            if math.hypot(at.east - j.center[0], at.north - j.center[1]) <= SAME_JUNCTION_M:
                out[j.instance_id] = Seen(s.state, s.share, s.unsure, s.map_error, "", 0.0,
                                          not_counted_because(s, project.config) or "")  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--predictions", type=Path, required=True, help="output of predict_labeled_windows")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    raw = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    seg = load_params(args.params)
    features = FeatureConfig.from_dict(raw["causal_model"]["features"])
    cal = CalibrationConfig.from_dict(raw["causal_model"]["calibration"])
    try:
        project = LabelingProject.load(args.params)
    except NotReadyError as exc:
        raise SystemExit(str(exc)) from exc
    builder = GroundTruthBuilder(**StreetRules.from_params(raw["ground_truth"]).builder_kwargs())
    truth = WindowGroundTruth(dict.fromkeys(project.vintages, project.streets_path), builder)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    errors, counts, area = FeatureErrorSummary(), Counter(), Counter()
    kinds = {"roads": RoadError, "rows": LabeledRow, "junctions": LabeledJunction, "windows": WindowLine}
    files = {name: (args.out_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") for name in kinds}
    out = {name: ErrorWriter(files[name], kind) for name, kind in kinds.items()}
    try:
        for window, label in project.finished(need_imagery=False):
            path = args.predictions / f"{window.key}.npz"
            if not path.exists():
                continue
            masks = WindowMasks.load(path)
            (xmin, ymin, xmax, ymax), (height, width) = window.bounds, masks.semantic.shape
            grid = window_grid(window.bounds, [((xmax - xmin) / width, (ymax - ymin) / height)])
            true = blank_uncovered(truth.label(window, grid, seg.split.canonical_level), masks.covered)
            reference = truth.reference(window)
            on_rows = _row_labels(project, window, label)
            on_junctions = _junction_labels(project, window, label, reference)
            jacobian = pixel_jacobian_enu(grid.transform, grid.shape)
            matches, pieces = match_predictions(
                true.instance, masks.instance, [r.instance_id for r in reference.roads],
                np.unique(masks.instance[masks.semantic == int(PanopticClass.ROAD)]).tolist(), seg.eval.iou_thresh, cal.piece_min_inside,
            )  # fmt: skip
            sources = {
                "gt": (true.semantic, true.instance, None, None, None),
                "pred": (masks.semantic, masks.instance, masks.scores, matches, pieces),
            }
            for source, (semantic, instance, scores, matched, on_road) in sources.items():
                frame = extract_frame_features(semantic, instance, scores, features, jacobian)
                frame, _ = drop_cut_intersections(frame, grid.transform, reference)
                shared = (window.key, window.vintage, source, frame, reference, grid.transform, matched, on_road)
                roads, junctions = compare_to_reference(*shared)
                errors.add(roads + junctions)
                out["roads"].write(roads)
                out["rows"].write(_merged(r, on_rows.get(r.segment_id, Seen()), LabeledRow) for r in row_sightings(*shared))
                out["junctions"].write(_merged(j, on_junctions.get(j.gt_instance_id, Seen()), LabeledJunction) for j in junctions)
            center = reference.frame
            ground = float(masks.covered.sum()) * gsd_m(grid) ** 2
            out["windows"].write([WindowLine(window.key, window.vintage, ground, center.origin_lat, center.origin_lon)])
            for vintage in ("all", window.vintage):
                counts[f"windows:{vintage}"] += 1
                area[vintage] += ground
    finally:
        for fh in files.values():
            fh.close()
    if not area:
        raise SystemExit(f"no finished labeled window has a prediction in {args.predictions}")

    done = sum(project.labeled(v, b).done for v in project.vintages for b in project.store.blocks(v))
    unused = done - counts["windows:all"]
    measured = errors.to_dict()
    summary = {
        "scale": seg.stratum,
        "windows": {k.split(":")[1]: n for k, n in sorted(counts.items()) if k.startswith("windows:")},
        "labeled_windows_not_used": unused,
        "area_km2": {k: v / 1e6 for k, v in sorted(area.items())},
        "false_per_km2": {
            v: {kind: 1e6 * measured["pred"].get(v, {}).get(kind, {}).get("status", {}).get("false_positive", 0) / area[v]
                for kind in ("roads", "intersections")} for v in sorted(area)
        },
        "features": measured,
    }  # fmt: skip
    (args.out_dir / "noise_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"measured {counts['windows:all']} windows, {area['all'] / 1e6:.2f} km2; {unused} labeled windows not used")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
