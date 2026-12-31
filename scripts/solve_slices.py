#!/usr/bin/env python3
"""Solve simulated slices (N1-N5) and show the errors, slice by slice (Phase 3 plan §8: V1, V8, V11).

For each selected slice of ``causal_model.sim``'s tracks: render the frame at
the true state, segment it, build the runtime evidence through the stored
prediction, and solve it with ``causal_model.solver`` and
``causal_model.mechanisms``. Slices are solved one at a time, each from its
own stored prediction; the filter loop does not exist yet. It writes:

* ``--page``: the slice inspector (`csnav.viz.slice_inspector`): error
  distributions, and every slice's causal diagram with its values.
* ``--errors``: one CSV row per slice and source (the prediction, each solver).
* ``--traces``: one JSON line per slice and solver: the value of every node.
* ``--summary``: JSON metrics.

``causal_model.solve_slices`` selects the slices (tracks are streamed and
reading stops at ``max_slices``), the segmentation source, and how much
occlusion to add. ``compare_modes`` also runs the solver mode that
``causal_model.solver.mode`` does not select.

Example::

    uv run python scripts/solve_slices.py --params params.yaml --page out/phase3/slices/inspector.html
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections.abc import Mapping
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.causal_model.association import solve_slice
from csnav.causal_model.config import Mechanisms, SolverConfig
from csnav.causal_model.trace import trace_slice
from csnav.data.arcgis.streets import segments_from_geojson
from csnav.data.ground_truth.labels import PanopticClass
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.data.lidar import DemRaster
from csnav.data.street_topology import StreetRules
from csnav.geometry.centerline_match import rows_under
from csnav.geometry.vertical import (
    Navd88ToWgs84,
    OrthometricGround,
    VerticalDatumConfig,
)
from csnav.scene_graph.slice_builder import SliceBuilder
from csnav.segmentation.features import FeatureConfig
from csnav.sim.frames import StreetIndex, TileMosaic
from csnav.sim.segmenters import NoisyOracleSource, OccludedSource, OracleSource
from csnav.sim.slice_scoring import (
    SliceScore,
    as_row,
    rows_right,
    score_prediction,
    score_solution,
    summarize,
)
from csnav.sim.track_io import read_tracks
from csnav.trajectory.config import load_scenario
from csnav.trajectory.manifest import ManifestBundle
from csnav.viz.slice_inspector import SliceInspector, frame_rgb
from csnav.viz.slice_view import SliceReview, review_slice

logger = logging.getLogger("solve_slices")

KEYS = {"tracks", "every_n_slices", "max_slices", "segmenter", "seed", "occlusion", "compare_modes", "imagery_dir", "image_px"}
MODES = ("joint", "two_stage")


def _segmenter(settings: dict, raw: dict, root: Path):
    name, seed = settings.get("segmenter", "oracle"), int(settings.get("seed", 0))
    if name == "oracle":
        source = OracleSource()
    elif name == "noisy_oracle":
        from csnav.segmentation.noise_priors import NoisePriors

        priors = NoisePriors.load(root / raw["segmentation"]["output"]["priors"])
        source = NoisyOracleSource.from_noise_priors(priors, seed=seed)
    else:
        raise ValueError(f"unknown causal_model.solve_slices.segmenter {name!r} (oracle or noisy_oracle)")
    trees = settings.get("occlusion")
    if trees and float(trees["broken_share"]) > 0:
        return lambda metres_per_px: OccludedSource(
            source, float(trees["broken_share"]), int(trees["crowns"]), float(trees["crown_radius_m"]) / metres_per_px, seed
        ), f"{name}+occlusion"
    return lambda metres_per_px: source, name


def true_rows(review: SliceReview) -> dict[int, dict[str, float]]:
    """Detection id -> meters of each CSJ row truly under it (empty for a false positive)."""
    segments = {s.instance_id: s for s in review.label.segments}
    parts = {
        k.segment_id: [review.truth_pose.from_wgs84(np.asarray(p, dtype=float)) for p in k.landmark.parts]
        for k in review.evidence.candidates.roads
    }
    out: dict[int, dict[str, float]] = {}
    for road in review.through_truth.roads:
        truth = segments.get(review.segmentation.true_instance.get(road.instance_id, 0))
        ids = () if truth is None else truth.segment_ids or ((truth.segment_id,) if truth.segment_id else ())
        rows = {i: parts[i] for i in ids if i in parts}
        out[road.instance_id] = rows_under(road.polyline_enu, rows) if rows and road.has_centerline else {}
    return out


def hidden_share(review: SliceReview) -> dict[str, float]:
    """CSJ row -> share of its road's true pixels the segmentation does not show (one value per labelled road)."""
    road, out = int(PanopticClass.ROAD), {}
    for s in review.label.segments:
        surface = review.label.instance == s.instance_id
        if s.class_id != road or not surface.any():
            continue
        covered = 1.0 - float((review.segmentation.semantic[surface] == road).mean())
        out.update(dict.fromkeys(s.segment_ids or (s.segment_id,), covered))
    return out


class _Errors:
    """The ``--errors`` CSV, written as slices are solved."""

    def __init__(self, path: str | None) -> None:
        self.scores: list[SliceScore] = []
        self._fh = None
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._fh = Path(path).open("w", newline="", encoding="utf-8")
            self._csv = csv.DictWriter(self._fh, [f.name for f in fields(SliceScore)])
            self._csv.writeheader()

    def add(self, scores: list[SliceScore]) -> None:
        self.scores += scores
        if self._fh:
            self._csv.writerows(as_row(s) for s in scores)

    def close(self) -> None:
        if self._fh:
            self._fh.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--page", required=True, help="slice inspector to write")
    parser.add_argument("--errors", default=None, help="optional CSV of errors")
    parser.add_argument("--traces", default=None, help="optional JSON-lines traces")
    parser.add_argument("--summary", default=None, help="optional JSON metrics")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    params_path = Path(args.params)
    root = params_path.parent
    raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    cm = raw["causal_model"]
    settings: Mapping = cm["solve_slices"]
    unknown = set(settings) - KEYS
    if unknown:
        raise ValueError(f"unknown causal_model.solve_slices keys: {sorted(unknown)}")
    config, mechanisms = SolverConfig.from_dict(cm["solver"]), Mechanisms.from_dict(cm["mechanisms"])
    modes = [config.mode, *(m for m in MODES if m != config.mode and settings.get("compare_modes", True))]
    sim = cm["sim"]
    scenario = load_scenario(root / sim["scenario"])
    if sim.get("tube_radius_m") is not None:
        scenario = scenario.with_tube_radius(float(sim["tube_radius_m"]))
    sim_dir = root / cm["output"]["sim_dir"]
    bundle = ManifestBundle.load(sim_dir / "manifests.json")
    converter = Navd88ToWgs84(VerticalDatumConfig.from_dict(raw.get("vertical_datum")))
    ground = OrthometricGround(DemRaster.open(root / raw["lidar"]["output"]).orthometric_height_m, converter)
    builder = SliceBuilder(scenario.conops, ground, FeatureConfig.from_dict(cm.get("features")))
    streets = StreetIndex(segments_from_geojson(json.loads((root / raw["streets"]["output"]).read_text(encoding="utf-8"))))
    labels = GroundTruthBuilder(**StreetRules.from_params(raw["ground_truth"]).builder_kwargs())
    make_segmenter, source_name = _segmenter(dict(settings), raw, root)
    mosaic, imagery = None, settings.get("imagery_dir")
    if imagery and (root / imagery).is_dir() and scenario.conops.tile_level is not None:
        mosaic = TileMosaic(root / imagery, scenario.conops.tile_level)
    elif imagery:
        logger.warning("no imagery at %s (or no conops.tile_level): frames show the mask only", imagery)
    trajectory = scenario.trajectory_set.primary

    page = SliceInspector(
        f"Slice inspector: {scenario.id}",
        (f"Simulated flight, segmentation: {source_name}. Each slice is solved on its own from the stored prediction.",
         "The noise values are hand-set, not fitted, so read the errors as a test of the method, not a forecast."),
        int(settings.get("image_px", 640)),
    )  # fmt: skip
    tracks, every = {int(t) for t in settings.get("tracks", [0])}, max(1, int(settings.get("every_n_slices", 1)))
    limit = int(settings.get("max_slices", 60))
    errors, segmenter = _Errors(args.errors), None
    traces = None
    if args.traces:
        Path(args.traces).parent.mkdir(parents=True, exist_ok=True)
        traces = Path(args.traces).open("w", encoding="utf-8")
    try:
        for stored in read_tracks(sim_dir / "tracks.parquet"):
            if len(page.slices) >= limit:
                break
            if stored.track not in tracks or stored.truth.index % every:
                continue
            truth = stored.truth
            if segmenter is None:  # tree crowns are given in meters on the ground
                focal = float(np.mean(builder.camera.intrinsics()[:2]))
                segmenter = make_segmenter((truth.state.height - stored.ground_height_m) / focal)
            review = review_slice(stored, streets, segmenter, builder, bundle, labels, mosaic)
            evidence = review.evidence
            truth_enu = np.array([-review.delta_enu[0], -review.delta_enu[1], truth.state.height])
            heading = trajectory.heading_at(truth.arc_length_m)
            rows = true_rows(review)
            solutions = {m: solve_slice(evidence, mechanisms, replace(config, mode=m)) for m in modes}
            scores = [score_prediction(evidence, truth_enu, heading, stored.track, truth.index)]
            scores += [score_solution(s, evidence, truth_enu, heading, rows, stored.track, truth.index) for s in solutions.values()]
            traced = {m: trace_slice(evidence, s, mechanisms, replace(config, mode=m)) for m, s in solutions.items()}
            errors.add(scores)
            if traces:
                for t in traced.values():
                    traces.write(json.dumps({"track": stored.track, "index": truth.index, **t}) + "\n")
            page.add(
                stored.track, truth.index, evidence,
                frame_rgb(review.image, review.segmentation.semantic, int(PanopticClass.ROAD), int(PanopticClass.INTERSECTION)),
                traced, {m: s.state for m, s in solutions.items()}, scores, truth_enu, rows,
                {m: {d: rows_right(r, rows[d]) for d, r in s.best.roads.items()} for m, s in solutions.items()},
                hidden_share(review),
            )  # fmt: skip
            logger.info("track %d slice %d: %s", stored.track, truth.index,
                        ", ".join(f"{s.source} {s.horizontal_m:.2f} m" for s in scores))  # fmt: skip
    finally:
        errors.close()
        if traces:
            traces.close()
    if not page.slices:
        raise ValueError(f"no slice of tracks {sorted(tracks)} was selected")
    logger.info("wrote %s", page.save(args.page))
    summary = {"segmenter": source_name, "tube_radius_m": scenario.conops.tube_radius, "solver": config.mode,
               "sources": summarize(errors.scores)}  # fmt: skip
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("summary: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
