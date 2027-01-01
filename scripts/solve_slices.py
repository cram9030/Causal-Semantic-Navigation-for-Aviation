#!/usr/bin/env python3
"""Solve simulated slices (N1-N5) and show the errors, slice by slice (Phase 3 plan §8: V1, V8, V11).

For each selected slice of ``causal_model.sim``'s tracks: render the frame at
the true state, take its masks, and solve it in every *run*: each noise set of
``causal_model.noise_sets.use``, with the solver of ``causal_model.solver``.
With ``chain`` a run is a filter loop (`csnav.causal_model.filter_loop`): each
slice's prediction starts from that run's own previous answer. Without it every
slice starts from the simulator's stored prediction. It writes:

* ``--page``: the slice inspector (`csnav.viz.slice_inspector`): error
  distributions, and every slice's causal diagram with its values.
* ``--errors``: two CSV rows per slice and run (the prediction, the updated state).
* ``--traces``: one JSON line per slice and run: the value of every node.
* ``--summary``: JSON metrics.

``causal_model.solve_slices`` selects the slices (tracks are streamed and
reading stops at ``max_slices``) and the segmentation source: ``mask2former``,
the trained network's masks from ``scripts/predict_flight_masks.py``, or a
synthetic one (``oracle``, ``noisy_oracle``) to test the solver on its own.
``compare_modes`` adds runs with the solver mode that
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
from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.causal_model.config import SolverConfig, load_noise_sets
from csnav.causal_model.filter_loop import FilterLoop, FilterStep, Frame, PosteriorState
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
from csnav.sim.flight_masks import FrameMasks, SavedMasks, selected_slices
from csnav.sim.frames import CameraView, StreetIndex, TileMosaic, camera_view
from csnav.sim.segmenters import NoisyOracleSource, OracleSource, SegmentationSource
from csnav.sim.slice_scoring import (
    SliceScore,
    as_row,
    rows_right,
    score_prediction,
    score_solution,
    summarize,
)
from csnav.sim.track_io import StoredSlice
from csnav.trajectory.config import load_scenario
from csnav.trajectory.manifest import ManifestBundle
from csnav.viz.slice_inspector import RunView, SliceInspector, frame_rgb
from csnav.viz.slice_view import (
    RenderedSlice,
    SliceReview,
    render_slice,
    review_evidence,
)

logger = logging.getLogger("solve_slices")

KEYS = {"tracks", "every_n_slices", "max_slices", "segmenter", "seed", "compare_modes", "chain", "imagery_dir", "image_px"}
MODES = ("joint", "two_stage")


#: What the page says about each segmentation source.
SOURCES = {
    "mask2former": "The masks are the trained network's output on held-out imagery of {imagery}.",
    "oracle": "SYNTHETIC MASKS: drawn from the CSJ street map, as if a network made no error. They test the solver, not the system.",
    "noisy_oracle": "SYNTHETIC MASKS: drawn from the CSJ street map, with random misses and false detections. They test the solver, not the system.",
}


def _segmenter(settings: Mapping, raw: dict, root: Path) -> Callable[[StoredSlice, CameraView], SegmentationSource]:
    """What gives each slice its masks: the network's saved ones, or a synthetic source."""
    name, cm, seg = settings.get("segmenter", "mask2former"), raw["causal_model"], raw["segmentation"]
    if name == "mask2former":
        directory = root / cm["output"]["flight_masks_dir"]
        iou, inside = float(seg["eval"]["iou_thresh"]), cm["calibration"]["piece_min_inside"]
        return lambda stored, view: SavedMasks(FrameMasks.load(FrameMasks.path(directory, stored), view), iou, inside)
    if name == "oracle":
        source: SegmentationSource = OracleSource()
    elif name == "noisy_oracle":
        from csnav.segmentation.noise_priors import NoisePriors

        priors = NoisePriors.load(root / seg["output"]["priors"])
        source = NoisyOracleSource.from_noise_priors(priors, seed=int(settings.get("seed", 0)))
    else:
        raise ValueError(f"unknown causal_model.solve_slices.segmenter {name!r} ({', '.join(SOURCES)})")
    return lambda stored, view: source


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


def road_outside_mask(rendered: RenderedSlice) -> tuple[dict[str, float], float | None]:
    """Share of the mapped road surface the masks do not show as road: per CSJ row, and over the whole frame.

    One value per labelled road, given to each of its rows; ``None`` without a mapped road in the frame. It says
    what the network missed, for whatever reason: cover, shade, its own error or a wrong map.
    """
    road, rows, shown, total = int(PanopticClass.ROAD), {}, 0, 0
    for s in rendered.label.segments:
        surface = rendered.label.instance == s.instance_id
        size = int(surface.sum())
        if s.class_id != road or not size:
            continue
        seen = int((rendered.segmentation.semantic[surface] == road).sum())
        rows.update(dict.fromkeys(s.segment_ids or (s.segment_id,), 1.0 - seen / size))
        shown, total = shown + seen, total + size
    return rows, 1.0 - shown / total if total else None


def run_view(name: str, stored: StoredSlice, rendered: RenderedSlice, step: FilterStep, loop: FilterLoop) -> RunView:
    """One run's solved slice, scored against the truth."""
    truth, evidence = stored.truth, step.evidence
    review = review_evidence(stored, rendered, evidence, loop.builder.manifest_for(loop.manifests, evidence.prediction))
    truth_enu = np.array([-review.delta_enu[0], -review.delta_enu[1], truth.state.height])
    heading, rows = loop.trajectory.heading_at(truth.arc_length_m), true_rows(review)
    at = (stored.track, truth.index, name)
    return RunView(
        evidence, trace_slice(step, loop.mechanisms, loop.config),
        step.solution.state,
        {"prediction": score_prediction(evidence, truth_enu, heading, *at),
         "updated": score_solution(step.solution, evidence, truth_enu, heading, rows, *at)},
        truth_enu, rows, {d: rows_right(r, rows[d]) for d, r in step.solution.best.roads.items()},
    )  # fmt: skip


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
    config, noise_sets = SolverConfig.from_dict(cm["solver"]), load_noise_sets(cm, root)
    modes = [config.mode, *(m for m in MODES if m != config.mode and settings.get("compare_modes", False))]
    chain = bool(settings.get("chain", True))
    sim = cm["sim"]
    scenario = load_scenario(root / sim["scenario"])
    if sim.get("tube_radius_m") is not None:
        scenario = scenario.with_tube_radius(float(sim["tube_radius_m"]))
    sim_dir = root / cm["output"]["sim_dir"]
    bundle = ManifestBundle.load(sim_dir / "manifests.json")
    converter = Navd88ToWgs84(VerticalDatumConfig.from_dict(raw.get("vertical_datum")))
    ground = OrthometricGround(DemRaster.open(root / raw["lidar"]["output"]).orthometric_height_m, converter)
    builder = SliceBuilder(
        scenario.conops, ground, FeatureConfig.from_dict(cm.get("features")), StreetRules.from_params(raw["ground_truth"])
    )
    streets = StreetIndex(segments_from_geojson(json.loads((root / raw["streets"]["output"]).read_text(encoding="utf-8"))))
    labels = GroundTruthBuilder(**StreetRules.from_params(raw["ground_truth"]).builder_kwargs())
    source_name, segmenter = str(settings.get("segmenter", "mask2former")), _segmenter(settings, raw, root)
    mosaic, imagery = None, settings.get("imagery_dir")
    if imagery and (root / imagery).is_dir() and scenario.conops.tile_level is not None:
        mosaic = TileMosaic(root / imagery, scenario.conops.tile_level)
    elif imagery:
        logger.warning("no imagery at %s (or no conops.tile_level): frames show the mask only", imagery)
    runs = {
        f"{noise}/{mode}": FilterLoop(builder, bundle, scenario.trajectory_set.primary, mechanisms, replace(config, mode=mode))
        for mode in modes for noise, mechanisms in noise_sets.items()
    }  # fmt: skip

    start = ("Each slice starts from the previous slice's answer." if chain
             else "Each slice is solved on its own, from the simulator's stored prediction.")  # fmt: skip
    page = SliceInspector(
        f"Slice inspector: {scenario.id}", noise_sets,
        (f"Simulated flight. {SOURCES[source_name].format(imagery=Path(imagery or '').name)}",
         f"{start} Noise values: {', '.join(noise_sets)}."),
        int(settings.get("image_px", 640)), chain,
    )  # fmt: skip
    errors, outside, trained = _Errors(args.errors), [], []
    previous: dict[tuple[int, str], PosteriorState] = {}
    traces = None
    if args.traces:
        Path(args.traces).parent.mkdir(parents=True, exist_ok=True)
        traces = Path(args.traces).open("w", encoding="utf-8")
    try:
        for stored in selected_slices(sim_dir / "tracks.parquet", settings):
            truth = stored.truth
            source = segmenter(stored, camera_view(builder.camera, truth.state, truth.attitude, stored.ground_height_m))
            rendered = render_slice(stored, streets, source, builder.camera, labels, mosaic)
            frame, views = Frame(truth.time_s, truth.attitude, rendered.segmentation), {}
            for name, loop in runs.items():
                before = previous.get((stored.track, name)) if chain else None
                prediction = truth.prediction if before is None else loop.predict(before, truth.time_s)
                step = loop.step(prediction, frame, before)
                previous[stored.track, name] = step.posterior
                views[name] = view = run_view(name, stored, rendered, step, loop)
                errors.add(list(view.scores.values()))
                if traces:
                    traces.write(json.dumps({"track": stored.track, "index": truth.index, "run": name, **view.trace}) + "\n")
            missing, frame_missing = road_outside_mask(rendered)
            facts = [] if frame_missing is None else [f"The masks show {1 - frame_missing:.0%} of the mapped road surface."]
            if frame_missing is not None:
                outside.append(frame_missing)
            if isinstance(source, SavedMasks):
                trained.append(source.masks.trained_share)
                facts.append(f"{source.masks.trained_share:.0%} of this ground was in the training blocks, in other years' imagery.")
                if source.masks.covered_share < 0.995:
                    facts.append(f"Only {source.masks.covered_share:.0%} of the frame has imagery.")
            page.add(
                stored.track, truth.index,
                frame_rgb(rendered.image, rendered.segmentation.semantic, int(PanopticClass.ROAD), int(PanopticClass.INTERSECTION)),
                views, missing, " ".join(facts),
            )  # fmt: skip
            logger.info("track %d slice %d: %s", stored.track, truth.index,
                        ", ".join(f"{name} {v.scores['updated'].horizontal_m:.2f} m" for name, v in views.items()))  # fmt: skip
    finally:
        errors.close()
        if traces:
            traces.close()
    if not page.slices:
        raise ValueError("causal_model.solve_slices selects no slice")
    logger.info("wrote %s", page.save(args.page))
    summary = {"segmenter": source_name, "tube_radius_m": scenario.conops.tube_radius, "chain": chain,
               "road_outside_mask_median": round(float(np.median(outside)), 3) if outside else None,
               "trained_ground_share_mean": round(float(np.mean(trained)), 3) if trained else None,
               "runs": summarize(errors.scores)}  # fmt: skip
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("summary: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
