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
import os
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import IO, Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.causal_model.config import SOLVER_MODES, SolverConfig, load_noise_sets
from csnav.causal_model.filter_loop import FilterLoop, FilterStep, Frame, PosteriorState
from csnav.causal_model.trace import trace_slice
from csnav.sim.rendering import RenderedSlice, render_slice
from csnav.sim.segmenters import SavedMasks, SegmentationSource
from csnav.sim.slice_inputs import SliceInputs, SliceSettings
from csnav.sim.slice_scoring import (
    SliceScore,
    as_row,
    road_outside_mask,
    rows_right,
    score_prediction,
    score_solution,
    summarize,
    true_position_enu,
    true_rows,
)
from csnav.sim.track_io import StoredSlice
from csnav.viz.slice_inspector import RunView, SliceInspector, frame_rgb

logger = logging.getLogger("solve_slices")

#: What the page says about each segmentation source.
SOURCES = {
    "mask2former": "The masks are the trained network's output on held-out imagery of {imagery}.",
    "oracle": "SYNTHETIC MASKS: drawn from the CSJ street map, as if a network made no error. They test the solver, not the system.",
    "noisy_oracle": "SYNTHETIC MASKS: drawn from the CSJ street map, with random misses and false detections. They test the solver, not the system.",
}


@dataclass(frozen=True)
class SolveSettings(SliceSettings):
    """``causal_model.solve_slices``. ``chain``: each slice starts from the previous one's answer."""

    chain: bool
    compare_modes: bool


@dataclass
class Shown:
    """What the masks showed over the whole run: one value per slice, as shares of a frame or its ground."""

    road_outside: list[float] = field(default_factory=list)
    trained: list[float] = field(default_factory=list)

    def add(self, source: SegmentationSource, frame_missing: float | None) -> str:
        """Takes in one slice and says it in words for the page."""
        facts = []
        if frame_missing is not None:
            self.road_outside.append(frame_missing)
            facts.append(f"The masks show {1 - frame_missing:.0%} of the mapped road surface.")
        if isinstance(source, SavedMasks):
            masks = source.masks
            self.trained.append(masks.trained_share)
            facts.append(f"{masks.trained_share:.0%} of this ground was in the training blocks, in other years' imagery.")
            if masks.covered_share < 0.995:
                facts.append(f"Only {masks.covered_share:.0%} of the frame has imagery.")
        return " ".join(facts)


def run_view(name: str, stored: StoredSlice, rendered: RenderedSlice, step: FilterStep, loop: FilterLoop) -> RunView:
    """One run's solved slice, scored against the truth."""
    evidence, solution = step.evidence, step.solution
    truth_enu, rows = true_position_enu(stored, evidence.pose), true_rows(stored, rendered, evidence)
    heading, at = loop.trajectory.heading_at(stored.truth.arc_length_m), (stored.track, stored.truth.index, name)
    return RunView(
        evidence, trace_slice(step, loop.mechanisms, loop.config),
        solution.state,
        {"prediction": score_prediction(evidence, truth_enu, heading, *at),
         "updated": score_solution(solution, evidence, truth_enu, heading, rows, *at)},
        truth_enu, rows, {d: rows_right(r, rows[d]) for d, r in solution.best.roads.items()},
    )  # fmt: skip


def solve(
    inputs: SliceInputs, settings: SolveSettings, runs: Mapping[str, FilterLoop]
) -> Iterator[tuple[StoredSlice, SegmentationSource, RenderedSlice, dict[str, RunView]]]:
    """Every selected slice, rendered once and solved by every run."""
    masks, mosaic = inputs.mask_source(settings), inputs.mosaic(settings)
    previous: dict[tuple[int, str], PosteriorState] = {}
    for stored in settings.selection.read(inputs.tracks_path):
        truth, source = stored.truth, masks(stored)
        rendered = render_slice(stored, inputs.streets, source, inputs.builder.camera, inputs.labels, mosaic)
        frame, views = Frame(truth.time_s, truth.attitude, rendered.segmentation), {}
        for name, loop in runs.items():
            before = previous.get((stored.track, name)) if settings.chain else None
            prediction = truth.prediction if before is None else loop.predict(before, truth.time_s)
            step = loop.step(prediction, frame, before)
            previous[stored.track, name] = step.posterior
            views[name] = run_view(name, stored, rendered, step, loop)
        yield stored, source, rendered, views


def _open(path: str | None) -> IO[str]:
    """``path`` for writing, its folder made; without one, a file that keeps nothing."""
    target = Path(path or os.devnull)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.open("w", newline="", encoding="utf-8")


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
    raw: dict[str, Any] = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    cm, inputs = raw["causal_model"], SliceInputs.from_params(raw, params_path.parent)
    settings = SolveSettings.from_params(raw, "solve_slices")
    config, noise_sets = SolverConfig.from_dict(cm["solver"]), load_noise_sets(cm, params_path.parent)
    modes = [config.mode, *(m for m in SOLVER_MODES if m != config.mode and settings.compare_modes)]
    route = inputs.scenario.trajectory_set.primary
    runs = {
        f"{noise}/{mode}": FilterLoop(inputs.builder, inputs.manifests, route, mechanisms, replace(config, mode=mode))
        for mode in modes for noise, mechanisms in noise_sets.items()
    }  # fmt: skip

    start = ("Each slice starts from the previous slice's answer." if settings.chain
             else "Each slice is solved on its own, from the simulator's stored prediction.")  # fmt: skip
    page = SliceInspector(
        f"Slice inspector: {inputs.scenario.id}", noise_sets,
        (f"Simulated flight. {SOURCES[settings.segmenter].format(imagery=Path(settings.imagery_dir or '').name)}",
         f"{start} Noise values: {', '.join(noise_sets)}."),
        settings.image_px, settings.chain,
    )  # fmt: skip
    scores: list[SliceScore] = []
    shown = Shown()
    with _open(args.errors) as errors, _open(args.traces) as traces:
        rows = csv.DictWriter(errors, [f.name for f in fields(SliceScore)])
        rows.writeheader()
        for stored, source, rendered, views in solve(inputs, settings, runs):
            track, index = stored.track, stored.truth.index
            for name, view in views.items():
                scores += view.scores.values()
                rows.writerows(as_row(s) for s in view.scores.values())
                traces.write(json.dumps({"track": track, "index": index, "run": name, **view.trace}) + "\n")
            missing, frame_missing = road_outside_mask(rendered)
            image = frame_rgb(rendered.image, rendered.segmentation.semantic)
            page.add(track, index, image, views, missing, shown.add(source, frame_missing))
            logger.info("track %d slice %d: %s", track, index,
                        ", ".join(f"{name} {v.scores['updated'].horizontal_m:.2f} m" for name, v in views.items()))  # fmt: skip
    if not page.slices:
        raise ValueError("causal_model.solve_slices selects no slice")
    logger.info("wrote %s", page.save(args.page))
    summary = {"segmenter": settings.segmenter, "tube_radius_m": inputs.scenario.conops.tube_radius, "chain": settings.chain,
               "road_outside_mask_median": round(float(np.median(shown.road_outside)), 3) if shown.road_outside else None,
               "trained_ground_share_mean": round(float(np.mean(shown.trained)), 3) if shown.trained else None,
               "runs": summarize(scores)}  # fmt: skip
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("summary: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
