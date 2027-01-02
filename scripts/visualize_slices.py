#!/usr/bin/env python3
"""V4 for step 5: N1-N3 of selected simulated slices, at x̂_t and against the truth (Phase 3 plan §8).

For each selected slice of ``causal_model.sim``'s tracks this renders the
camera frame at the true state, segments it, runs the runtime
`csnav.scene_graph.slice_builder.SliceBuilder` (N2 lookup in the pinned
manifest, N3 Stage A and Stage B through the stored prediction x̂_t), and
scores every detection against its true landmark. It writes:

* ``--map``: the review page (`csnav.viz.slice_view`): footprints, N2
  candidates, N3 detections through x̂_t and through the truth, and a frame
  panel per slice.
* ``--records``: one CSV row per detection (`DetectionRecord`).
* ``--summary``: JSON metrics: N2 recall, width / offset / bearing /
  intersection residuals after removing the exact effect of x̂_t's error.

Settings come from ``causal_model.slice_view`` (which slices, which
segmentation source, imagery for the frame panel), ``causal_model.features``
(Stage A) and ``causal_model.calibration.min_width_samples``. The slice
selection is bounded: tracks are streamed and reading stops at
``max_slices``.

Ground below x̂_t comes from the 3DEP DEM (``lidar.output``) converted per
``vertical_datum``, as in ``scripts/simulate_flights.py``; the GEOID18 grid
must be installed.

Example::

    uv run python scripts/visualize_slices.py --params params.yaml \\
        --map out/phase3/features/slice_view.html
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.sim.slice_inputs import SYNTHETIC, SliceInputs, SliceSettings
from csnav.viz.map_view import save_map
from csnav.viz.slice_view import SliceViewBuilder, review_slice, write_records

logger = logging.getLogger("visualize_slices")


@dataclass(frozen=True)
class ViewSettings(SliceSettings):
    """``causal_model.slice_view``. ``width_statistic`` is the width measure the page scores (``median`` or ``p75``)."""

    width_statistic: str

    def __post_init__(self) -> None:
        if self.segmenter not in SYNTHETIC:
            raise ValueError(f"causal_model.slice_view.segmenter must be one of {SYNTHETIC}, got {self.segmenter!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--tracks", default=None, help="simulated tracks (default: <sim_dir>/tracks.parquet)")
    parser.add_argument("--manifests", default=None, help="pinned bundle (default: <sim_dir>/manifests.json)")
    parser.add_argument("--map", required=True, help="review page to write")
    parser.add_argument("--records", default=None, help="optional per-detection CSV")
    parser.add_argument("--summary", default=None, help="optional JSON metrics")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    params_path = Path(args.params)
    raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    settings = ViewSettings.from_params(raw, "slice_view")
    inputs = SliceInputs.from_params(raw, params_path.parent, args.manifests and Path(args.manifests))
    masks, mosaic = inputs.mask_source(settings), inputs.mosaic(settings)
    tracks_path = Path(args.tracks) if args.tracks else inputs.tracks_path

    page = SliceViewBuilder(settings.image_px, settings.width_statistic, int(raw["causal_model"]["calibration"]["min_width_samples"]))
    for stored in settings.selection.read(tracks_path):
        review = review_slice(stored, inputs.streets, masks(stored), inputs.builder, inputs.manifests, inputs.labels, mosaic,
                              settings.width_statistic)  # fmt: skip
        page.add(review)
        logger.info("track %d slice %d: |Δ| %.1f m, %d candidates, %d detections", stored.track, stored.truth.index,
                    float((review.delta_enu**2).sum() ** 0.5), len(review.evidence.candidates.roads),
                    len(review.records))  # fmt: skip
    if not page.summary.slices:
        raise ValueError(f"no slice of tracks {sorted(settings.tracks)} in {tracks_path} was selected")

    logger.info("wrote %s", save_map(page.build(), args.map))
    if args.records:
        logger.info("wrote %s", write_records(page.summary.records, args.records))
    summary = page.summary.to_dict() | {"segmenter": settings.segmenter, "width_statistic": settings.width_statistic,
                                        "tube_radius_m": inputs.scenario.conops.tube_radius}  # fmt: skip
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("summary: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
