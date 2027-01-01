#!/usr/bin/env python3
"""The trained network's masks for the simulated frames ``solve_slices`` solves.

For every slice ``causal_model.solve_slices`` selects, runs Mask2Former on the
imagery under the camera, at the scale it was trained on, and saves the masks in
camera pixels (`csnav.sim.flight_prediction`). Frames share most of their
ground, so each piece of it is predicted once.

The imagery (``causal_model.solve_slices.imagery_dir``) must be a hold-out
vintage. How crops overlap and vote comes from ``causal_model.calibration``, the
thresholds from ``segmentation.eval``.

Output: ``<out-dir>/track_<n>/slice_<n>.npz`` (`csnav.sim.flight_masks.FrameMasks`).

Example::

    uv run python scripts/predict_flight_masks.py --params params.yaml \\
        --checkpoint models/mask2former/best.pt --out-dir data/phase3/flight_masks
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.segmentation.config import load_params
from csnav.sim.flight_masks import FrameMasks, SliceSelection
from csnav.sim.flight_prediction import GroundSegmenter, holdout_vintage
from csnav.sim.frames import TileMosaic, camera_view
from csnav.trajectory.config import load_scenario

logger = logging.getLogger("predict_flight_masks")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--checkpoint", required=True, help="Mask2Former checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    root, raw, seg = args.params.parent, yaml.safe_load(args.params.read_text(encoding="utf-8")), load_params(args.params)
    cm = raw["causal_model"]
    settings, calibration = cm["solve_slices"], cm["calibration"]
    conops = load_scenario(root / cm["sim"]["scenario"]).conops
    imagery = root / settings["imagery_dir"]
    vintage = holdout_vintage(seg, imagery)
    if not imagery.is_dir():
        raise SystemExit(f"no imagery at {imagery}: fetch {vintage} first (`uv run dvc repro fetch_imagery`)")
    if conops.tile_level != seg.split.canonical_level:
        raise SystemExit(f"the scenario's tile_level is {conops.tile_level}, the network was trained on level {seg.split.canonical_level}")

    from csnav.segmentation.model import Mask2FormerModel  # torch: imported only once there is work

    model, _ = Mask2FormerModel.load(args.checkpoint)
    ground = GroundSegmenter(model, TileMosaic(imagery, conops.tile_level, cache_tiles=512), seg.eval, seg.split,
                             float(calibration["tile_overlap"]), float(calibration["min_vote"]))  # fmt: skip
    frames = 0
    for stored in SliceSelection.from_params(settings).read(root / cm["output"]["sim_dir"] / "tracks.parquet"):
        view = camera_view(conops.camera, stored.truth.state, stored.truth.attitude, stored.ground_height_m)
        masks = ground.segment(view)
        masks.save(FrameMasks.path(args.out_dir, stored), view)
        frames += 1
        logger.info("track %d slice %d: %d instances, %d crops predicted so far, imagery %.0f%%, training ground %.0f%%",
                    stored.track, stored.truth.index, len(masks.scores), ground.predicted, 100 * masks.covered_share,
                    100 * masks.trained_share)  # fmt: skip
    if not frames:
        raise SystemExit("causal_model.solve_slices selects no slice")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
