#!/usr/bin/env python3
"""Run the segmenter over the hand-labeled windows and save its masks (stage ``predict_labeled_windows``).

The windows of ``annotations/occlusion/`` are hold-out vintages on
spatial-test ground, so the network has seen neither. The masks are saved
because this is the only step that needs a GPU: ``scripts/measure_noise.py``
does every measurement from them.

Output: ``<out-dir>/<vintage>/block_<row>_<col>.npz`` (`csnav.segmentation.window_prediction.WindowMasks`).
Settings are ``causal_model.calibration``'s ``tile_overlap``, ``min_vote`` and
``min_window_coverage``, the same as ``calibrate_features`` uses. One window is in memory at a time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.data.imagery import read_tile  # noqa: E402
from csnav.occlusion_labels.project import LabelingProject, NotReadyError  # noqa: E402
from csnav.segmentation.config import load_params  # noqa: E402
from csnav.segmentation.feature_calibration import CalibrationConfig  # noqa: E402
from csnav.segmentation.window_prediction import predict_window  # noqa: E402
from csnav.segmentation.windows import stitch_tiles  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--checkpoint", required=True, help="Mask2Former checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    raw = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    cal, thresholds = CalibrationConfig.from_dict(raw["causal_model"]["calibration"]), load_params(args.params).eval
    try:
        project = LabelingProject.load(args.params)
        windows = [window for window, _ in project.finished()]  # small records, no pixels; fails before the GPU starts
    except NotReadyError as exc:
        raise SystemExit(str(exc)) from exc
    if not windows:
        raise SystemExit("no finished occlusion label to predict for")

    from csnav.segmentation.model import Mask2FormerModel  # torch: imported only once there is work

    model, _ = Mask2FormerModel.load(args.checkpoint)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    skipped = 0
    for window in tqdm(windows, unit="window"):
        site = project.windows[window.block].site
        tiles = [read_tile(p) for p in project.imagery[window.vintage].window(site).paths]
        grid, image, covered = stitch_tiles(window.bounds, tiles)
        if covered.mean() < cal.min_window_coverage:
            skipped += 1
            continue
        path = args.out_dir / f"{window.key}.npz"
        path.parent.mkdir(exist_ok=True)
        predict_window(model, grid, image, covered, tiles, thresholds, cal.tile_overlap, cal.min_vote).save(path)
    print(f"predicted {len(windows) - skipped} windows; {skipped} skipped for missing imagery")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
