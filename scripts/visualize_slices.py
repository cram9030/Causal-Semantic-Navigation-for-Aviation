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
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.data.arcgis.streets import segments_from_geojson
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.data.lidar import DemRaster
from csnav.data.street_topology import StreetRules
from csnav.geometry.vertical import (
    Navd88ToWgs84,
    OrthometricGround,
    VerticalDatumConfig,
)
from csnav.scene_graph.slice_builder import SliceBuilder
from csnav.segmentation.features import FeatureConfig
from csnav.sim.frames import StreetIndex, TileMosaic
from csnav.sim.segmenters import NoisyOracleSource, OracleSource
from csnav.sim.track_io import read_tracks
from csnav.trajectory.config import load_scenario
from csnav.trajectory.manifest import ManifestBundle
from csnav.viz.slice_view import (
    SliceViewBuilder,
    review_slice,
    write_records,
)

logger = logging.getLogger("visualize_slices")

VIEW_KEYS = {"tracks", "every_n_slices", "max_slices", "segmenter", "seed", "imagery_dir", "image_px",
             "width_statistic"}  # fmt: skip


def _segmenter(view: dict[str, Any], raw: dict[str, Any], root: Path):
    name = view.get("segmenter", "oracle")
    if name == "oracle":
        return OracleSource()
    if name == "noisy_oracle":
        from csnav.segmentation.noise_priors import NoisePriors

        priors = NoisePriors.load(root / raw["segmentation"]["output"]["priors"])
        return NoisyOracleSource.from_noise_priors(priors, seed=int(view.get("seed", 0)))
    raise ValueError(f"unknown causal_model.slice_view.segmenter {name!r} (oracle or noisy_oracle)")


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
    root = params_path.parent
    raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    cm = raw["causal_model"]
    view = dict(cm.get("slice_view") or {})
    unknown = set(view) - VIEW_KEYS
    if unknown:
        raise ValueError(f"unknown causal_model.slice_view keys: {sorted(unknown)}")
    sim = cm["sim"]
    scenario = load_scenario(root / sim["scenario"])
    if sim.get("tube_radius_m") is not None:
        scenario = scenario.with_tube_radius(float(sim["tube_radius_m"]))
    sim_dir = root / cm["output"]["sim_dir"]
    tracks_path = Path(args.tracks) if args.tracks else sim_dir / "tracks.parquet"
    bundle = ManifestBundle.load(Path(args.manifests) if args.manifests else sim_dir / "manifests.json")

    converter = Navd88ToWgs84(VerticalDatumConfig.from_dict(raw.get("vertical_datum")))
    ground = OrthometricGround(DemRaster.open(root / raw["lidar"]["output"]).orthometric_height_m, converter)
    builder = SliceBuilder(
        scenario.conops, ground, FeatureConfig.from_dict(cm.get("features")), StreetRules.from_params(raw["ground_truth"])
    )
    streets = StreetIndex(segments_from_geojson(json.loads((root / raw["streets"]["output"]).read_text(encoding="utf-8"))))
    segmenter = _segmenter(view, raw, root)
    mosaic = None
    imagery = view.get("imagery_dir")
    if imagery and (root / imagery).is_dir() and scenario.conops.tile_level is not None:
        mosaic = TileMosaic(root / imagery, scenario.conops.tile_level)
    elif imagery:
        logger.warning("no imagery at %s (or no conops.tile_level): frame panels show the mask only", imagery)

    statistic = view.get("width_statistic", "p75")
    min_samples = int(cm.get("calibration", {}).get("min_width_samples", 5))
    page = SliceViewBuilder(int(view.get("image_px", 640)), statistic, min_samples)
    tracks = {int(t) for t in view.get("tracks", [0])}
    every = max(1, int(view.get("every_n_slices", 10)))
    limit = int(view.get("max_slices", 30))
    gt_builder = GroundTruthBuilder(**StreetRules.from_params(raw["ground_truth"]).builder_kwargs())
    for stored in read_tracks(tracks_path):
        if page.summary.slices >= limit:
            break
        if stored.track not in tracks or stored.truth.index % every:
            continue
        review = review_slice(stored, streets, segmenter, builder, bundle, gt_builder, mosaic, statistic)
        page.add(review)
        logger.info("track %d slice %d: |Δ| %.1f m, %d candidates, %d detections", stored.track, stored.truth.index,
                    float((review.delta_enu**2).sum() ** 0.5), len(review.evidence.candidates.roads),
                    len(review.records))  # fmt: skip
    if not page.summary.slices:
        raise ValueError(f"no slice of tracks {sorted(tracks)} in {tracks_path} was selected")

    from csnav.viz.map_view import save_map

    logger.info("wrote %s", save_map(page.build(), args.map))
    if args.records:
        logger.info("wrote %s", write_records(page.summary.records, args.records))
    summary = page.summary.to_dict() | {"segmenter": segmenter.name, "width_statistic": statistic,
                                        "tube_radius_m": scenario.conops.tube_radius}  # fmt: skip
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("summary: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
