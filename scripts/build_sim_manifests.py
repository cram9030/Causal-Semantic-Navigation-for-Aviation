#!/usr/bin/env python3
"""Pin the landmark manifests for the simulated scenario (Phase 3 plan §6.3, §7).

`build_manifests` pins the downtown scenario's manifests; the simulated
flights (``causal_model.sim``) fly a different scenario, and N2 needs that
scenario's manifests, built at the **same tube radius** the simulated priors
use. This reads the scenario and the ``tube_radius_m`` override exactly as
``scripts/simulate_flights.py`` does, so the two cannot disagree (and
`SliceBuilder.lookup_candidates` refuses a manifest whose radius differs).

Streets come from the archived CSJ pull (``streets.output``), never the live
layer, so the manifest is reproducible. AGL comes from the archived 3DEP DEM
(``lidar.output``, NAVD88) converted to WGS84 ellipsoidal heights per
``vertical_datum``. The run fails if the GEOID18 grid is not installed
(``uv run pyproj sync --file us_noaa_g2018u0``).

Only the candidate routes are built: the simulator flies the primary route,
never a transition (``include_transitions=False``).

Example::

    uv run python scripts/build_sim_manifests.py --params params.yaml --output data/phase3/sim/manifests.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.data.arcgis.streets import segments_from_geojson
from csnav.data.arcgis.tiles import web_mercator_tile_info
from csnav.data.lidar import DemRaster
from csnav.data.street_topology import StreetRules
from csnav.geometry.vertical import (
    Navd88ToWgs84,
    OrthometricGround,
    VerticalDatumConfig,
)
from csnav.trajectory.config import load_scenario
from csnav.trajectory.coverage import agl_from_elevation
from csnav.trajectory.manifest_builder import (
    ManifestBuilder,
    StaticStreetsSource,
)

logger = logging.getLogger("build_sim_manifests")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--output", required=True, help="pinned manifest bundle JSON to write")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    params_path = Path(args.params)
    root = params_path.parent
    raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    sim = raw["causal_model"]["sim"]
    scenario = load_scenario(root / sim["scenario"])
    if sim.get("tube_radius_m") is not None:
        scenario = scenario.with_tube_radius(float(sim["tube_radius_m"]))
    conops = scenario.conops

    streets_path = root / raw["streets"]["output"]
    segments = segments_from_geojson(json.loads(streets_path.read_text(encoding="utf-8")))
    converter = Navd88ToWgs84(VerticalDatumConfig.from_dict(raw.get("vertical_datum")))
    ground = OrthometricGround(DemRaster.open(root / raw["lidar"]["output"]).orthometric_height_m, converter)
    logger.info("%d street segments from %s; AGL from the DEM, NAVD88 -> %s", len(segments), streets_path,
                converter.target_name)  # fmt: skip

    tile_level = conops.tile_level
    builder = ManifestBuilder(
        streets=StaticStreetsSource(segments, source_label=str(streets_path)),
        tile_info=web_mercator_tile_info() if tile_level is not None else None,
        tile_level=tile_level,
        agl_provider=agl_from_elevation(ground),
        street_rules=StreetRules.from_params(raw["ground_truth"]),  # the labels' junction settings
    )
    bundle = builder.build_set(scenario.trajectory_set, conops, include_transitions=False)
    destination = bundle.save(args.output)
    logger.info(
        "wrote %s: scenario %s, r_tube %.1f m, %d windows, %d roads, %d intersections",
        destination, scenario.id, conops.tube_radius, len(bundle.manifests),
        sum(len(m.candidate_roads) for m in bundle.manifests), sum(len(m.intersections) for m in bundle.manifests),
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
