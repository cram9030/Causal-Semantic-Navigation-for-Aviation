#!/usr/bin/env python3
"""Sample simulated flights for fitting and testing the slice SCM (Phase 3 plan §7.1).

Reads the scenario named by ``causal_model.sim.scenario`` and the wander /
track settings in ``causal_model.sim``, samples ``n_tracks`` true tracks of
the scenario's primary trajectory (seed ``seed + k`` for track ``k``), and
streams them to ``--output`` (Parquet, one row per slice; see
`csnav.sim.track_io.COLUMNS`). Each row holds the true state and attitude
and N1's prediction from the previous slice's true state; frames are
rendered from these rows downstream, never stored here.

The tube radius and vertical containment that parameterise N1 come from the
scenario's CONOPS block (``tube_radius_m`` may be overridden in
``causal_model.sim``, as ``manifest.tube_radius_m`` does for manifests) -
never a constant.

Example::

    uv run python scripts/simulate_flights.py --params params.yaml --output data/phase3/sim/tracks.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.sim.track_io import TrackWriter  # noqa: E402
from csnav.sim.tracks import WanderConfig, sample_track  # noqa: E402
from csnav.trajectory.config import load_scenario  # noqa: E402

logger = logging.getLogger("simulate_flights")

SIM_KEYS = {"scenario", "seed", "n_tracks", "dt_s", "tube_radius_m", "ground_height_m", "wander"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", default=None, help="optional JSON summary path")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    params_path = Path(args.params)
    raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    sim = dict(raw["causal_model"]["sim"])
    unknown = set(sim) - SIM_KEYS
    if unknown:
        raise ValueError(f"unknown causal_model.sim keys: {sorted(unknown)}")
    scenario = load_scenario(params_path.parent / sim["scenario"])
    if sim.get("tube_radius_m") is not None:
        scenario = scenario.with_tube_radius(float(sim["tube_radius_m"]))
    conops = scenario.conops
    if conops.vertical_containment is None:
        raise ValueError(f"scenario {scenario.id!r} needs conops.vertical_containment_m for N1's prior")
    wander = WanderConfig.from_dict(sim.get("wander"))
    traj = scenario.trajectory_set.primary
    seed = int(sim["seed"])

    with TrackWriter(args.output) as writer:
        for k in range(int(sim["n_tracks"])):
            slices = sample_track(
                traj, float(sim["dt_s"]), wander, conops.tube_radius, conops.vertical_containment, seed + k
            )
            n = writer.write_track(k, slices)
            logger.info("track %d: %d slices", k, n)
        rows = writer.rows

    if args.summary:
        summary = {
            "scenario": scenario.id,
            "trajectory": traj.id,
            "tube_radius_m": conops.tube_radius,
            "vertical_containment_m": conops.vertical_containment,
            "tracks": int(sim["n_tracks"]),
            "slices": rows,
            "dt_s": float(sim["dt_s"]),
        }
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("wrote %d slices to %s", rows, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
