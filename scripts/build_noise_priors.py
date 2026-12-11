#!/usr/bin/env python3
"""Turn evaluation confusion counts into the exogenous noise priors Phase 3 consumes.

Phase 2, step 2's deliverable (``docs/INTEGRATION_PLAN.md`` §5 "build the
confusion matrix -> exogenous noise priors"; ``docs/phase2_segmentation.md``
"Noise priors"). Reads ``scripts/evaluate_segmentation.py``'s per-block
confusion counts for the configured ``segmentation.priors_from`` family
(``holdout_strict`` by default: hold-out vintages x spatial-test blocks -
neither place nor capture seen by training) and writes one
`csnav.segmentation.noise_priors.NoisePriors` JSON:

* strata ``<family>/pooled`` (the default the SCM uses) and
  ``<family>/<vintage>`` per hold-out vintage, plus their edge-tolerant
  counterparts prefixed ``edge:``;
* Beta / Dirichlet / Gamma posteriors with their counts, per thing class;
* spatial block-bootstrap intervals (``segmentation.bootstrap``);
* provenance: checkpoint, hold-out and training vintages, streets snapshot
  per vintage, scale stratum - and the caveats that travel with the numbers.

Example::

    uv run python scripts/build_noise_priors.py --params params.yaml \\
        --confusion-dir out/segmentation/eval/confusion \\
        --checkpoint models/mask2former/best.pt \\
        --output data/segmentation/noise_priors.json
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.segmentation.config import load_params  # noqa: E402
from csnav.segmentation.confusion_matrix import ConfusionMatrix  # noqa: E402
from csnav.segmentation.noise_priors import THING_NAMES, ClassNoisePrior, NoisePriors  # noqa: E402

logger = logging.getLogger("build_noise_priors")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--confusion-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="recorded (by hash) in provenance")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    params = load_params(args.params)
    family = params.priors_from
    wanted = [f"{family}/pooled"] + [f"{family}/{v}" for v in params.plan.holdout]

    strata: dict[str, dict[str, ClassNoisePrior]] = {}
    ci: dict[str, dict] = {}
    for variant, prefix in (("strict", ""), ("edge", "edge:")):
        for stratum in wanted:
            path = args.confusion_dir / f"{variant}__{stratum.replace('/', '__')}.json"
            if not path.exists():
                if variant == "strict":
                    raise SystemExit(f"missing confusion counts for {stratum!r} at {path} - run evaluate_segmentation first")
                continue
            cm = ConfusionMatrix.load(path)
            name = prefix + stratum
            strata[name] = {c: cm.noise_prior(c) for c in THING_NAMES}
            ci[name] = cm.bootstrap(params.bootstrap.n, params.bootstrap.seed, params.bootstrap.ci)
            for c in THING_NAMES:
                p = strata[name][c]
                logger.info("%-34s %-12s n=%5d p_detect=%.3f CI=%s fp/km2=%.1f", name, c, p.detected + p.missed,
                            p.p_detect_mean, ci[name][c]["p_detect"], p.fp_rate_mean)

    provenance = {
        "priors_from": family,
        "train_vintages": [{"key": k, "year": params.vintages[k].year} for k in params.plan.train],
        "holdout_vintages": [
            {"key": k, "year": params.vintages[k].year, "streets_source": params.vintages[k].streets_source}
            for k in params.plan.holdout
        ],
        "eval_config": asdict(params.eval),
        "bootstrap": asdict(params.bootstrap),
        "model": asdict(params.model),
    }
    if args.checkpoint is not None and args.checkpoint.exists():
        provenance["checkpoint"] = {"path": str(args.checkpoint), "sha256": _sha256(args.checkpoint)}

    priors = NoisePriors(
        scale_stratum=params.stratum,
        gsd_m=params.gsd_m,
        default_stratum=f"{family}/pooled",
        strata=strata,
        ci=ci,
        provenance=provenance,
    )
    priors.save(args.output)
    logger.info("wrote %s (%d strata)", args.output, len(strata))


if __name__ == "__main__":
    main()
