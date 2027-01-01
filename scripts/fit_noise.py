#!/usr/bin/env python3
"""Turn ``measure_noise``'s tables into the ``measured`` noise set (stage ``fit_noise``, no GPU).

Writes ``{"scale", "values", "measurements"}``: ``values`` is what
``causal_model.noise_sets`` in ``params.yaml`` points at, ``measurements`` how
many observations each value rests on. See `csnav.causal_model.noise_fit`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.causal_model.config import Mechanisms, SolverConfig
from csnav.causal_model.noise_fit import fit_noise


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):  # probabilities: must still sum to 1
        head = [round(v, 4) for v in value[:-1]]
        return [*head, round(1.0 - sum(head), 4)]
    return float(f"{value:.4g}")


def _lines(path: Path):
    with path.open(newline="", encoding="utf-8") as fh:
        yield from csv.DictReader(fh)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--tables", type=Path, required=True, help="measure_noise's output directory")
    parser.add_argument("--output", type=Path, required=True, help="JSON to write")
    args = parser.parse_args(argv)
    cm = yaml.safe_load(Path(args.params).read_text(encoding="utf-8"))["causal_model"]
    scale = json.loads((args.tables / "noise_summary.json").read_text(encoding="utf-8"))["scale"]
    area = sum(float(w["area_m2"]) for w in _lines(args.tables / "windows.csv"))
    values, counts = fit_noise(
        *(_lines(args.tables / f"{name}.csv") for name in ("roads", "rows", "junctions")), area,
        SolverConfig.from_dict(cm["solver"]).clean, Mechanisms.from_dict(cm["mechanisms"]).whole_coverage,
    )  # fmt: skip
    out = {"scale": scale, "values": _rounded(values), "measurements": counts}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["values"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
