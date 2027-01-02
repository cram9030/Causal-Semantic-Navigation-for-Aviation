"""Draws the causal graph files as one page: pick a graph, and see how it differs from another.

It needs no data. Every file is read the way the solver reads it, and tried on the made-up slice of
`csnav.sim.toy_slice`, so the page also says if the solver refuses a graph.

    uv run python scripts/preview_graphs.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from csnav.causal_model.config import Mechanisms, SolverConfig
from csnav.causal_model.scm.model import GraphSpec
from csnav.causal_model.scm.slice_model import GridSettings, slice_model
from csnav.sim.toy_slice import SHARED, toy_evidence
from csnav.viz.graph_preview import build_page

ROOT = Path(__file__).resolve().parent.parent


def refusal(path: Path) -> str | None:
    """Why the solver does not accept this graph, or ``None``. A 20 m grid is enough: only the structure matters."""
    spec = GraphSpec.load(path)
    try:
        slice_model(toy_evidence(junctions=True, street_of=SHARED), Mechanisms(), SolverConfig(), spec, GridSettings(step_m=20.0))
    except ValueError as error:
        return str(error)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graphs", nargs="+", type=Path, help="graph files, the one to compare with first (default: all of configs/slice_graphs, base first)")
    parser.add_argument("--out", type=Path, default=ROOT / "out/phase3/graphs.html")
    args = parser.parse_args(argv)
    paths = args.graphs or sorted((ROOT / "configs/slice_graphs").glob("*.yaml"), key=lambda p: (p.stem != "base", p.stem))
    refused = {p.stem: why for p in paths if (why := refusal(p))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_page(paths, refused), encoding="utf-8")
    for name, why in refused.items():
        print(f"{name}: the solver refuses this graph: {why}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
