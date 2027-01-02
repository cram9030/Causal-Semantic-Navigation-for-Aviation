#!/usr/bin/env python3
"""Stage B of the go/no-go check of the causal solvers, on the fullest slice of the dev flight (`docs/phase3_scm_plan.md` §5).

It picks the slice of ``causal_model.solve_slices`` with the most CSJ IDs, intersections and detections, as the
trained network's masks show it and from the simulator's stored prediction, and saves it. Then each causal solver
solves it under every graph of ``--graphs``, each in a process of its own, so that its peak memory can be measured.
Every run is left to finish, however long it takes, unless ``--timeout-s`` is given. A run may use 80 % of the
machine's memory, so that one that does not fit fails by itself. It checks:

* check 2: halving the position and height steps moves no identity probability by more than 0.01. Done with the
  faster library only, since the grid is the model's. If both halved at once do not fit, each is halved in turn,
* checks 3 and 4: peak memory and time (loading the library is not counted). Measured, not judged,
* check 5: the libraries agree within 0.001 under every graph, and which graphs change the answer.

Checks 1, 6 and 7 need a brute-force sum, which is only possible on stage A's smaller slices
(``tests/integration/test_causal_solvers.py``). A solver that fails a check is a result, not an error: the script
writes it down and goes on.

It writes ``slice.pkl`` (the slice, to solve it again elsewhere) and ``report.json`` to ``--out-dir``. The report is
written again after every run, so that stopping the script keeps what was done (``runs``).

Example::

    uv run python scripts/check_causal_solvers.py --params params.yaml --out-dir out/phase3/causal_check
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import pickle
import resource
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.causal_model.config import Mechanisms, SolverConfig, load_noise_sets
from csnav.causal_model.scm.engines import ENGINES
from csnav.causal_model.scm.slice_model import GridSettings
from csnav.causal_model.solvers import MULTI_HYPOTHESIS, Localization, make_solver
from csnav.scene_graph.slice_builder import SliceEvidence
from csnav.sim.rendering import render_slice
from csnav.sim.slice_inputs import SliceInputs, SliceSettings

logger = logging.getLogger("check_causal_solvers")

#: The approved pass limits of checks 2 and 5 (`docs/phase3_scm_plan.md` §5).
MAX_GRID_CHANGE, MAX_DISAGREEMENT = 0.01, 0.001
COARSE = GridSettings()
FINE = {
    "both halved": GridSettings(COARSE.step_m / 2.0, COARSE.height_step / 2.0),
    "position halved": GridSettings(COARSE.step_m / 2.0, COARSE.height_step),
    "height halved": GridSettings(COARSE.step_m, COARSE.height_step / 2.0),
}


@dataclass(frozen=True)
class SavedSlice:
    """One slice as the solvers receive it, and the settings to solve it with."""

    track: int
    index: int
    evidence: SliceEvidence
    mechanisms: Mechanisms
    config: SolverConfig

    @property
    def size(self) -> dict[str, int]:
        seen, known = self.evidence.observation, self.evidence.candidates
        return {"csj_ids": len(known.roads), "intersections": len(known.intersections),
                "road_detections": len(seen.roads), "intersection_detections": len(seen.intersections)}  # fmt: skip


def slices(params_path: Path, noise: str) -> Iterator[SavedSlice]:
    """The selected slices, one at a time, each on its own."""
    raw: dict[str, Any] = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    cm, inputs = raw["causal_model"], SliceInputs.from_params(raw, params_path.parent)
    block = {k: v for k, v in cm["solve_slices"].items() if k in SliceSettings.__dataclass_fields__}
    settings = SliceSettings.from_params({"causal_model": {"solve_slices": block}}, "solve_slices")
    config, mechanisms = SolverConfig.from_dict(cm["solver"]), load_noise_sets(cm, params_path.parent)[noise]
    masks = inputs.mask_source(settings)
    for stored in settings.selection.read(inputs.tracks_path):
        seen = render_slice(stored, inputs.streets, masks(stored), inputs.builder.camera, inputs.labels)
        manifest = inputs.builder.manifest_for(inputs.manifests, stored.truth.prediction)
        evidence = inputs.builder.build(stored.truth.prediction, stored.truth.attitude, manifest, seen.segmentation)
        yield SavedSlice(stored.track, stored.truth.index, evidence, mechanisms, config)


def _solve(pipe: Any, path: str, solver: str, graph: str | None, grid: GridSettings) -> None:
    """In a process of its own: sends ``{"seconds", "peak_gb", "answer"}`` or ``{"error"}``."""
    try:
        if solver != MULTI_HYPOTHESIS:
            __import__({"bnlearn": "bnlearn", "chirho": "chirho.counterfactual.handlers"}[solver])
        with open(path, "rb") as f:
            s = SavedSlice(**pickle.load(f))
        start = time.perf_counter()
        answer = make_solver(solver, s.mechanisms, s.config, graph, grid).localize(s.evidence)
        seconds = time.perf_counter() - start
        pipe.send({"seconds": seconds, "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "answer": answer})
    except Exception as e:  # a library's own out-of-memory error, or a slice the model cannot take: reported, not hidden
        pipe.send({"error": f"{type(e).__name__}: {str(e)[:300]}"})


def _record(report: Path, result: dict[str, Any]) -> None:
    """Adds one finished run to the report."""
    so_far = json.loads(report.read_text(encoding="utf-8"))
    so_far["runs"].append(result)
    report.write_text(json.dumps(so_far, indent=2), encoding="utf-8")


def _used_gb(pid: int) -> float:
    """Memory process ``pid`` holds now (GB), 0 if it has ended. Not what it has reserved, which grows with the number of CPU threads."""
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return 0.0


def run(path: Path, solver: str, graph: str | None, grid: GridSettings, limit_gb: float, limit_s: float | None) -> dict[str, Any]:
    """One solver on the saved slice, stopped after ``limit_s`` seconds if given."""
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_solve, args=(send, str(path), solver, graph, grid))
    process.start()
    send.close()
    start = time.perf_counter()
    try:
        while not receive.poll(0.1):
            if _used_gb(process.pid) > limit_gb:
                out = {"error": f"needs more than {limit_gb:.3g} GB"}
                break
            if limit_s is not None and time.perf_counter() - start > limit_s:
                out = {"error": f"stopped after {limit_s:g} s"}
                break
        else:
            out = receive.recv()
    except EOFError:
        out = {"error": "the process was killed, probably for lack of memory"}
    if process.is_alive() and "error" in out:
        process.kill()
    process.join()
    _record(path.with_name("report.json"), {"solver": solver, "graph": Path(graph).stem if graph else None, "step_m": grid.step_m,
                                            "height_step": grid.height_step, **_written(out)})  # fmt: skip
    logger.info("%s, %s, %g m: %s", solver, Path(graph).stem if graph else "no graph", grid.step_m,
                out.get("error") or f"{out['seconds']:.1f} s, {out['peak_gb']:.1f} GB")  # fmt: skip
    return out


def largest_change(a: Localization, b: Localization, states: bool = True) -> float:
    """The largest difference between two answers in the probability of any set of IDs or, with ``states``, state of a CSJ ID."""
    def by_detection(x: Localization) -> dict[frozenset, float]:
        out: dict[frozenset, float] = {}
        for key, p in x.ids.items():  # the solvers do not list the same detections: some can only be unmatched
            shown = frozenset((d, i) for d, i in zip(x.detections, key, strict=True) if i is not None)
            out[shown] = out.get(shown, 0.0) + p
        return out

    p, q = by_detection(a), by_detection(b)
    rows = [float(np.abs(a.rows[r] - b.rows[r]).max()) for r in a.rows if states and r in b.rows]
    return max([abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in p.keys() | q.keys()] + rows)


def _written(result: dict[str, Any]) -> dict[str, Any]:
    if "error" in result:
        return result
    a: Localization = result["answer"]
    return {
        "seconds": round(result["seconds"], 2), "peak_gb": round(result["peak_gb"], 2), "detections": list(a.detections),
        "best_ids": [list(i) if isinstance(i, tuple) else i for i in next(iter(a.ids))], "probability": next(iter(a.ids.values())),
        "position_error_estimate": a.mean.tolist(), "states": {r: p.tolist() for r, p in a.rows.items()},
    }  # fmt: skip


def fine_enough(path: Path, solver: str, graph: Path, answers: dict, limit_gb: float, limit_s: float | None) -> dict[str, Any]:
    """Check 2 with ``solver``: how far the identity probabilities move on finer grids."""
    moved: dict[str, Any] = {}
    for name, grid in FINE.items():
        result = run(path, solver, str(graph), grid, limit_gb, limit_s)
        moved[name] = result.get("error") or largest_change(answers[solver][graph.stem]["answer"], result["answer"], states=False)
        if name == "both halved" and "error" not in result:
            break
    numbers = [m for m in moved.values() if not isinstance(m, str)]
    enough = len(moved) == 1 or len(numbers) == len(FINE) - 1
    return {"pass": max(numbers) <= MAX_GRID_CHANGE if numbers and enough else None, "solver": solver, "largest_change": moved}


def check(path: Path, graphs: list[Path], limit_gb: float, limit_s: float | None) -> dict[str, Any]:
    """Runs everything on the saved slice and compares."""
    answers: dict[str, dict[str, dict[str, Any]]] = {}
    for solver in sorted(ENGINES):
        runs = answers[solver] = {}
        for graph in graphs:
            runs[graph.stem] = run(path, solver, str(graph), COARSE, limit_gb, limit_s)
    first, checks = graphs[0].stem, {}
    for solver, runs in answers.items():
        base = runs[first]
        ok = "error" not in base
        checks[solver] = {
            "3 memory": {"peak_gb": base.get("peak_gb"), "error": base.get("error")},
            "4 time": {"seconds": base.get("seconds"), "error": base.get("error")},
            "5 change from the first graph": {g: largest_change(base["answer"], r["answer"]) for g, r in runs.items() if ok and "error" not in r},
        }  # fmt: skip
    both = [g.stem for g in graphs if all("error" not in runs[g.stem] for runs in answers.values())]
    a, b = answers.values()
    apart = {g: largest_change(a[g]["answer"], b[g]["answer"]) for g in both}
    solved = {solver: runs[first]["seconds"] for solver, runs in answers.items() if "error" not in runs[first]}
    fine = fine_enough(path, min(solved, key=solved.get), graphs[0], answers, limit_gb, limit_s) if solved else {"pass": None}
    run(path, MULTI_HYPOTHESIS, None, COARSE, limit_gb, limit_s)
    return {
        "checks": checks,
        "2 fine enough": fine,
        "5 libraries agree": {"pass": max(apart.values()) <= MAX_DISAGREEMENT if apart else None, "largest_difference": apart,
                              "not_compared": [g.stem for g in graphs if g.stem not in apart]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--noise", default="expert", help="noise set of causal_model.noise_sets")
    parser.add_argument("--graphs", nargs="+", type=Path, help="graph files, the one to check first (default: all of configs/slice_graphs, base first)")
    parser.add_argument("--memory-gb", type=float, default=None, help="a run that wants more is stopped (default: 80 %% of the machine's memory)")
    parser.add_argument("--timeout-s", type=float, default=None, help="a run that takes longer is stopped (default: never)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    folder = Path(__file__).resolve().parent.parent / "configs" / "slice_graphs"
    graphs = args.graphs or sorted(folder.glob("*.yaml"), key=lambda g: (g.stem != "base", g.stem))

    fullest = max(slices(Path(args.params), args.noise), key=lambda s: sum(s.size.values()), default=None)
    if fullest is None:
        raise ValueError("causal_model.solve_slices selects no slice")
    logger.info("fullest slice: track %d slice %d, %s", fullest.track, fullest.index, fullest.size)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "slice.pkl"
    path.write_bytes(pickle.dumps(vars(fullest)))  # by name, so that it can be read without this script
    memory_gb = args.memory_gb or 0.8 * os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    about = {"track": fullest.track, "index": fullest.index, "noise": args.noise, "size": fullest.size, "memory_limit_gb": round(memory_gb, 1)}
    target = args.out_dir / "report.json"
    target.write_text(json.dumps({**about, "runs": []}), encoding="utf-8")
    result = check(path, graphs, memory_gb, args.timeout_s)
    report = {**about, **result, "runs": json.loads(target.read_text(encoding="utf-8"))["runs"]}
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for solver, checks in report["checks"].items():
        for name, result in checks.items():
            logger.info("%s, check %s: %s", solver, name, result if "pass" not in result else {True: "PASS", False: "FAIL", None: "NOT DONE"}[result["pass"]])
    for name in ("2 fine enough", "5 libraries agree"):
        result = report[name]
        logger.info("check %s: %s %s", name, {True: "PASS", False: "FAIL", None: "NOT DONE"}[result["pass"]], {k: v for k, v in result.items() if k != "pass"})
    logger.info("wrote %s", args.out_dir / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
