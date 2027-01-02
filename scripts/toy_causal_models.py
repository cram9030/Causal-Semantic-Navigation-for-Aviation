"""Ask a small made-up slice causal questions, and compare the solvers and graphs on it.

The slice (`csnav.sim.toy_slice`): A1, A2 and A3 are look-alike streets 30 m
apart, X crosses them, and O is a road that was only seen in pieces. The
aircraft is really 8 m east and 5 m south of its prediction. Needs no data.

Five parts (``--parts``):

* ``solvers``: where am I? Every solver answers, and should agree.
* ``landmarks``: how uncertain is each CSJ ID: does it exist, was it found, and where is it really?
* ``graphs``: the same under each graph file. Shows what a connection is worth.
* ``questions``: what would the camera show if the last estimate was 50 m off, or if CSJ ID X is
  gone or covered; and what would have happened in this slice had CSJ ID O been clear.
* ``recovery``: worlds are drawn from the causal model under each of those changes, and
  ``--recover-with`` localizes in them. Answers whether the aircraft would get its position back.

Only causal solvers can do the other four; ``multi_hypothesis`` can only localize.

    uv run python scripts/toy_causal_models.py
    uv run python scripts/toy_causal_models.py --parts graphs --graphs base no_street --causal bnlearn
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Hashable, Mapping
from pathlib import Path

import numpy as np

from csnav.causal_model.config import ROW_STATES, Mechanisms, SolverConfig
from csnav.causal_model.scm.engines import ENGINES
from csnav.causal_model.scm.slice_model import GridSettings
from csnav.causal_model.solvers import MULTI_HYPOTHESIS, SOLVERS, make_solver
from csnav.sim.toy_slice import ROWS, SHARED, TRUE_DELTA, rendered_evidence, toy_evidence

GRAPHS = Path(__file__).resolve().parent.parent / "configs" / "slice_graphs"
PARTS = ("solvers", "landmarks", "graphs", "questions", "recovery")
OFF_M = 50.0


def _solver(name: str, graph: str, step_m: float):
    path = None if name == MULTI_HYPOTHESIS else GRAPHS / f"{graph}.yaml"
    return make_solver(name, Mechanisms(), SolverConfig(), path, GridSettings(step_m=step_m))


def _ids(key: tuple[Hashable, ...]) -> str:
    return " ".join("-" if k is None else "+".join(k) if isinstance(k, tuple) else f"#{k}" for k in key)


def compare_solvers(names: list[str], step_m: float) -> None:
    """Prints what every solver says about the slice."""
    print("\n== Where am I? The same slice, every solver ==")
    print("IDs are the CSJ IDs of road detections 1 and 2, then the intersections of disc 11 and 12. '-' is no match.")
    print(f"The truth is A1 X #0 #2, at ({TRUE_DELTA[0]:+.1f}, {TRUE_DELTA[1]:+.1f}) m.")
    print(f"{'solver':18}{'best IDs':16}{'P':>8}{'east m':>9}{'north m':>9}{'P(O partly covered)':>22}{'seconds':>9}")
    for name in names:
        start = time.perf_counter()
        a = _solver(name, "base", step_m).localize(toy_evidence(junctions=True, street_of=SHARED))
        best, p = next(iter(a.ids.items()))
        partly = a.rows["O"][ROW_STATES.index("partial")]
        print(f"{name:18}{_ids(best):16}{p:8.4f}{a.mean[0]:9.2f}{a.mean[1]:9.2f}{partly:22.4f}{time.perf_counter() - start:9.1f}")


def landmarks(name: str, graph: str, step_m: float) -> None:
    """Prints the uncertainty of every landmark: what the position's uncertainty is to be built from (N5)."""
    solver = _solver(name, graph, step_m)
    m = solver.model(toy_evidence(junctions=True, street_of=SHARED))
    print(f"\n== How uncertain is each CSJ ID? by {name} ==")
    print("Map error: how far the road is from its mapped centerline, mean and standard deviation.")
    print(f"{'CSJ ID':8}{'P(not there)':>14}{'P(shown by a road detection)':>30}{'map error m':>18}")
    roads = {i: solver.query(m, v, m.evidence) for i, v in m.roads.items()}
    for row in ROWS:
        absent = solver.query(m, f"state of {row}", m.evidence)["absent"] if f"state of {row}" in m.model.nodes else float("nan")
        shown = sum(p for answer in roads.values() for rows, p in answer.items() if rows and row in rows)
        text = "not in the graph"
        if f"map error of {row}" in m.model.nodes:
            error = solver.query(m, f"map error of {row}", m.evidence)
            at, p = np.array(list(error)), np.array(list(error.values()))
            text = f"{p @ at:+.2f} +- {np.sqrt(p @ (at - p @ at) ** 2):.2f}"
        print(f"{row:8}{absent:14.4f}{shown:30.3f}{text:>18}")


def compare_graphs(name: str, graphs: list[str], step_m: float) -> None:
    """Prints the answer under each graph, and how dense the graph is. Without pieces or intersections the IDs are in doubt."""
    print(f"\n== What is a connection worth? by {name} ==")
    print("Nodes and edges are without the noise inputs, one per variable that chance has a part in.")
    print("Hard: no pieces and no intersections were seen. Full: both were.")
    print(f"{'graph':18}{'nodes':>6}{'edges':>6}{'table cells':>13}{'P(A1), hard':>13}{'P(A1), full':>13}{'P(O partly covered), hard':>27}{'seconds':>9}")
    for graph in graphs:
        start = time.perf_counter()
        solver = _solver(name, graph, step_m)
        m = solver.model(toy_evidence(pieces=False, street_of=SHARED))
        shown = solver.query(m, m.roads[1], m.evidence)[("A1",)]
        state = solver.query(m, "state of O", m.evidence)["partial"] if "state of O" in m.model.nodes else float("nan")
        variables = m.model.nodes.values()
        full = solver.model(toy_evidence(junctions=True, street_of=SHARED))
        easy = solver.query(full, full.roads[1], full.evidence)[("A1",)]
        print(f"{graph:18}{len(variables):6}{sum(len(n.parents) for n in variables):6}{m.model.cells:13,}{shown:13.3f}{easy:13.3f}{state:27.3f}{time.perf_counter() - start:9.1f}")


def changes(m) -> dict[str, dict[str, Hashable]]:
    """The worlds the questions are about, as ``do(...)``. ``m`` is the toy's `SliceModel`."""
    here = {"position": m.position(0.0, 0.0)}
    return {
        "as predicted": here,
        f"estimate {OFF_M:.0f} m off (true position east)": {"position": m.position(OFF_M, 0.0)},
        "CSJ ID X not there": here | {"state of X": "absent"},
        "CSJ ID X totally covered": here | {"state of X": "hidden"},
    }


def ask(name: str, graph: str, step_m: float) -> None:
    """Prints what the camera would show under each change, and a counterfactual of the slice."""
    solver = _solver(name, graph, step_m)
    m = solver.model(toy_evidence(pieces=False, street_of=SHARED))
    print(f"\n== What if? P(the network finds the road in the frame), before the frame, by {name} ==")
    print(f"{'do(...)':42}" + "".join(f"{r:>7}" for r in ROWS))
    for what, do in changes(m).items():
        found = [1.0 - solver.query(m, f"{r} seen", do=do)["none"] for r in ROWS]
        print(f"{what:42}" + "".join(f"{p:7.2f}" for p in found))
    full = solver.model(toy_evidence(junctions=True, street_of=SHARED))
    would = solver.counterfactual(full, "O seen", do={"state of O": "clear"})
    fresh = solver.query(full, "O seen", do={"state of O": "clear", "position": full.position(*TRUE_DELTA)})
    print("\nIn this slice CSJ ID O was found only in pieces. Had it been clear, it would have been found with probability "
          f"{1.0 - would['none']:.3f}.\nFor a clear road in another frame taken there it is {1.0 - fresh['none']:.3f}: "
          "the counterfactual also knows what the network's noise was this time.")  # fmt: skip


def recover(name: str, graph: str, with_solver: str, step_m: float, worlds: int, seed: int) -> None:
    """Prints how well ``with_solver`` localizes in ``worlds`` frames drawn from the causal model under each change."""
    source, localizer = _solver(name, graph, step_m), _solver(with_solver, graph, step_m)
    m, mechanisms = source.model(toy_evidence(pieces=False, street_of=SHARED)), Mechanisms()
    print(f"\n== Would I get my position back? {worlds} frames drawn under each change, localized by {with_solver} ==")
    print(f"{'do(...)':42}{'median error m':>15}{'90 % m':>8}{'over 10 m':>11}{'mean P(best IDs)':>18}")
    for what, do in changes(m).items():
        rng = np.random.default_rng(seed)
        errors, sure = [], []
        for _ in range(worlds):
            world: Mapping[str, Hashable] = m.model.sample(rng, do)
            delta = np.array(world["position"][:2])
            a = localizer.localize(rendered_evidence(delta, {r: world[f"{r} seen"] for r in ROWS}, rng, mechanisms))
            errors.append(float(np.hypot(*(a.mean[:2] - delta))))
            sure.append(next(iter(a.ids.values())))
        over = np.mean(np.array(errors) > 10.0)
        print(f"{what:42}{np.median(errors):15.1f}{np.quantile(errors, 0.9):8.1f}{over:11.0%}{np.mean(sure):18.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, default=list(SOLVERS), help="compared in the part 'solvers'")
    parser.add_argument("--causal", choices=list(ENGINES), default="bnlearn", help="answers the causal questions")
    parser.add_argument("--graph", default="base", help="a file of configs/slice_graphs/, for the questions")
    parser.add_argument("--graphs", nargs="+", default=sorted(p.stem for p in GRAPHS.glob("*.yaml")), help="compared in the part 'graphs'")
    parser.add_argument("--recover-with", choices=SOLVERS, default=MULTI_HYPOTHESIS, help="localizes in the part 'recovery'")
    parser.add_argument("--worlds", type=int, default=30, help="frames drawn per change in the part 'recovery'")
    parser.add_argument("--step-m", type=float, default=2.0, help="distance between the causal models' positions, meters")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if "solvers" in args.parts:
        compare_solvers(args.solvers, args.step_m)
    if "landmarks" in args.parts:
        landmarks(args.causal, args.graph, args.step_m)
    if "graphs" in args.parts:
        compare_graphs(args.causal, args.graphs, args.step_m)
    if "questions" in args.parts:
        ask(args.causal, args.graph, args.step_m)
    if "recovery" in args.parts:
        recover(args.causal, args.graph, args.recover_with, args.step_m, args.worlds, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
