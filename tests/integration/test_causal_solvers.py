"""The go/no-go check of the causal solvers (`docs/phase3_scm_plan.md` §5): stage A, a real San Jose slice against a
brute-force sum, and the script that runs stage B."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import yaml

from csnav.causal_model.config import ROW_STATES
from csnav.causal_model.scm.slice_model import GridSettings
from csnav.causal_model.solvers import make_solver
from tests.causal_model.reference import exact
from tests.helpers import ROOT, load_script
from tests.integration.conftest import run_script

BASE = ROOT / "configs" / "slice_graphs" / "base.yaml"
STEP_M = 2.0


@pytest.fixture(scope="module")
def params(real_project):
    """Simulated flights over the real streets, with masks that make no error."""
    raw = yaml.safe_load((real_project / "params.yaml").read_text(encoding="utf-8"))
    raw["causal_model"]["solve_slices"]["segmenter"] = "oracle"
    raw["causal_model"]["output"]["sim_dir"] = "causal_sim"
    path = real_project / "causal.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        run_script(mp, "simulate_flights", "--params", path, "--output", real_project / "causal_sim/tracks.parquet")
        run_script(mp, "build_sim_manifests", "--params", path, "--output", real_project / "causal_sim/manifests.json")
    return path


@pytest.fixture(scope="module")
def solved(params):
    """The fullest slice, its causal model and solver, and the brute-force answer on the same positions."""
    s = max(load_script("check_causal_solvers").slices(params, "expert"), key=lambda s: sum(s.size.values()))
    assert s.size["csj_ids"] >= 4 and s.size["road_detections"] >= 3
    solver = make_solver("bnlearn", s.mechanisms, s.config, BASE, GridSettings(step_m=STEP_M))
    return s, solver, solver.model(s.evidence), exact(s.evidence, s.mechanisms, s.config, step_m=STEP_M)


def _by_detection(detections, ids) -> dict[frozenset, float]:
    out: dict[frozenset, float] = {}
    for key, p in ids.items():
        shown = frozenset((d, i) for d, i in zip(detections, key, strict=True) if i is not None)
        out[shown] = out.get(shown, 0.0) + p
    return out


def _same_ids(s, solver, model, got, want) -> bool:
    found = s.evidence.observation
    dets = [d.instance_id for d in found.roads if d.has_centerline] + [q.instance_id for q in found.intersections]
    a, b = _by_detection([*sorted(model.roads), *sorted(model.discs)], got), _by_detection(dets, want)
    return max(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in a.keys() | b.keys()) < 0.001


def _names(model) -> list[str]:
    return [*(model.roads[i] for i in sorted(model.roads)), *(model.discs[i] for i in sorted(model.discs))]


def test_check_1_the_right_answer(solved):
    s, solver, model, want = solved
    got = solver.localize(s.evidence)
    assert _same_ids(s, solver, model, got.ids, want.ids)
    for row, p in want.rows.items():
        assert got.rows[row] == pytest.approx(p, abs=0.001)
    assert got.mean == pytest.approx(want.mean, abs=0.01)


def test_check_2_the_grid_is_fine_enough(solved):
    """On the brute-force sum, which check 1 shows to be the same function of the grid."""
    s, _, _, want = solved
    fine = exact(s.evidence, s.mechanisms, s.config, step_m=STEP_M / 2.0, height_step=0.005, skip=1e-3)
    assert max(abs(fine.ids.get(k, 0.0) - want.ids.get(k, 0.0)) for k in fine.ids.keys() | want.ids.keys()) < 0.01


@pytest.mark.parametrize("state", ["clear", "absent"])
def test_check_6_an_intervention(solved, state):
    """Setting a missed CSJ ID to ``state`` from outside."""
    s, solver, model, seen = solved
    row = max(seen.missed, key=lambda r: seen.missed[r].sum())
    want = exact(s.evidence, s.mechanisms, s.config, step_m=STEP_M, do={row: state})
    do = {f"state of {row}": state}
    assert _same_ids(s, solver, model, solver.query(model, _names(model), model.evidence, do), want.ids)
    for other in want.rows.keys() - {row}:
        got = solver.query(model, f"state of {other}", model.evidence, do)
        assert [got[o] for o in ROW_STATES] == pytest.approx(want.rows[other], abs=0.001)


def test_check_7_a_counterfactual(solved):
    """Would the missed CSJ ID have been detected if clear? By hand: its label noise, uniform on [0, 1], was in the top P(none | state)."""
    s, solver, model, seen = solved
    row = max(seen.missed, key=lambda r: seen.missed[r].sum())
    none = np.array([*(s.mechanisms.outcomes[o][2] for o in ROW_STATES[:-1]), 1.0])
    found = seen.missed[row] @ (1.0 - np.minimum(none, none[0]) / none)
    got = solver.counterfactual(model, f"{row} seen", {f"state of {row}": "clear"})
    assert got["whole"] + got["stretch"] == pytest.approx(found, abs=0.001)
    assert 0.0 < found < 1.0 - none[0]  # less than in a fresh frame


def test_stage_b_script(params, tmp_path):
    """The whole run on the fixture. Time and memory depend on the machine, so here only that they are reported."""
    graphs = [BASE, BASE.with_name("no_occlusion.yaml")]
    subprocess.run([sys.executable, ROOT / "scripts/check_causal_solvers.py", "--params", params, "--out-dir", tmp_path, "--timeout-s", "30",
                    "--memory-gb", "4", "--graphs", *graphs], check=True, timeout=400)  # fmt: skip
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["size"]["csj_ids"] >= 4 and (tmp_path / "slice.pkl").stat().st_size > 0
    solved = next(r for r in report["runs"] if (r["solver"], r["graph"]) == ("bnlearn", "base"))
    assert solved["seconds"] > 0.0 and solved["peak_gb"] > 0.0 and solved["probability"] > 0.5
    assert report["checks"]["bnlearn"]["5 change from the first graph"]["no_occlusion"] > 0.0
    assert {r["solver"] for r in report["runs"]} == {"bnlearn", "chirho", "multi_hypothesis"}
