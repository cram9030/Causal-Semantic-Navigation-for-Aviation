"""`scripts/toy_causal_models.py` answers what it says it does, on a coarse grid."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "toy_causal_models.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("toy_causal_models", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_it_asks_the_questions(script, capsys):
    script.main(["--parts", "questions", "recovery", "--step-m", "5", "--worlds", "3"])
    out = capsys.readouterr().out
    gone = next(line for line in out.splitlines() if line.startswith("CSJ ID X not there"))
    assert gone.split()[-2] == "0.00"  # X is never found when it is not there
    assert "Had it been clear" in out and out.count("localized by multi_hypothesis") == 1
    assert sum(line.startswith("estimate 50 m off") for line in out.splitlines()) == 2


def test_it_shows_the_uncertainty_of_every_landmark(script, capsys):
    script.main(["--parts", "landmarks", "--step-m", "4"])
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines() if line[:3].strip() in {"A1", "A2", "A3", "X", "O"}}
    assert set(rows) == {"A1", "A2", "A3", "X", "O"}
    assert float(rows["A1"][2]) > 0.9 > float(rows["A2"][2])
    assert float(rows["A1"][-1]) < float(rows["A2"][-1])  # a road that was seen is located better than one that was not


def test_it_compares_solvers_and_graphs(script, capsys):
    script.main(["--parts", "solvers", "graphs", "--solvers", "multi_hypothesis", "bnlearn", "--graphs", "base", "no_street", "--step-m", "4"])
    lines = capsys.readouterr().out.splitlines()
    assert sum("A1 X #0 #2" in line and line.startswith(("multi", "bnlearn")) for line in lines) == 2
    edges = {line.split()[0]: int(line.split()[2]) for line in lines if line.startswith(("base", "no_street"))}
    assert edges["no_street"] < edges["base"]
