"""The dependency rules of docs/INTEGRATION_PLAN.md §6, checked on every import in the package."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "csnav"

#: A package may import its own level and below. ``sim`` may use the runtime path, ``viz`` anything.
LEVEL = {"geometry": 0, "data": 1, "trajectory": 1, "segmentation": 2, "occlusion_labels": 3, "scene_graph": 3, "causal_model": 4,
         "sim": 5, "baseline_slam": 5, "eval": 5, "viz": 6}  # fmt: skip
RUNTIME = {"scene_graph", "causal_model"}
#: Modules that know the truth, or query streets live: never on the runtime path.
OFFLINE_ONLY = ("csnav.sim", "csnav.occlusion_labels", "csnav.segmentation.reference", "csnav.segmentation.feature_errors",
                "csnav.data.arcgis.streets", "csnav.data.ground_truth.rasterize")  # fmt: skip


def _imports():
    """``(file, line, importing package, imported module)`` for every csnav import, function-level ones included."""
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE)
        if len(relative.parts) < 2:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:  # relative: resolve against this file's package
                    parents = ("csnav", *relative.parts[:-1])
                    base = ".".join([*parents[: len(parents) - node.level + 1], *([base] if base else [])])
                names = [base, *(f"{base}.{a.name}" for a in node.names)]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            for name in names:
                if name.startswith("csnav."):
                    yield f"{relative}:{node.lineno}", relative.parts[0], name


def test_dependencies_point_one_way():
    seen = list(_imports())
    assert len(seen) > 100
    bad = [(where, name) for where, package, name in seen if LEVEL[name.split(".")[1]] > LEVEL[package]]
    assert not bad


def test_runtime_path_never_sees_the_truth():
    bad = [(where, name) for where, package, name in _imports() if package in RUNTIME
           and any(name == m or name.startswith(m + ".") for m in OFFLINE_ONLY)]  # fmt: skip
    assert not bad
