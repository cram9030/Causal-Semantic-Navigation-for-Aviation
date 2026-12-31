"""Every DVC stage's ``deps:`` names exactly the ``src/`` files its script uses (CLAUDE.md, "Data pipeline").

A stage that misses a file it uses does not rerun when that file changes, so
its outputs go stale silently. A stage that lists a file it does not use, or a
whole directory, reruns for edits that cannot change its outputs, which has
already cost a multi-hundred-GB re-fetch.

**What "uses" means here:** the modules named by the script's ``csnav``
imports, followed through each module's own imports, including imports inside
functions. ``from package import name`` counts the submodule ``package.name``
when it is one, and the package's ``__init__.py`` only when ``name`` is an
attribute of the package itself. The parent packages Python initializes on the
way (``csnav/trajectory/__init__.py`` for ``csnav.trajectory.coverage``) do not
count: they only re-export.
"""

from __future__ import annotations

import ast
import re
import subprocess
from functools import cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

#: Files a stage's script reaches only on a path the stage never takes, with the reason.
OPTIONAL = {
    # Mask2FormerSource is imported lazily, only for `segmenter: mask2former`; these run on oracle masks.
    stage: {
        "src/csnav/segmentation/config.py",
        "src/csnav/segmentation/dataset.py",
        "src/csnav/segmentation/model.py",
        "src/csnav/segmentation/splits.py",
    }
    for stage in ("visualize_slices", "solve_slices")
}


#: Non-Python files under ``src/`` and the module that reads them: a stage using the module depends on them too.
DATA_FILES = {
    "src/csnav/viz/feature_map.py": {"src/csnav/viz/static/occlusion_layer.js"},
    "src/csnav/viz/window_selector.py": {"src/csnav/viz/static/window_selector.js"},
    "src/csnav/viz/slice_inspector.py": {f"src/csnav/viz/static/slice_inspector.{e}" for e in ("html", "css", "js")},
    "src/csnav/viz/occlusion_labeler.py": {"src/csnav/viz/static/occlusion_labeler.css",
                                           "src/csnav/viz/static/occlusion_labeler.js"},  # fmt: skip
}


def _module_file(name: str) -> Path | None:
    path = SRC / Path(*name.split("."))
    if path.with_suffix(".py").is_file():
        return path.with_suffix(".py")
    if (path / "__init__.py").is_file():
        return path / "__init__.py"
    return None


def _package_of(path: Path) -> str | None:
    """Dotted package a ``src/`` file belongs to (for relative imports), or ``None`` outside ``src/``."""
    try:
        parts = path.relative_to(SRC).with_suffix("").parts
    except ValueError:
        return None
    return ".".join(parts[:-1])  # a module's package, or the package an __init__.py belongs to


@cache
def _direct(path: Path) -> frozenset[Path]:
    """The ``src/`` files one file's imports name (see the module docstring)."""
    used: set[Path] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                package = (_package_of(path) or "").split(".")
                package = package[: len(package) - node.level + 1]
                base = ".".join([*package, *([base] if base else [])])
            names = []
            for alias in node.names:
                submodule = f"{base}.{alias.name}"
                names.append(submodule if _module_file(submodule) is not None else base)
        else:
            continue
        for name in names:
            if name.startswith("csnav"):
                found = _module_file(name)
                if found is not None:
                    used.add(found)
    return frozenset(used)


def _closure(script: Path) -> set[str]:
    seen: set[Path] = set()
    todo = [script]
    while todo:
        for path in _direct(todo.pop()):
            if path not in seen:
                seen.add(path)
                todo.append(path)
    used = {str(p.relative_to(ROOT)) for p in seen}
    return used.union(*(DATA_FILES.get(f, set()) for f in used))


def _stages():
    for name, stage in yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"].items():
        stage = stage.get("do", stage)
        cmd = stage["cmd"] if isinstance(stage["cmd"], str) else " ".join(stage["cmd"])
        scripts = re.findall(r"python (scripts/\S+\.py)", cmd)
        if scripts:
            yield name, scripts, [d for d in stage.get("deps", []) if isinstance(d, str)]


def test_every_stage_lists_exactly_the_source_files_it_uses():
    problems = []
    for name, scripts, deps in _stages():
        for directory in (d for d in deps if d.startswith("src/") and (ROOT / d).is_dir()):
            problems.append(f"{name}: directory dependency {directory}")
        listed = {d for d in deps if d.startswith("src/") and (ROOT / d).is_file()}
        used = set().union(*(_closure(ROOT / s) for s in scripts))
        optional = OPTIONAL.get(name, set())
        problems += [f"{name}: missing {f}" for f in sorted(used - listed - optional)]
        problems += [f"{name}: lists unused {f}" for f in sorted(listed - used)]
        problems += [f"{name}: lists {d} twice" for d in sorted({d for d in deps if deps.count(d) > 1})]
        for script in scripts:
            if script not in deps:
                problems.append(f"{name}: missing its own script {script}")
    assert not problems, "\n".join(problems)


def test_every_data_file_in_src_has_a_reader():
    found = {str(p.relative_to(ROOT)) for p in SRC.rglob("*")
             if p.is_file() and p.suffix not in {".py", ".pyc"} and "egg-info" not in str(p)}  # fmt: skip
    known = set().union(*DATA_FILES.values())
    assert found == known, "add each non-Python file under src/ to DATA_FILES with the module that reads it"


def test_the_optional_exceptions_are_still_needed():
    stages = {name: set().union(*(_closure(ROOT / s) for s in scripts)) for name, scripts, _ in _stages()}
    for name, files in OPTIONAL.items():
        assert files <= stages[name], f"{name}: {files - stages[name]} no longer reached; drop the exception"


def test_the_import_rule_counts_submodules_not_their_package():
    # `from csnav.geometry import shapes` uses shapes.py, not geometry/__init__.py.
    used = _direct(SRC / "csnav" / "segmentation" / "reference.py")
    assert SRC / "csnav" / "geometry" / "shapes.py" in used
    assert SRC / "csnav" / "geometry" / "__init__.py" not in used


def _outputs(pipeline, params):
    """``{path: cached}`` for every output declared in ``dvc.yaml``."""
    found = {}
    for stage in pipeline["stages"].values():
        stage = stage.get("do", stage)
        for entry in (e for key in ("outs", "metrics", "plots") for e in stage.get(key, [])):
            path, options = next(iter(entry.items())) if isinstance(entry, dict) else (entry, {})
            for name in re.findall(r"\$\{([^}]+)\}", path):
                node = params
                for part in name.split("."):
                    node = node.get(part, "x") if isinstance(node, dict) else "x"  # foreach key: any name will do
                path = path.replace("${" + name + "}", str(node))
            found[path] = options.get("cache", True)
    return found


def test_git_tracks_exactly_the_outputs_dvc_does_not_cache():
    """An output in neither git nor the DVC cache is lost on a clone, and its stage runs again."""
    stages, params = (yaml.safe_load((ROOT / f).read_text(encoding="utf-8")) for f in ("dvc.yaml", "params.yaml"))
    outputs = _outputs(stages, params)
    assert sum(not cached for cached in outputs.values()) >= 9
    run = subprocess.run(["git", "check-ignore", "--no-index", "--stdin"], input="\n".join(outputs),
                         cwd=ROOT, capture_output=True, text=True)  # fmt: skip
    assert run.returncode in (0, 1), run.stderr
    ignored = set(run.stdout.splitlines())
    lost = sorted(p for p, cached in outputs.items() if not cached and p in ignored)
    doubled = sorted(p for p, cached in outputs.items() if cached and p not in ignored)
    assert not lost, f"neither git nor DVC keeps these; let them through in .gitignore: {lost}"
    assert not doubled, f"DVC caches these; .gitignore should hide them: {doubled}"
