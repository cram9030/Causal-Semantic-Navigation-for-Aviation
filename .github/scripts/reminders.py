#!/usr/bin/env python3
"""Pull-request reminders, printed as GitHub warnings; never fails the check.

* A ``dvc.lock`` stage whose code or parameters changed since it last ran, so
  its recorded outputs may be out of date. Only git-tracked dependencies are
  compared: the data itself is not on GitHub.
* A module added under ``src/csnav/`` that ``docs/INTEGRATION_PLAN.md`` (§6-§7) does not name.

Usage: ``python3 .github/scripts/reminders.py origin/main``
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MISSING = object()


def _git(*args: str) -> list[str]:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()


def _param(params: dict, dotted: str):
    value = params
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return MISSING
        value = value[part]
    return value


def stale_stages() -> dict[str, list[str]]:
    """``{stage: changed files and params}`` for every stage in ``dvc.lock``."""
    tracked = set(_git("ls-files"))
    out = {}
    for name, stage in yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))["stages"].items():
        changed = [d["path"] for d in stage.get("deps", []) if d["path"] in tracked
                   and hashlib.md5((ROOT / d["path"]).read_bytes()).hexdigest() != d["md5"]]
        for file, values in stage.get("params", {}).items():
            current = yaml.safe_load((ROOT / file).read_text(encoding="utf-8"))
            changed += [f"{file}:{key}" for key, value in values.items() if _param(current, key) != value]
        if changed:
            out[name] = changed
    return out


def undocumented_modules(base: str) -> list[str]:
    plan = (ROOT / "docs/INTEGRATION_PLAN.md").read_text(encoding="utf-8")
    added = _git("diff", "--name-only", "--diff-filter=A", f"{base}...HEAD", "--", "src/csnav")
    return [f for f in added if f.endswith(".py") and not f.endswith("__init__.py") and Path(f).stem not in plan]


def main() -> None:
    for stage, changed in stale_stages().items():
        shown = ", ".join(changed[:5]) + (f" and {len(changed) - 5} more" if len(changed) > 5 else "")
        print(f"::warning title=dvc.lock is behind::{stage}: {shown} changed since the stage last ran")
    for module in undocumented_modules(sys.argv[1]):
        print(f"::warning file={module},title=Not in the integration plan::add {module} to docs/INTEGRATION_PLAN.md §6-§7")


if __name__ == "__main__":
    main()
