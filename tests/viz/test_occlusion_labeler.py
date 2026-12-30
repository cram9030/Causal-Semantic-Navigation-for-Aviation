"""The labeling page: its logic under node, and one real session in a browser against the real server."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from csnav.occlusion_labels.project import LabelingProject
from csnav.viz.occlusion_labeler import labeler_page

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _has_playwright() -> bool:
    return shutil.which("node") is not None and subprocess.run(
        ["node", "-e", "require('playwright')"], capture_output=True, cwd=HERE, check=False).returncode == 0  # fmt: skip


def _write_project(root: Path) -> Path:
    spec = importlib.util.spec_from_file_location("ol_conftest", ROOT / "tests/occlusion_labels/conftest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.write_project(root)


def test_page_uses_the_project_basemap_and_escapes_options():
    page = labeler_page((-121.9, 37.3, -121.8, 37.4), {"vintages": ["</script><b>"]})
    assert "DPW_ImageryCached2025" in page and "openstreetmap.org" not in page.lower()
    assert "</script><b>" not in page
    # The script starts once the map it is given has been declared.
    name = re.search(r"csnavOcclusionLabeler\((map_\w+),", page)[1]
    assert page.index(f"var {name} = L.map(") < page.index(f"csnavOcclusionLabeler({name}")


@needs_node
def test_page_logic():
    result = subprocess.run(["node", str(HERE / "test_occlusion_labeler.js")], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not _has_playwright(), reason="playwright is not installed for node")
def test_labeling_session_in_a_browser(tmp_path):
    """``CSNAV_LEAFLET_DIR`` (Leaflet's ``dist``) replaces the CDN; ``CSNAV_REVIEW_DIR`` keeps the screenshots."""
    params = _write_project(tmp_path)
    server = subprocess.Popen([sys.executable, str(ROOT / "scripts/label_occlusion.py"), "--params", str(params), "--port", "0"],
                              stdout=subprocess.PIPE, text=True)  # fmt: skip
    try:
        url = next(m[0] for line in server.stdout if (m := re.search(r"http://127\.0\.0\.1:\d+/", line)))
        result = subprocess.run(["node", str(HERE / "occlusion_labeler_browser.js"), url,
                                 os.environ.get("CSNAV_LEAFLET_DIR", ""), os.environ.get("CSNAV_REVIEW_DIR", "")],
                                capture_output=True, text=True, timeout=120)  # fmt: skip
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        server.terminate()
        server.wait(timeout=10)

    project = LabelingProject.load(params)
    (block,) = project.windows
    assert project.store.load("v2016", block) is None, "opening a window writes nothing"
    label = project.store.load("v2026", block)
    assert label.status == "done" and label.finished_utc
    assert [len(ring) for ring in label.polygons] == [4]
    row = next(r for r in label.rows if r.object_id == "29343")
    assert row.mismatch == "shifted" and row.shift_m > 0 and row.unsure
    assert row.note == "d n w: typing is not a shortcut"
    row = next(r for r in label.rows if r.object_id == "35621")
    assert (row.mismatch, row.real_width_m) == ("wrong width", 26.0)
    states = {r.key: r.state for r in label.states(project.config.state_cutoffs)[0]}
    assert states["35357"] == "hidden" and states["35507"] == "clear"
