"""The hand-labeled occlusion layer of the feature map."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from csnav.occlusion_labels.project import LabelingProject
from csnav.viz.feature_map import FeatureMapBuilder, save_feature_map
from csnav.viz.occlusion_layer import LAYER_FILE, LEFT_OUT_COLOR, OCCLUSION_STATE_COLORS, occlusion_layer_script
from tests.occlusion_labels.san_jose import label_window, write_project
from tests.viz.test_feature_map import _tile_inputs

HERE = Path(__file__).parent


@pytest.fixture()
def labeled(tmp_path):
    project = LabelingProject.load(write_project(tmp_path))
    label = label_window(project, "v2026", share=0.5, mismatch={"35621": "wrong width"})
    label.rows[1].recorded_width_m = None
    label.rows[0].note = "</script><b>tree</b>"
    project.store.save(label)
    return project


def _data(script: str) -> dict:
    return json.loads(script.removeprefix("csnavOcclusionLayer(").removesuffix(");\n"))


def test_layer_shows_states_and_escapes_notes(labeled):
    script = occlusion_layer_script(labeled.store.iter("v2026"), labeled.config)
    assert "</script>" not in script
    layers = _data(script)["vintages"]["v2026"]
    assert (layers["windows"], len(layers["polygons"])) == (1, 1)
    info = {f["properties"]["info"]: f["properties"]["color"] for f in layers["outlines"]}
    assert any("&lt;b&gt;tree" in text for text in info)
    assert sum("not counted: no recorded width" in text for text in info) == 1
    assert next(c for t, c in info.items() if "road 35621," in t) == LEFT_OUT_COLOR
    assert next(c for t, c in info.items() if "road 35507," in t) == OCCLUSION_STATE_COLORS["clear"]


def test_feature_map_asks_for_the_file_the_layer_is_written_to(tmp_path):
    builder = FeatureMapBuilder(max_windows=1)
    meta, label, frame, records = _tile_inputs()
    builder.add_window(meta, label, frame, records)
    assert f'"{LAYER_FILE}");' in builder.build().get_root().render()


@pytest.mark.skipif(shutil.which("node") is None or subprocess.run(
    ["node", "-e", "require('playwright')"], capture_output=True, cwd=HERE, check=False).returncode != 0,
    reason="playwright is not installed for node")  # fmt: skip
def test_layer_in_a_browser(labeled, tmp_path):
    builder = FeatureMapBuilder(max_windows=1)
    meta, label, frame, records = _tile_inputs()
    builder.add_window(meta, label, frame, records)
    page = save_feature_map(builder.build(), tmp_path / "map/feature_map.html")
    (page.parent / LAYER_FILE).write_text(occlusion_layer_script(labeled.store.iter("v2026"), labeled.config))
    result = subprocess.run(["node", str(HERE / "occlusion_layer_browser.js"), str(page),
                             os.environ.get("CSNAV_LEAFLET_DIR", ""), ""], capture_output=True, text=True, timeout=120)  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
