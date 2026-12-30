"""The fetch script shows its size first and downloads only on request."""

from __future__ import annotations

import io
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import responses
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import fetch_occlusion_imagery as foi  # noqa: E402


@responses.activate
def test_estimate_then_fetch(tmp_path, capsys):
    raw = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    raw["occlusion_labels"]["aoi"] = {"min_lon": -121.8909, "min_lat": 37.3349, "max_lon": -121.8888, "max_lat": 37.3366}
    raw["occlusion_labels"]["width_class_edges_m"] = None  # not chosen yet, whatever the repository uses
    params = tmp_path / "params.yaml"
    argv = ["--params", str(params), "--windows", "5"]
    params.write_text(yaml.safe_dump(raw))
    with pytest.raises(SystemExit, match="--fetch-streets"):
        foi.main(argv)
    streets = tmp_path / raw["occlusion_labels"]["streets"]
    streets.parent.mkdir(parents=True)
    shutil.copy(ROOT / "tests/fixtures/san_jose_imagery/streets.geojson", streets)
    with pytest.raises(SystemExit, match="width_class_edges_m"):
        foi.main(argv)
    raw["occlusion_labels"]["width_class_edges_m"] = [12.5, 18.5]
    params.write_text(yaml.safe_dump(raw))

    assert foi.main(argv) == 0
    assert "v2016: next 1 windows, 100 tiles to download, about 9 MB" in capsys.readouterr().out
    assert len(responses.calls) == 0

    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(buffer, "PNG")
    responses.add(responses.GET, re.compile(r".*/DPW_ImageryCached2026/.*"), body=buffer.getvalue())
    responses.add(responses.GET, re.compile(r".*/DPW_ImageryCached2016/.*"), status=404)
    assert foi.main([*argv, "--yes"]) == 0
    own = tmp_path / raw["occlusion_labels"]["imagery_dir"]
    assert len(list((own / "DPW_ImageryCached2026").glob("*.tif"))) == 100
    capsys.readouterr()
    assert foi.main(argv) == 0
    out = capsys.readouterr().out
    assert "v2026: next 1 windows, 0 tiles" in out
    assert "v2016: next 0 windows, 0 tiles to download, about 0 MB on disk; 1 windows have no usable imagery" in out
