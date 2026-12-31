"""Group counts on the committed San Jose window, with fake street and tile servers."""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import responses
import yaml
from PIL import Image

from tests.occlusion_labels.san_jose import AOI

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import count_occlusion_groups as cog  # noqa: E402

STREETS = ROOT / "tests" / "fixtures" / "san_jose_imagery" / "streets.geojson"


@pytest.fixture
def params(tmp_path):
    raw = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    # Just around the fixture's one window.
    raw["occlusion_labels"]["aoi"] = AOI
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _png(value) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(value).save(buffer, "PNG")
    return buffer.getvalue()


@responses.activate
def test_fetches_once_counts_and_probes(params, tmp_path, capsys):
    streets = responses.add(responses.GET, re.compile(r".*/MapServer/60/query"), json=json.loads(STREETS.read_text()))
    tile = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    responses.add(responses.GET, re.compile(r".*/Imagery/DPW_ImageryCached2026/MapServer/tile/21/.*"), body=_png(tile))
    responses.add(responses.GET, re.compile(r".*/Imagery/DPW_ImageryCached2016/MapServer/tile/21/.*"),
                  body=_png(np.full((256, 256, 3), 255, np.uint8)))  # fmt: skip
    out = tmp_path / "counts.json"
    argv = ["--params", str(params), "--output", str(out), "--edges-m", "12.5", "18.5"]
    assert cog.main([*argv, "--fetch-streets", "--probe-imagery", "5"]) == 0
    result = json.loads(out.read_text())
    assert result["windows"] == 1
    assert (result["rows"], result["rows_without_width"], result["whole_junctions"]) == (9, 0, 4)
    assert result["rows_mostly_in_an_earlier_window"] == 0
    assert {k: v["rows"] for k, v in result["candidate_edges"][0]["classes"].items()} == {
        "narrow": 2, "medium": 6, "wide": 1}  # fmt: skip
    assert (result["imagery"]["v2026"]["ok"], result["imagery"]["v2016"]["blank"]) == (1, 1)
    source = json.loads((tmp_path / "data/occlusion_labels/streets.source.json").read_text())
    assert source["rows"] == 24
    # A second run keeps the pinned snapshot.
    assert cog.main([*argv, "--fetch-streets"]) == 0
    assert streets.call_count == 1
    assert "keeping the pinned snapshot" in capsys.readouterr().out


def test_says_how_to_get_the_streets(params):
    with pytest.raises(SystemExit, match="--fetch-streets"):
        cog.main(["--params", str(params)])


def test_never_downloads_over_a_snapshot_dvc_tracks(params, tmp_path):
    """On a clone that has not pulled, a new download would change which windows count."""
    pointer = tmp_path / "data/occlusion_labels/streets.geojson.dvc"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text("outs: []\n")
    with pytest.raises(SystemExit, match="dvc pull"):
        cog.main(["--params", str(params), "--fetch-streets"])


def test_repeated_rows_and_windows_to_open():
    narrow, wide = {"width_m": 10.0, "repeat": False}, {"width_m": 20.0, "repeat": False}
    windows = [[narrow, narrow], [], [narrow], *([[narrow, wide]] * 8)]
    table = cog.tabulate(windows, (12.0, 18.0))
    assert table["classes"]["narrow"] == {"windows": 10, "rows": 11, "rows_per_window": 1.1}
    assert table["windows_to_open"][8] == {"windows": 10, "reached": False}  # no medium road anywhere
