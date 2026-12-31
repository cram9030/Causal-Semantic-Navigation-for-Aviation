"""The migration check has to notice every kind of difference, and nothing else."""

from __future__ import annotations

import io
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.reproject import reproject_tile_to_4326
from csnav.data.arcgis.streets import StreetSegment
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.geometry.tile_grid import tile_bounds_3857, tile_grid
from csnav.segmentation.config import load_params
from csnav.segmentation.splits import iter_tile_records
from csnav.trajectory.coverage import TileRef

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_tile_storage  # noqa: E402

TILES = [(21, 813815 + k // 3, 338511 + k % 3) for k in range(6)]
NO_IMAGERY = (21, 813817, 338511)  # labelled now, because labels cover the AOI; the server has no tile
STEM = "_".join(map(str, TILES[0]))


def _label(tile: tuple[int, int, int], out: Path, width_ft: float = 30.0) -> None:
    grid = tile_grid(*tile)
    b = grid.bounds
    street = StreetSegment(object_id=1, parts=(((b[0] - 1e-4, b[1]), (b[2] + 1e-4, b[3])),), attributes={"FOCWIDTH": width_ft})
    GroundTruthBuilder().rasterize([street], TileRef(*tile, bounds=Extent(*b)), grid.width, grid.height, grid.transform).save(out)


def _write_manifest(params: Path, out: Path, shuffle: bool = False) -> None:
    lines = [json.dumps(r.to_dict()) for r in iter_tile_records(load_params(params))]
    if shuffle:  # as a rebuilt label directory may list its files
        random.Random(0).shuffle(lines)
        lines.sort(key=lambda line: json.loads(line)["vintage"])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def project(tmp_path) -> Path:
    """Two vintages as they were stored before (GeoTIFFs, labels each) and as they are now."""
    old_labels, native = tmp_path / "gt_old", tmp_path / "native"
    for k, vintage in enumerate(("v2025", "v2026")):
        (tmp_path / "tif" / vintage).mkdir(parents=True)
        (native / vintage).mkdir(parents=True)
        for n, tile in enumerate(TILES):
            stem = "_".join(map(str, tile))
            image = Image.fromarray(np.random.default_rng(10 * k + n).integers(0, 256, (256, 256, 3), dtype=np.uint8))
            fmt, suffix = (("PNG", ".png") if n == 0 else ("JPEG", ".jpg"))
            buf = io.BytesIO()
            image.save(buf, format=fmt)
            (native / vintage / f"{stem}{suffix}").write_bytes(buf.getvalue())
            reproject_tile_to_4326(buf.getvalue(), Extent(*tile_bounds_3857(*tile), wkid=3857)).to_geotiff(
                tmp_path / "tif" / vintage / f"{stem}.tif")  # fmt: skip
            _label(tile, old_labels / vintage)
    for tile in (*TILES, NO_IMAGERY):
        _label(tile, tmp_path / "gt" / "streets")

    params = {
        "ground_truth": {
            "output_dir": "gt",
            "label_sets": {"streets": {"streets_geojson": "s.geojson", "level": 21}},
            "vintages": {v: {"imagery_dir": f"native/{v}", "label_set": "streets", "year": int(v[1:])} for v in ("v2025", "v2026")},
        },
        "segmentation": {"train_vintages": ["v2025"], "holdout_vintages": ["v2026"]},
    }
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    _write_manifest(tmp_path / "params.yaml", tmp_path / "new.jsonl", shuffle=True)
    lines = [line for line in (tmp_path / "new.jsonl").read_text().splitlines() if json.loads(line)["note"] != "no_imagery"]
    lines.sort()  # another order inside each vintage
    lines.sort(key=lambda line: json.loads(line)["vintage"])
    (tmp_path / "old.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def _compare(project: Path, *extra: str) -> tuple[int, dict]:
    code = compare_tile_storage.main([
        "--params", str(project / "params.yaml"), "--old-imagery-dir", str(project / "tif"),
        "--old-labels-dir", str(project / "gt_old"), "--old-manifest", str(project / "old.jsonl"),
        "--new-manifest", str(project / "new.jsonl"), "--report", str(project / "report.json"), "--workers", "1", *extra,
    ])  # fmt: skip
    return code, json.loads((project / "report.json").read_text())


@pytest.mark.parametrize("workers", ["1", "2"])
def test_the_same_data_stored_both_ways_matches(project, workers):
    code, report = _compare(project, "--workers", workers)
    assert code == 0 and report["matches"] is True
    for vintage in ("v2025", "v2026"):
        assert report["imagery"][vintage]["counts"] == {"same": 6}
        assert report["imagery"][vintage]["new_read_ms_per_tile"] > 0
        assert report["labels"][vintage]["counts"] == {"same": 6}
        assert report["splits"][vintage]["counts"] == {"same": 6, "new_without_imagery": 1}
    assert report["split_manifest_bytes_identical"] is False


def _change_pixel(p: Path) -> None:
    path = p / "native/v2025" / f"{STEM}.png"
    pixels = np.array(Image.open(path))
    pixels[100:104, 100:104] ^= 1
    Image.fromarray(pixels).save(path)


def _change_label(p: Path) -> None:
    shutil.rmtree(p / "gt/streets")
    for tile in TILES:
        _label(tile, p / "gt/streets", width_ft=40.0 if tile == TILES[0] else 30.0)


def _change_record(p: Path) -> None:
    text = (p / "new.jsonl").read_text()
    assert '"role": "holdout"' in text
    (p / "new.jsonl").write_text(text.replace('"role": "holdout"', '"role": "train"', 1))


@pytest.mark.parametrize(
    ("change", "part", "vintage", "outcome"),
    [
        (_change_pixel, "imagery", "v2025", "pixels_differ"),
        (lambda p: (p / "native/v2025" / f"{STEM}.png").unlink(), "imagery", "v2025", "missing_in_new"),
        (lambda p: (p / "tif/v2025" / f"{STEM}.tif").unlink(), "imagery", "v2025", "missing_in_old"),
        (lambda p: (p / "native/v2025" / f"{STEM}.png").write_bytes(b"<html>"), "imagery", "v2025", "unreadable"),
        (_change_label, "labels", "v2025", "semantic_differs"),
        (lambda p: (p / "gt/streets" / f"{STEM}.json").unlink(), "labels", "v2025", "missing_in_new"),
        (_change_record, "splits", "v2026", "record_differs"),
    ],
)  # fmt: skip
def test_each_difference_is_found_and_named(project, change, part, vintage, outcome):
    change(project)
    code, report = _compare(project)
    assert code == 1 and report["matches"] is False
    result = report[part][vintage]
    assert result["counts"][outcome] == 1
    assert len(result["examples"][outcome]) == 1


def test_comparing_nothing_is_not_a_match(project):
    shutil.rmtree(project / "tif")
    code, report = _compare(project)
    assert code == 1 and report["imagery"]["v2025"]["counts"] == {}


def test_a_vintage_no_model_uses_does_not_decide(project):
    raw = yaml.safe_load((project / "params.yaml").read_text())
    raw["segmentation"]["holdout_vintages"] = []
    (project / "params.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    (project / "native/v2026" / f"{STEM}.png").unlink()
    code, report = _compare(project)
    assert code == 0 and report["counted_vintages"] == ["v2025"]
    assert report["imagery"]["v2026"]["matches"] is False
