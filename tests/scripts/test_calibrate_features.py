"""End-to-end GT pass of ``scripts/calibrate_features.py`` on a synthetic labelled set (no torch needed)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import rasterio
import yaml

from csnav.data.arcgis.models import Extent
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.segmentation.splits import TileRecord
from csnav.trajectory.coverage import TileRef
from tests.segmentation.test_feature_calibration import HALF, LAT0, LON0, PX, _streets

ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location("calibrate_features", ROOT / "scripts" / "calibrate_features.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_dataset(tmp: Path, n_tiles: int) -> tuple[Path, Path]:
    labels_dir = tmp / "gt" / "v2026"
    imagery_dir = tmp / "imagery" / "v2026"
    imagery_dir.mkdir(parents=True)
    manifest = tmp / "splits.jsonl"
    from rasterio.transform import from_bounds

    with manifest.open("w", encoding="utf-8") as fh:
        for i in range(n_tiles):
            lat0, lon0 = LAT0 + 0.002 * i, LON0
            b = Extent(xmin=lon0 - HALF, ymin=lat0 - HALF, xmax=lon0 + HALF, ymax=lat0 + HALF)
            tile = TileRef(level=21, row=10 + i, col=7, bounds=b)
            transform = from_bounds(b.xmin, b.ymin, b.xmax, b.ymax, PX, PX)
            label = GroundTruthBuilder().rasterize(_streets(lat0=lat0, lon0=lon0), tile, PX, PX, transform)
            label.save(labels_dir)
            with rasterio.open(
                imagery_dir / f"{label.stem}.tif", "w", driver="GTiff", width=PX, height=PX, count=3,
                dtype="uint8", crs="EPSG:4326", transform=transform,
            ) as dst:  # fmt: skip
                dst.write(np.full((3, PX, PX), 90, dtype=np.uint8))
            rec = TileRecord(
                vintage="v2026", year=2026, stem=label.stem, bounds=(b.xmin, b.ymin, b.xmax, b.ymax),
                role="train" if i == 0 else "holdout", spatial="test", block=(0, i),
            )  # fmt: skip
            fh.write(json.dumps(rec.to_dict()) + "\n")
    params = {
        "ground_truth": {
            "output_dir": "gt",
            "vintages": {
                "v2026": {"imagery_dir": "imagery/v2026", "streets_geojson": "x.geojson", "year": 2026},
                "v2025": {"imagery_dir": "imagery/v2025", "streets_geojson": "x.geojson", "year": 2025},
            },
        },
        "segmentation": {"train_vintages": ["v2025"], "holdout_vintages": ["v2026"]},
        "causal_model": {
            "features": {"spur_factor": 0.5},
            "calibration": {"map_tiles_per_vintage": 2, "map_block_fraction": 1.0, "map_imagery_px": 64,
                            "max_tiles": 50},
        },
    }
    params_path = tmp / "params.yaml"
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")
    return params_path, manifest


def test_calibrate_features_gt_pass(tmp_path):
    params_path, manifest = _write_dataset(tmp_path, n_tiles=4)
    out = tmp_path / "out"
    assert _load_script().main(["--params", str(params_path), "--manifest", str(manifest), "--out-dir", str(out)]) == 0

    summary = json.loads((out / "width_summary.json").read_text())
    # The train-role tile is never read: 3 hold-out tiles x 3 roads.
    assert summary["tiles"] == 3 and summary["predictions"] is False
    assert summary["accepted"] == 9
    overall = next(g for g in summary["groups"] if g["vintage"] == "all" and g["statistic"] == "median")
    assert abs(overall["bias"]) < 0.03 and overall["rmse"] < 0.05
    with (out / "width_records.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 9 and {r["source"] for r in rows} == {"gt"}
    assert (out / "width_calibration.html").stat().st_size > 10_000
    # V5: a folium map capped at map_tiles_per_vintage (3 hold-out tiles available, 2 drawn).
    assert summary["map_tiles"] == 2
    page = (out / "feature_map.html").read_text()
    assert "leaflet" in page.lower() and "GT Stage A (6 roads" in page
    assert page.count("data:image/jpeg;base64,") == 2
    assert "measured width (median)" in page and "recorded width" in page


def test_calibrate_features_fails_when_no_tile_is_on_the_map(tmp_path):
    import pytest

    params_path, manifest = _write_dataset(tmp_path, n_tiles=2)
    raw = yaml.safe_load(params_path.read_text())
    raw["causal_model"]["calibration"]["map_block_fraction"] = 1e-12
    params_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(SystemExit, match="map_block_fraction"):
        _load_script().main(["--params", str(params_path), "--manifest", str(manifest), "--out-dir", str(tmp_path / "o")])
