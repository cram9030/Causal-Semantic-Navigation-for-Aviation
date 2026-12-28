"""A labeling project on the real San Jose window: held-out 2026 imagery on disk, 2016 not downloaded."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from csnav.occlusion_labels.project import LabelingProject

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/san_jose_imagery"


def write_project(root: Path) -> Path:
    """The repository's ``params.yaml`` cut down to the fixture's one test window; returns its path."""
    raw = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    raw["occlusion_labels"].update(width_class_edges_m=[12.5, 18.5], aoi={
        "min_lon": -121.8909, "min_lat": 37.3349, "max_lon": -121.8888, "max_lat": 37.3366})  # fmt: skip
    streets = root / raw["occlusion_labels"]["streets"]
    streets.parent.mkdir(parents=True)
    shutil.copy(FIXTURE / "streets.geojson", streets)
    own = root / raw["occlusion_labels"]["imagery_dir"]
    own.mkdir(parents=True)
    shutil.copytree(FIXTURE / "v2026", own / "DPW_ImageryCached2026")
    params = root / "params.yaml"
    params.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return params


@pytest.fixture()
def project(tmp_path) -> LabelingProject:
    return LabelingProject.load(write_project(tmp_path))
