"""A labeling project on the real San Jose window: held-out 2026 imagery on disk, 2016 not downloaded."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from csnav.occlusion_labels.project import LabelingProject
from csnav.occlusion_labels.storage import WindowLabel

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/san_jose_imagery"
#: ``occlusion_labels.aoi`` just around the committed window (WGS84 degrees).
AOI = {"min_lon": -121.8909, "min_lat": 37.3349, "max_lon": -121.8888, "max_lat": 37.3366}


def write_project(root: Path) -> Path:
    """The repository's ``params.yaml`` cut down to the fixture's one test window; returns its path."""
    raw = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    raw["occlusion_labels"].update(width_class_edges_m=[12.5, 18.5], aoi=AOI)
    streets = root / raw["occlusion_labels"]["streets"]
    streets.parent.mkdir(parents=True)
    shutil.copy(FIXTURE / "streets.geojson", streets)
    own = root / raw["occlusion_labels"]["imagery_dir"]
    own.mkdir(parents=True)
    shutil.copytree(FIXTURE / "v2026", own / "DPW_ImageryCached2026")
    params = root / "params.yaml"
    params.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return params


def label_window(project: LabelingProject, vintage: str, share: float, status: str = "done",
                 mismatch: dict[str, str] | None = None, repeat: bool = False) -> WindowLabel:  # fmt: skip
    """Label the project's one window: a rectangle over its western ``share`` (0-1)."""
    (block,) = project.windows
    label = project.fresh_label(vintage, block)
    x0, y0, x1, y1 = label.bounds
    x = x0 + share * (x1 - x0)
    label.polygons = [[[x0, y0], [x, y0], [x, y1], [x0, y1]]]
    label.status, label.finished_utc = status, "2026-01-01T00:00:00+00:00" if status == "done" else None
    for row in label.rows:
        row.mismatch = (mismatch or {}).get(row.object_id, row.mismatch)
    project.store.save(label, repeat)
    return label
