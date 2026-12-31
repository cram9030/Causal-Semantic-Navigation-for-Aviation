"""Synthetic multi-vintage label + imagery sets for the segmentation tests (no network, no real data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_bounds

from csnav.data.arcgis.models import Extent
from csnav.data.ground_truth.labels import PanopticClass, PanopticLabel, SegmentInfo
from csnav.segmentation.config import SplitConfig
from csnav.segmentation.splits import block_split, canonical_cell, cell_bounds
from csnav.trajectory.coverage import TileRef

LEVEL = 21
ORIGIN = canonical_cell(-121.890, 37.338, LEVEL)  # downtown San Jose, inside the dev AOI
VINTAGE_YEARS = {"v2024": 2024, "v2025": 2025, "v2026": 2026}

ROAD_RGB = (60, 60, 60)
INTERSECTION_RGB = (210, 210, 210)
GROUND_RGB = (90, 120, 80)


def tile_arrays(row: int, col: int, size: int) -> tuple[np.ndarray, np.ndarray, tuple[SegmentInfo, ...]]:
    """A horizontal road (instance 1) on every tile, plus a central intersection (instance 2) on every third tile."""
    semantic = np.zeros((size, size), dtype=np.uint32)
    instance = np.zeros((size, size), dtype=np.uint32)
    lo, hi = size * 3 // 8, size * 5 // 8
    semantic[lo:hi, :] = int(PanopticClass.ROAD)
    instance[lo:hi, :] = 1
    segments = [SegmentInfo(instance_id=1, class_id=int(PanopticClass.ROAD), segment_id="1", segment_ids=("1",), width_m=6.0)]
    if (row + col) % 3 == 0:
        a, b = size * 5 // 16, size * 11 // 16
        semantic[a:b, a:b] = int(PanopticClass.INTERSECTION)
        instance[a:b, a:b] = 2
        segments.append(SegmentInfo(instance_id=2, class_id=int(PanopticClass.INTERSECTION), intersection_segment_ids=("1",), radius_m=3.0))
    return semantic, instance, tuple(segments)


def write_tile(labels_dir: Path, imagery_dir: Path, row: int, col: int, size: int, brightness: int = 0, level: int = LEVEL) -> None:
    xmin, ymin, xmax, ymax = cell_bounds(row, col, level)
    transform = from_bounds(xmin, ymin, xmax, ymax, size, size)
    semantic, instance, segments = tile_arrays(row, col, size)
    tile = TileRef(level=level, row=row, col=col, bounds=Extent(xmin, ymin, xmax, ymax, 4326))
    PanopticLabel(tile=tile, semantic=semantic, instance=instance, transform=transform, crs="EPSG:4326",
                  segments=segments, streets_source="synthetic").save(labels_dir)
    rgb = np.empty((size, size, 3), dtype=np.int16)
    rgb[:] = GROUND_RGB
    rgb[semantic == 1] = ROAD_RGB
    rgb[semantic == 2] = INTERSECTION_RGB
    rgb = np.clip(rgb + brightness, 0, 255).astype(np.uint8)
    imagery_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(imagery_dir / f"{level}_{row}_{col}.tif", "w", driver="GTiff", width=size, height=size, count=3,
                       dtype="uint8", crs="EPSG:4326", transform=transform) as dst:
        dst.write(np.moveaxis(rgb, -1, 0))


def seed_with_all_splits(block_tiles: int, n: int, fractions=(0.6, 0.2, 0.2)) -> int:
    """First split seed for which an ``n x n`` grid at ORIGIN has train, val and test blocks."""
    for seed in range(200):
        cfg = SplitConfig(block_tiles=block_tiles, buffer_tiles=1, fractions=fractions, seed=seed, min_intersections=0)
        r0, c0 = ORIGIN
        splits = {block_split((br, bc), cfg) for br in range(r0 // block_tiles, (r0 + n - 1) // block_tiles + 1)
                  for bc in range(c0 // block_tiles, (c0 + n - 1) // block_tiles + 1)}
        if splits == {"train", "val", "test"}:
            return seed
    raise RuntimeError("no seed gives all three splits")


def make_dataset(root: Path, n: int = 12, size: int = 32, block_tiles: int = 4, holdout=("v2026",)) -> Path:
    """Write a synthetic project (labels, imagery, params.yaml) under ``root``; returns the params path."""
    seed = seed_with_all_splits(block_tiles, n)
    labels_dir = root / "data" / "ground_truth" / "streets_l21"  # one set, shared by every vintage
    vintages = {}
    for i, (key, year) in enumerate(VINTAGE_YEARS.items()):
        imagery_dir = root / "data" / "raw" / key
        for dr in range(n):
            for dc in range(n):
                write_tile(labels_dir, imagery_dir, ORIGIN[0] + dr, ORIGIN[1] + dc, size, brightness=10 * i)
        vintages[key] = {"imagery_dir": f"data/raw/{key}", "label_set": "streets_l21", "year": year}
    params = {
        "ground_truth": {
            "output_dir": "data/ground_truth",
            "label_sets": {"streets_l21": {"streets_geojson": "data/raw/streets.geojson", "level": LEVEL}},
            "vintages": vintages,
        },
        "segmentation": {
            "train_vintages": [k for k in VINTAGE_YEARS if k not in holdout],
            "holdout_vintages": list(holdout),
            "split": {"block_tiles": block_tiles, "buffer_tiles": 1, "fractions": [0.6, 0.2, 0.2], "seed": seed,
                      "min_intersections": 1},
            "model": {"input_size": 64},
            "train": {"epochs": 2, "batch_size": 4, "num_workers": 0, "val_max_tiles": 16, "canary_tiles": 2,
                      "canary_every": 1, "patience": 0},
            "eval": {"batch_size": 8, "score_thresh": 0.3, "edge_ignore_px": 1},
            "bootstrap": {"n": 50, "seed": 0},
        },
    }
    path = root / "params.yaml"
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def synthetic_project(tmp_path_factory) -> Path:
    """Session-scoped synthetic project; tests must not modify it in place."""
    root = tmp_path_factory.mktemp("seg_project")
    return make_dataset(root)
