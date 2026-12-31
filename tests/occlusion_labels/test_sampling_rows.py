"""Occlusion sampling: windows are held out and in the calibration order; rows are CSJ rows, not merged roads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from shapely.ops import unary_union

from csnav.data.arcgis.streets import StreetSegment
from csnav.data.street_topology import StreetRules
from csnav.occlusion_labels.config import OcclusionLabelConfig, width_class
from csnav.occlusion_labels.rows import window_rows
from csnav.segmentation.config import SplitConfig
from csnav.segmentation.splits import TileRecord, cell_bounds, spatial_split_for_bounds
from csnav.segmentation.windows import select_windows, windows_in_aoi
from tests.segmentation.san_jose import FIXTURE, NAMES, real_window

ROOT = Path(__file__).resolve().parents[2]
CFG = SplitConfig()
SMALL = (-121.92, 37.32, -121.88, 37.35)
LARGE = (-121.95, 37.30, -121.85, 37.36)


def test_windows_are_reproducible_and_growing_the_aoi_keeps_their_order():
    small, large = windows_in_aoi(SMALL, CFG, 1, 0), windows_in_aoi(LARGE, CFG, 1, 0)
    assert small == windows_in_aoi(SMALL, CFG, 1, 0)
    assert len(small) > 50
    kept = set(small)
    assert [w for w in large if w in kept] == small
    assert [w.block for w in windows_in_aoi(SMALL, CFG, 1, 1)] != [w.block for w in small]


def test_no_window_cell_was_trained_on():
    level = CFG.canonical_level
    for site in windows_in_aoi(SMALL, CFG, 1, 0):
        r0, r1, c0, c1 = site.cells
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                assert spatial_split_for_bounds(cell_bounds(row, col, level), CFG)[0] != "train"


def test_a_ring_wider_than_the_buffer_is_refused():
    with pytest.raises(ValueError, match="buffer_tiles"):
        windows_in_aoi(SMALL, CFG, CFG.buffer_tiles + 1, 0)


def test_order_matches_the_calibration_windows(tmp_path):
    sites = windows_in_aoi(SMALL, CFG, 1, 0)
    manifest = tmp_path / "splits.jsonl"
    with manifest.open("w") as fh:
        for site in sorted(sites, key=lambda s: s.block):
            row, col = (i * CFG.block_tiles for i in site.block)
            record = TileRecord(vintage="v2026", year=2026, stem=f"21_{row}_{col}", bounds=cell_bounds(row, col, 21),
                                role="holdout", spatial="test", block=site.block)  # fmt: skip
            fh.write(json.dumps(record.to_dict()) + "\n")
    chosen = select_windows(manifest, CFG, ["holdout"], 12, 1, 0)
    assert [(w.block, w.bounds, w.rank) for w in chosen] == [(s.block, s.bounds, s.rank) for s in sites[:12]]


@pytest.mark.parametrize("name", NAMES)
def test_merged_roads_split_into_their_rows(name):
    """Together, a road instance's rows show the length the calibration reference measures on the whole road."""
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))["windows"][name]
    streets = [StreetSegment(s["object_id"], tuple(tuple(tuple(p) for p in part) for part in s["parts"]),
                             s["attributes"]) for s in raw["streets"]]  # fmt: skip
    found = window_rows(streets, tuple(raw["bounds"]), StreetRules())
    rows = {r.object_id: r for r in found.rows}
    reference = real_window(name).reference
    for road in reference.roads:
        members = [rows[i] for i in road.info.segment_ids if i in rows]
        assert sum(r.visible_m for r in members) == pytest.approx(road.measurable.length, abs=0.05)
        assert unary_union([r.visible for r in members]).length == pytest.approx(road.measurable.length, abs=0.05)
        assert all(r.width_m == pytest.approx(road.width_m) for r in members)
    assert len(found.whole_junctions) == len(reference.whole_intersections)
    if name == "split_widths":
        assert any(len(r.info.segment_ids) > 1 for r in reference.roads)


def test_width_classes_and_config():
    assert [width_class(w, (12.0, 18.0)) for w in (11.9, 12.0, 17.9, 18.0, None, 0.0)] == [
        "narrow", "medium", "medium", "wide", None, None]  # fmt: skip
    block = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["occlusion_labels"]
    assert OcclusionLabelConfig.from_params(block).aoi == LARGE
    for key in block:
        with pytest.raises(KeyError):
            OcclusionLabelConfig.from_params({k: v for k, v in block.items() if k != key})
