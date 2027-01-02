"""Stitched calibration windows (csnav.segmentation.windows): held-out ground, exact pasting, seam joins."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine, from_bounds

from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.streets import StreetSegment
from csnav.data.ground_truth.labels import PanopticClass
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.segmentation import windows as win
from csnav.segmentation.config import SplitConfig
from csnav.segmentation.features import match_instances
from csnav.segmentation.splits import (
    TileRecord,
    block_split,
    canonical_cell,
    cell_bounds,
    role_for,
    spatial_split_for_bounds,
)
from csnav.trajectory.coverage import TileRef
from tests.segmentation.san_jose import real_window

LAT0, LON0 = 37.3382, -121.8863
CFG = SplitConfig()
LEVEL = CFG.canonical_level
ROAD, JUNCTION = int(PanopticClass.ROAD), int(PanopticClass.INTERSECTION)


def isolated_test_block(cfg: SplitConfig = CFG) -> tuple[int, int]:
    """A spatial-test block near San Jose none of whose 8 neighbours is a test block."""
    r, c = canonical_cell(LON0, LAT0, cfg.canonical_level)
    br0, bc0 = r // cfg.block_tiles, c // cfg.block_tiles
    for dr in range(40):
        for dc in range(40):
            b = (br0 + dr, bc0 + dc)
            if block_split(b, cfg) != "test":
                continue
            ring = [(b[0] + i, b[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
            if all(block_split(n, cfg) != "test" for n in ring):
                return b
    raise AssertionError("no isolated test block found")


def _record(vintage: str, vintage_role: str, row: int, col: int, cfg: SplitConfig = CFG) -> TileRecord:
    bounds = cell_bounds(row, col, cfg.canonical_level)
    spatial, block = spatial_split_for_bounds(bounds, cfg)
    return TileRecord(vintage=vintage, year=2000, stem=f"{cfg.canonical_level}_{row}_{col}", bounds=bounds,
                      role=role_for(vintage_role, spatial), spatial=spatial, block=block)  # fmt: skip


def window_streets(bounds) -> list[StreetSegment]:
    """An E-W road across the whole window and a N-S road from the top edge that stops short of it."""
    xmin, ymin, xmax, ymax = bounds
    w, h = xmax - xmin, ymax - ymin
    yc = ymin + 0.45 * h
    xn = xmin + 0.7 * w
    return [
        StreetSegment(object_id=1, parts=(((xmin - w, yc), (xmax + w, yc)),),
                      attributes={"FOCWIDTH": 40.0, "STREETNAME": "Long St"}),
        StreetSegment(object_id=2, parts=(((xn, ymax + h), (xn, ymin + 0.75 * h)),),
                      attributes={"FOCWIDTH": 30.0, "STREETNAME": "Short Ave"}),
    ]  # fmt: skip


def make_grid_dataset(
    tmp: Path, px: int = 32, vintages: dict[str, str] | None = None, drop: int = 0
) -> tuple[Path, Path, dict]:
    """Imagery tiles on the canonical grid covering one isolated test block's window, plus manifest and streets.

    Imagery is the per-tile rasterized street layout: red/blue = class (road
    200, intersection 150, background 60), green = the tile's own label
    instance id, so a fake model can "predict" ideal per-tile instances -
    each tile knows only its own piece of every road. ``drop`` leaves that many window tiles (of the first vintage) out.
    Returns ``(manifest, streets_geojson, info)``.
    """
    vintages = vintages or {"current": "train", "v2026": "holdout"}
    block = isolated_test_block()
    cells = win.window_cells(block, CFG, 1)
    bounds = win.cells_bounds(cells, LEVEL)
    streets = window_streets(bounds)
    streets_path = tmp / "streets.geojson"
    streets_path.write_text(json.dumps({"type": "FeatureCollection",
                                        "features": [s.to_geojson_feature() for s in streets]}))  # fmt: skip
    manifest = tmp / "splits.jsonl"
    builder = GroundTruthBuilder()
    with manifest.open("w", encoding="utf-8") as fh:
        for v_i, (vintage, vrole) in enumerate(vintages.items()):
            imagery_dir = tmp / "imagery" / vintage
            imagery_dir.mkdir(parents=True)
            k = 0
            for row in range(cells[0], cells[1] + 1):
                for col in range(cells[2], cells[3] + 1):
                    rec = _record(vintage, vrole, row, col)
                    fh.write(json.dumps(rec.to_dict()) + "\n")
                    k += 1
                    if v_i == 0 and k <= drop:
                        continue
                    b = rec.bounds
                    transform = from_bounds(*b, px, px)
                    tile = TileRef(level=LEVEL, row=row, col=col, bounds=Extent(xmin=b[0], ymin=b[1], xmax=b[2], ymax=b[3]))
                    label = builder.rasterize(streets, tile, px, px, transform)
                    red = np.select([label.semantic == ROAD, label.semantic == JUNCTION], [200, 150], 60)
                    green = np.where(label.instance > 0, label.instance % 251 + 1, 0)  # the tile's own instance id
                    rgb = np.stack([red, green, red]).astype(np.uint8)
                    with rasterio.open(imagery_dir / f"{rec.stem}.tif", "w", driver="GTiff", width=px, height=px,
                                       count=3, dtype="uint8", crs="EPSG:4326", transform=transform) as dst:  # fmt: skip
                        dst.write(rgb)
    return manifest, streets_path, {"block": block, "cells": cells, "bounds": bounds, "vintages": vintages}


# ----------------------------------------------------------------------------- selection


def test_window_cells_and_bounds_follow_the_canonical_grid():
    cells = win.window_cells((10, 20), CFG, 1)
    assert cells == (79, 88, 159, 168)  # 8-cell block + 1-cell ring = 10 x 10 cells
    xmin, ymin, xmax, ymax = win.cells_bounds(cells, LEVEL)
    assert (xmin, ymax) == (cell_bounds(79, 159, LEVEL)[0], cell_bounds(79, 159, LEVEL)[3])
    assert (xmax, ymin) == (cell_bounds(88, 168, LEVEL)[2], cell_bounds(88, 168, LEVEL)[1])


def test_select_windows_takes_test_blocks_with_a_never_trained_ring(tmp_path):
    """Thousands of streamed records; only spatial-test blocks become windows, and no window holds a train tile."""
    r, c = canonical_cell(LON0, LAT0, LEVEL)
    r0, c0 = (r // 8) * 8, (c // 8) * 8
    manifest = tmp_path / "splits.jsonl"
    n = 0
    with manifest.open("w", encoding="utf-8") as fh:
        for vintage, vrole in (("current", "train"), ("v2026", "holdout")):
            for row in range(r0, r0 + 64):
                for col in range(c0, c0 + 64):
                    fh.write(json.dumps(_record(vintage, vrole, row, col).to_dict()) + "\n")
                    n += 1
    assert n == 8192

    calls = []
    real = win.read_split_manifest

    def counting(path, *a, **kw):
        calls.append(path)
        yield from real(path, *a, **kw)

    win.read_split_manifest, saved = counting, win.read_split_manifest
    try:
        windows = win.select_windows(manifest, CFG, ("test", "holdout"), max_per_vintage=4, margin_cells=1)
    finally:
        win.read_split_manifest = saved
    assert len(calls) == 2  # two streaming passes, nothing materialized up front

    by_vintage = {}
    for w in windows:
        by_vintage.setdefault(w.vintage, []).append(w)
        assert block_split(w.block, CFG) == "test"
        assert not w.has_training_tiles()
        assert w.role == ("holdout" if w.vintage == "v2026" else "test")
        # Interior windows hold the full 10 x 10 cells; the ring is buffer (current) or holdout (v2026).
        ring = [t for t in w.tiles if t.block != w.block]
        assert {t.role for t in ring} <= {"excluded", "val", "test", "holdout"}
    assert set(by_vintage) == {"current", "v2026"}
    assert all(len(ws) <= 4 for ws in by_vintage.values())
    # Same blocks, same order, in every vintage (ranked by a vintage-independent hash).
    assert [w.block for w in by_vintage["current"]] == [w.block for w in by_vintage["v2026"]]
    assert [w.rank for w in by_vintage["current"]] == sorted(w.rank for w in by_vintage["current"])
    # Bounded retention: only the selected windows' tiles are kept.
    assert sum(len(w.tiles) for w in windows) <= 2 * 4 * 100


def test_select_windows_refuses_a_ring_wider_than_the_buffer(tmp_path):
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("")
    with pytest.raises(ValueError, match="buffer_tiles"):
        win.select_windows(manifest, CFG, ("test",), max_per_vintage=1, margin_cells=CFG.buffer_tiles + 1)
    with pytest.raises(ValueError, match="training"):
        win.select_windows(manifest, CFG, ("train",), max_per_vintage=1)


# ----------------------------------------------------------------------------- pasting / seams


def test_paste_nearest_is_exact_on_aligned_grids_and_upsamples_by_centre():
    src = np.arange(100, dtype=np.int32).reshape(10, 10)
    t_src = Affine(0.1, 0.0, 0.0, 0.0, -0.1, 1.0)
    dst = np.full((20, 20), -1, dtype=np.int32)
    t_dst = Affine(0.05, 0.0, 0.0, 0.0, -0.05, 1.0)
    rows, cols = win.paste_nearest(dst, t_dst, src, t_src)
    assert (rows, cols) == (slice(0, 20), slice(0, 20))
    assert np.array_equal(dst, np.kron(src, np.ones((2, 2), dtype=np.int32)))

    # Half overlap: only the covered destination block is written.
    dst = np.full((10, 20), -1, dtype=np.int32)
    t_wide = Affine(0.1, 0.0, -1.0, 0.0, -0.1, 1.0)
    rows, cols = win.paste_nearest(dst, t_wide, src, t_src)
    assert cols == slice(10, 20) and (dst[:, :10] == -1).all() and np.array_equal(dst[:, 10:], src)

    assert win.paste_nearest(dst, Affine(0.1, 0.0, 50.0, 0.0, -0.1, 1.0), src, t_src) is None
    with pytest.raises(ValueError, match="north-up"):
        win.paste_nearest(dst, Affine(0.1, 0.01, 0.0, 0.0, -0.1, 1.0), src, t_src)


def test_merge_seam_instances_joins_same_class_across_seams_only():
    sem = np.zeros((4, 8), dtype=np.uint8)
    ins = np.zeros((4, 8), dtype=np.int64)
    owner = np.zeros((4, 8), dtype=np.int32)
    owner[:, 4:] = 1
    sem[1, :], ins[1, :4], ins[1, 4:] = ROAD, 1, 2  # one road cut by the seam
    sem[3, 0:2], ins[3, 0:2] = ROAD, 3  # two roads touching inside one tile: kept apart
    sem[3, 2:4], ins[3, 2:4] = ROAD, 4
    sem[3, 4:6], ins[3, 4:6] = JUNCTION, 5  # a junction across the seam from road 4: other class, kept apart
    merged, scores = win.merge_seam_instances(sem, ins, owner, {1: 0.9, 2: 0.5, 3: 0.7, 4: 0.6, 5: 0.8})
    assert merged[1, 0] == merged[1, 7] and len(np.unique(merged[merged > 0])) == 4
    assert len({merged[3, 0], merged[3, 2], merged[3, 4], merged[1, 0]}) == 4
    assert scores[int(merged[1, 0])] == pytest.approx((0.9 * 4 + 0.5 * 4) / 8)


def test_merge_seam_instances_keeps_roads_that_only_touch_at_a_corner_apart():
    """A wide road crossing the seam joins; a different road grazing it across the seam by one pixel does not."""
    sem = np.zeros((20, 20), dtype=np.uint8)
    ins = np.zeros((20, 20), dtype=np.int64)
    owner = np.zeros((20, 20), dtype=np.int32)
    owner[:, 10:] = 1
    sem[2:10, :], ins[2:10, :10], ins[2:10, 10:] = ROAD, 1, 2  # 8 px wide road across the seam
    sem[10:18, 10:18], ins[10:18, 10:18] = ROAD, 3  # another road in tile 1 ...
    sem[17:20, 2:10], ins[17:20, 2:10] = ROAD, 4  # ... and one in tile 0 meeting it at the seam for 1 px
    ins[17, 9], ins[18:20, 9] = 4, 4
    sem[10:17, 10], ins[10:17, 10] = 0, 0  # road 3 meets the seam only at rows 17
    merged, _ = win.merge_seam_instances(sem, ins, owner)
    assert merged[5, 0] == merged[5, 19]  # the wide road is whole again
    assert merged[17, 9] != merged[17, 10]  # the corner touch stays two roads


def test_stitched_prediction_rebuilds_a_road_cut_by_tile_seams():
    grid = win.WindowGrid(Affine(0.1, 0.0, 0.0, 0.0, -0.1, 1.0), 30, 10)
    stitched = win.StitchedPrediction(grid)
    for k in range(3):  # three 10 px tiles side by side, each with its own instance ids
        t = Affine(0.1, 0.0, float(k), 0.0, -0.1, 1.0)
        sem = np.zeros((10, 10), dtype=np.uint8)
        ins = np.zeros((10, 10), dtype=np.int32)
        sem[4:6, :], ins[4:6, :] = ROAD, 1
        stitched.add(t, sem, ins, {1: 0.9})
    semantic, instance, scores = stitched.finish()
    assert (semantic[4:6] == ROAD).all() and np.unique(instance[4:6]).tolist() == [1]
    assert scores == {1: pytest.approx(0.9)}


# ----------------------------------------------------------------------------- ground truth


def test_window_ground_truth_holds_each_road_whole(tmp_path):
    manifest, streets_path, info = make_grid_dataset(tmp_path, vintages={"v2026": "holdout"})
    (window,) = win.select_windows(manifest, CFG, ("holdout",), max_per_vintage=3)
    assert window.block == info["block"] and len(window.tiles) == 100
    tiles = list(win.iter_window_tiles(window, tmp_path / "imagery" / "v2026"))
    grid = win.window_grid(window.bounds, [(t.a, t.e) for _, _, t in tiles])
    assert grid.shape == (320, 320)
    assert 140 < grid.width * win.gsd_m(grid) < 160  # ~150 m window

    gt = win.WindowGroundTruth({"v2026": streets_path}, GroundTruthBuilder())
    label = gt.label(window, grid, LEVEL)
    roads = [s for s in label.segments if s.class_id == ROAD]
    assert len(roads) == 2 and not [s for s in label.segments if s.class_id == JUNCTION]
    long_st = next(s for s in roads if s.name == "Long St")
    cols = np.flatnonzero((label.instance == long_st.instance_id).any(axis=0))
    assert cols[0] == 0 and cols[-1] == grid.width - 1  # one instance across all ten tile columns

    covered = np.ones(grid.shape, dtype=bool)
    covered[:, :32] = False
    blanked = win.blank_uncovered(label, covered)
    assert (blanked.instance[:, :32] == 0).all() and np.array_equal(blanked.instance[:, 32:], label.instance[:, 32:])


# ----------------------------------------------------------------------------- real tile grids


def _coverage(w):
    covered = np.zeros(w.grid.shape, dtype=bool)
    for transform, rows, cols in w.tiles:
        written = win.paste_nearest(np.zeros(w.grid.shape, np.uint8), w.grid.transform,
                                    np.zeros((rows, cols), np.uint8), transform)  # fmt: skip
        covered[written] = True
    return covered


def test_real_tile_grids_leave_hairline_gaps_and_the_fill_closes_them():
    """Regression: these 1 px gaps, blanked into the label, cut every road and gave a -36 % GT width bias."""
    w = real_window("dense_downtown")
    covered = _coverage(w)
    assert (~covered.any(axis=1)).sum() == 3 and (~covered.any(axis=0)).sum() == 4  # the defect is in the data
    filled = win.fill_seam_gaps(covered)
    assert filled.all() and not covered.all()  # closed, input untouched
    assert win.blank_uncovered(w.label, filled) is w.label


def test_seam_fill_copies_neighbours_and_leaves_missing_tiles_blank():
    image = np.tile(np.arange(12, dtype=np.int32), (12, 1))
    covered = np.ones((12, 12), dtype=bool)
    covered[:, 4] = covered[7, :] = False  # crossing hairlines
    covered[0, :] = False  # and one along the window edge
    covered[9:12, 8:12] = False  # a missing tile
    broken = np.where(covered, image, -1)
    filled = win.fill_seam_gaps(covered, broken)
    assert (~filled).sum() == 12 and not filled[9:12, 8:12].any()
    assert (broken[9:12, 8:12] == -1).all()
    assert (broken[filled] >= 0).all() and set(np.unique(broken[:9, 4])) <= {3, 5}


@pytest.mark.parametrize("name", ["cut_junction", "dense_downtown", "curved_road"])
def test_stitched_per_tile_masks_rebuild_the_real_label(name):
    """Cut the real label into its ~100 real tiles and stitch it back: every instance must come back whole."""
    w = real_window(name)
    stitched = win.StitchedPrediction(w.grid)
    for transform, rows, cols in w.tiles:
        semantic, instance = np.zeros((rows, cols), np.uint8), np.zeros((rows, cols), np.int64)
        win.paste_nearest(semantic, transform, w.label.semantic.astype(np.uint8), w.grid.transform)
        win.paste_nearest(instance, transform, w.label.instance.astype(np.int64), w.grid.transform)
        values, local = np.unique(instance, return_inverse=True)  # per-tile ids, as a model gives
        local = local.reshape(instance.shape) + (values[0] != 0)
        stitched.add(transform, semantic, local, {})
    semantic, instance, _ = stitched.finish()
    assert (semantic == w.label.semantic).mean() > 0.995
    matches = match_instances(w.label.instance, instance)
    big = {i for i, n in zip(*np.unique(w.label.instance, return_counts=True)) if i and n > 5000}
    assert big <= {gt for gt, iou in matches.values() if iou > 0.95}


# ----------------------------------------------------------------------------- overlapping crops


def _predict_crops(truth_sem, truth_ins, size, overlap, dropped=()):
    """Run a perfect per-crop segmenter over ``truth``, except that crops in ``dropped`` return background."""
    out = win.OverlapPrediction(truth_sem.shape)
    origins = [(r, c) for r in win.crop_origins(truth_sem.shape[0], size, overlap)
               for c in win.crop_origins(truth_sem.shape[1], size, overlap)]  # fmt: skip
    for r, c in origins:
        sem, raw = truth_sem[r : r + size, c : c + size], truth_ins[r : r + size, c : c + size]
        if (r, c) in dropped:
            sem, raw = np.zeros_like(sem), np.zeros_like(raw)
        ids = np.unique(raw[raw > 0])
        local = np.searchsorted(ids, raw) + 1  # every crop numbers its own instances from 1
        out.add(r, c, sem, np.where(raw > 0, local, 0), {k + 1: 0.8 for k in range(len(ids))})
    return out.finish()


def _two_roads(n=80):
    sem, ins = np.zeros((n, n), np.uint8), np.zeros((n, n), np.int32)
    sem[34:46], ins[34:46] = ROAD, 1
    sem[60:68], ins[60:68] = ROAD, 2
    return sem, ins


@pytest.mark.parametrize(("n", "size", "overlap"), [(80, 20, 0.5), (83, 20, 0.5), (80, 20, 0.0), (15, 20, 0.5), (90, 20, 0.75)])
def test_crop_origins_cover_every_pixel(n, size, overlap):
    covered = np.zeros(n, dtype=int)
    for o in win.crop_origins(n, size, overlap):
        assert o >= 0 and (o + size <= n or n < size)
        covered[o : o + size] += 1
    assert covered.min() >= 1


def test_overlap_rebuilds_whole_roads_and_keeps_two_roads_apart():
    sem, ins = _two_roads()
    got_sem, got_ins, scores = _predict_crops(sem, ins, 20, 0.5)
    np.testing.assert_array_equal(got_sem, sem)
    assert len(np.unique(got_ins[34:46])) == len(np.unique(got_ins[60:68])) == 1
    assert got_ins[40, 0] != got_ins[64, 0] and (got_ins[sem == 0] == 0).all()
    assert scores == {1: pytest.approx(0.8), 2: pytest.approx(0.8)}


def test_one_missed_crop_cuts_a_road_per_tile_but_not_with_overlap():
    sem, ins = _two_roads()
    cut, _, _ = _predict_crops(sem, ins, 20, 0.0, dropped={(20, 40), (40, 40)})
    assert not cut[34:46, 40:60].any() and cut[34:46, 39].all() and cut[34:46, 60].all()  # straight cuts on the tile grid
    whole, joined, _ = _predict_crops(sem, ins, 20, 0.5, dropped={(30, 40)})
    np.testing.assert_array_equal(whole, sem)
    assert len(np.unique(joined[34:46])) == 1


def test_seam_breaks_tell_tiling_from_occlusion():
    road = np.zeros((80, 80), dtype=bool)
    road[34:46] = True
    tiling, tree = road.copy(), road.copy()
    tiling[:, 40:60] = False  # a whole 20 px tile missing
    tree[:, 43:57] = False  # an equally real gap that ignores the tile grid
    a, b = (win.count_seam_breaks(road, m, (20, 20)) for m in (tiling, tree))
    assert a["seam_breaks"] == 24 and a["inside_breaks"] == 0
    assert b["seam_breaks"] == 0
    assert a["seam_crossings"] > 0 and a["inside_crossings"] > 0
    assert win.count_seam_breaks(road, road, (20, 20))["seam_breaks"] == 0
