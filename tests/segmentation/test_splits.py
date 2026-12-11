"""Split correctness: determinism, AOI-growth invariance, buffers, cross-vintage/level consistency, gates."""

from __future__ import annotations

import itertools

import pytest

from csnav.segmentation.config import SplitConfig, VintagePlan, load_params
from csnav.segmentation.splits import (
    SplitStats,
    TileRecord,
    block_of,
    block_split,
    canonical_cell,
    cell_bounds,
    covered_cells,
    eval_strata,
    iter_tile_records,
    read_split_manifest,
    role_for,
    spatial_split_for_bounds,
    write_split_manifest,
)

from .conftest import ORIGIN

CFG = SplitConfig(block_tiles=4, buffer_tiles=1, fractions=(0.6, 0.2, 0.2), seed=3, min_intersections=0)


def test_canonical_cell_round_trip():
    row, col = canonical_cell(-121.89, 37.338, 21)
    xmin, ymin, xmax, ymax = cell_bounds(row, col, 21)
    assert xmin <= -121.89 < xmax and ymin <= 37.338 < ymax
    assert canonical_cell((xmin + xmax) / 2, (ymin + ymax) / 2, 21) == (row, col)
    # ~15 m cells at San Jose's latitude
    assert 0.0001 < xmax - xmin < 0.0002


def test_native_tile_covers_exactly_one_cell_even_with_grown_bounds():
    xmin, ymin, xmax, ymax = cell_bounds(*ORIGIN, 21)
    grow = (xmax - xmin) * 0.05  # reprojection grows bounds slightly into the neighbours
    r0, r1, c0, c1 = covered_cells((xmin - grow, ymin - grow, xmax + grow, ymax + grow), 21)
    assert (r0, c0) == (r1, c1) == ORIGIN


def test_block_split_is_deterministic_and_seeded():
    blocks = [(i, j) for i in range(20) for j in range(20)]
    first = [block_split(b, CFG) for b in blocks]
    assert first == [block_split(b, CFG) for b in blocks]
    other = SplitConfig(block_tiles=4, buffer_tiles=1, fractions=(0.6, 0.2, 0.2), seed=4)
    assert first != [block_split(b, other) for b in blocks]
    counts = {s: first.count(s) for s in ("train", "val", "test")}
    assert counts["train"] > counts["val"] > 0 and counts["test"] > 0


def test_assignment_is_a_pure_function_of_location():
    """Growing the AOI never moves a tile: the result depends only on that tile's own bounds."""
    r0, c0 = ORIGIN
    small = {(r, c): spatial_split_for_bounds(cell_bounds(r, c, 21), CFG) for r in range(r0, r0 + 8) for c in range(c0, c0 + 8)}
    big = {(r, c): spatial_split_for_bounds(cell_bounds(r, c, 21), CFG) for r in range(r0 - 8, r0 + 16) for c in range(c0 - 8, c0 + 16)}
    assert all(big[k] == v for k, v in small.items())


def test_no_train_tile_within_buffer_of_val_or_test():
    r0, c0 = ORIGIN
    k = CFG.buffer_tiles
    for r, c in itertools.product(range(r0, r0 + 24), range(c0, c0 + 24)):
        split, _ = spatial_split_for_bounds(cell_bounds(r, c, 21), CFG)
        if split != "train":
            continue
        for dr, dc in itertools.product(range(-k, k + 1), repeat=2):
            assert block_split(block_of(r + dr, c + dc, CFG), CFG) == "train"


def test_val_and_test_tiles_are_never_trimmed():
    r0, c0 = ORIGIN
    for r, c in itertools.product(range(r0, r0 + 24), range(c0, c0 + 24)):
        base = block_split(block_of(r, c, CFG), CFG)
        split, _ = spatial_split_for_bounds(cell_bounds(r, c, 21), CFG)
        if base in ("val", "test"):
            assert split == base


def test_coarse_level19_tile_agrees_with_its_level21_cells():
    """A level-19 tile (4x4 level-21 cells) inherits its cells' split, or is buffer if they disagree."""
    cfg = SplitConfig(block_tiles=8, buffer_tiles=0, fractions=(0.6, 0.2, 0.2), seed=3)
    r19, c19 = canonical_cell(-121.89, 37.338, 19)
    for dr, dc in itertools.product(range(6), repeat=2):
        row, col = r19 + dr, c19 + dc
        split19, _ = spatial_split_for_bounds(cell_bounds(row, col, 19), cfg)
        fine = {spatial_split_for_bounds(cell_bounds(row * 4 + i, col * 4 + j, 21), cfg)[0] for i in range(4) for j in range(4)}
        if len(fine) == 1:
            assert split19 == fine.pop()
        else:
            assert split19 == "buffer"


def test_straddling_coarse_tile_is_buffer():
    cfg = SplitConfig(block_tiles=2, buffer_tiles=0, fractions=(0.5, 0.25, 0.25), seed=1)
    r19, c19 = canonical_cell(-121.89, 37.338, 19)
    found = False
    for dr, dc in itertools.product(range(10), repeat=2):
        row, col = r19 + dr, c19 + dc
        fine = {block_split(block_of(row * 4 + i, col * 4 + j, cfg), cfg) for i in range(4) for j in range(4)}
        if len(fine) > 1:
            assert spatial_split_for_bounds(cell_bounds(row, col, 19), cfg)[0] == "buffer"
            found = True
    assert found


def test_roles_and_strata():
    assert role_for("train", "val") == "val"
    assert role_for("train", "buffer") == "excluded"
    assert role_for("holdout", "train") == "holdout"
    assert role_for("excluded", "test") == "excluded"
    base = dict(vintage="v2026", year=2026, stem="21_1_1", bounds=(0, 0, 1, 1), block=(0, 0))
    assert eval_strata(TileRecord(role="holdout", spatial="test", **base)) == (
        "holdout/v2026", "holdout/pooled", "holdout_strict/v2026", "holdout_strict/pooled")
    assert eval_strata(TileRecord(role="holdout", spatial="train", **base)) == ("holdout/v2026", "holdout/pooled")
    assert eval_strata(TileRecord(role="train", spatial="train", **base)) == ()
    assert eval_strata(TileRecord(role="test", spatial="test", **base)) == ("test_id",)


def test_vintage_plan_validation():
    with pytest.raises(ValueError):
        VintagePlan(train=("a", "b"), holdout=("b",))
    plan = VintagePlan(train=("a",), holdout=("c",))
    assert (plan.role_of("a"), plan.role_of("c"), plan.role_of("z")) == ("train", "holdout", "excluded")


def test_manifest_from_synthetic_project(synthetic_project, tmp_path):
    params = load_params(synthetic_project)
    stats = SplitStats(params.split, params.plan)
    manifest = tmp_path / "splits.jsonl"
    n = write_split_manifest(iter_tile_records(params), manifest, stats)
    assert n == 3 * 12 * 12
    records = list(read_split_manifest(manifest))
    # Hold-out vintages never appear in train/val/test roles.
    assert all(r.role == "holdout" for r in records if r.vintage == "v2026")
    assert not any(r.role == "holdout" for r in records if r.vintage != "v2026")
    # The same location gets the same spatial split in every vintage.
    by_stem: dict[str, set[str]] = {}
    for r in records:
        by_stem.setdefault(r.stem, set()).add(r.spatial)
    assert all(len(v) == 1 for v in by_stem.values())
    assert not stats.block_conflicts
    report = stats.to_dict()
    assert report["gates_passed"], report["gate_failures"]
    assert set(report["by_stratum"]) >= {"val", "test_id", "holdout_strict/v2026", "holdout/pooled"}
    # Pixel stats came from the rasters: synthetic roads are 1/4 of every tile.
    total = sum(sum(r.pixels) for r in records)
    road_px = sum(r.pixels[1] for r in records)
    assert 0.15 < road_px / total < 0.3
    # Filtering on read.
    assert all(r.role == "val" for r in read_split_manifest(manifest, roles=["val"]))


def test_gate_fails_without_intersections():
    cfg = SplitConfig(min_intersections=5)
    stats = SplitStats(cfg, VintagePlan(train=("a",), holdout=("b",)))
    stats.add(TileRecord("a", 2020, "s1", (0, 0, 1, 1), "val", "val", (0, 0), intersection_instances=1))
    failures = stats.failures()
    assert any("val" in f and "intersection" in f for f in failures)
    assert any("test_id" in f for f in failures)
    assert any("holdout_strict/b" in f for f in failures)
    assert any("no training tiles" in f for f in failures)


def test_missing_imagery_is_excluded(tmp_path):
    from .conftest import make_dataset

    params_path = make_dataset(tmp_path, n=4)
    params = load_params(params_path)
    victim = next((params.vintages["v2024"].imagery_dir).glob("*.tif"))
    victim.unlink()
    records = [r for r in iter_tile_records(params, pixel_stats=False) if r.vintage == "v2024" and r.stem == victim.stem]
    assert records and records[0].role == "excluded" and records[0].note == "no_imagery"
