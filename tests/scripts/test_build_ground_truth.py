"""End-to-end run of scripts/build_ground_truth.py against synthetic streets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import build_ground_truth as bgt
from shapely.geometry import box

from csnav.data.arcgis.models import Extent
from csnav.data.ground_truth.labels import PanopticClass, PanopticLabel
from csnav.geometry.tile_grid import tile_grid
from csnav.trajectory.coverage import TileRef
from csnav.trajectory.manifest import (
    LandmarkManifest,
    ManifestBundle,
)
from csnav.trajectory.trajectory import TrajectoryWindow


def _run(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build_ground_truth", *argv])
    bgt.main()


ROW, COL = 101731, 42307
TILE = (18, ROW, COL)  # a real tile, near downtown San Jose
STEM = "_".join(map(str, TILE))
GRID = tile_grid(*TILE)
BOUNDS = GRID.bounds  # WGS84 degrees
MID_LAT = (BOUNDS[1] + BOUNDS[3]) / 2.0


def _aoi(bounds=BOUNDS, inset=1e-6) -> list[str]:
    """Arguments naming the tiles inside ``bounds`` (degrees): shrunk, because a shared edge touches the neighbours."""
    return ["--bbox", str(bounds[0] + inset), str(bounds[1] + inset), str(bounds[2] - inset), str(bounds[3] - inset),
            "--level", str(TILE[0])]  # fmt: skip


def _write_streets(path: Path) -> None:
    streets = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[BOUNDS[0], MID_LAT], [BOUNDS[2], MID_LAT]]},
                "properties": {"OBJECTID": 1, "WIDTH": 40.0},
            },
        ],
    }
    path.write_text(json.dumps(streets))


@pytest.fixture
def streets_geojson(tmp_path):
    path = tmp_path / "streets.geojson"
    _write_streets(path)
    return path


def test_build_ground_truth_rasterizes_every_tile_of_the_aoi(tmp_path, streets_geojson, monkeypatch):
    output_dir = tmp_path / "out"
    _run(
        [*_aoi(), "--streets-geojson", str(streets_geojson), "--output-dir", str(output_dir)],
        monkeypatch,
    )
    assert (output_dir / f"{STEM}.tif").exists()
    assert (output_dir / f"{STEM}.json").exists()
    label = PanopticLabel.load(output_dir / f"{STEM}.tif")
    assert label.segments


def test_build_ground_truth_skips_existing_unless_overwrite(tmp_path, streets_geojson, monkeypatch):
    output_dir = tmp_path / "out"
    _run(
        [*_aoi(), "--streets-geojson", str(streets_geojson), "--output-dir", str(output_dir)],
        monkeypatch,
    )
    first_mtime = (output_dir / f"{STEM}.tif").stat().st_mtime_ns

    _run(
        [*_aoi(), "--streets-geojson", str(streets_geojson), "--output-dir", str(output_dir)],
        monkeypatch,
    )
    assert (output_dir / f"{STEM}.tif").stat().st_mtime_ns == first_mtime

    _run(
        [
            *_aoi(), "--streets-geojson", str(streets_geojson),
            "--output-dir", str(output_dir), "--overwrite",
        ],
        monkeypatch,
    )
    # overwrite ran without error and the file still exists (content is deterministic, so mtime
    # alone isn't a reliable rewritten-vs-not signal on a fast filesystem).
    assert (output_dir / f"{STEM}.tif").exists()


def test_build_ground_truth_restricts_to_manifest_tiles(tmp_path, streets_geojson, monkeypatch):
    tile_ref = TileRef(*TILE, bounds=Extent(*BOUNDS))
    window = TrajectoryWindow(trajectory_id="t", index=0, start_distance=0.0, end_distance=100.0, start_time=0.0, end_time=10.0)
    manifest = LandmarkManifest(
        window=window, tube_radius=100.0, max_agl=300.0, ground_reach=0.0,
        envelope=tile_ref.bounds, footprint=box(*BOUNDS), candidate_roads=(), tiles=(tile_ref,),
    )
    bundle = ManifestBundle(trajectory_set_id="t", manifests=(manifest,))
    manifest_path = tmp_path / "bundle.json"
    bundle.save(manifest_path)

    output_dir = tmp_path / "out"
    _run(
        [
            "--streets-geojson", str(streets_geojson),
            "--output-dir", str(output_dir), "--manifest", str(manifest_path),
        ],
        monkeypatch,
    )
    assert [path.name for path in output_dir.glob("*.tif")] == [f"{STEM}.tif"]


def test_build_ground_truth_enriches_intersection_from_street_intersections_geojson(tmp_path, monkeypatch):
    center_lon = (BOUNDS[0] + BOUNDS[2]) / 2.0
    center_lat = (BOUNDS[1] + BOUNDS[3]) / 2.0
    crossing_streets = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[BOUNDS[0], center_lat], [BOUNDS[2], center_lat]]},
                "properties": {"OBJECTID": 1, "WIDTH": 40.0},
            },
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[center_lon, BOUNDS[1]], [center_lon, BOUNDS[3]]]},
                "properties": {"OBJECTID": 2, "WIDTH": 40.0},
            },
        ],
    }
    streets_path = tmp_path / "crossing_streets.geojson"
    streets_path.write_text(json.dumps(crossing_streets))

    intersections = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [center_lon, center_lat]},
                "properties": {"OBJECTID": 1, "INTNAME": "Test St & Cross St", "INTERSECTIONTYPE": "4 Leg"},
            },
        ],
    }
    intersections_path = tmp_path / "intersections.geojson"
    intersections_path.write_text(json.dumps(intersections))

    output_dir = tmp_path / "out"
    _run(
        [
            *_aoi(), "--streets-geojson", str(streets_path),
            "--street-intersections-geojson", str(intersections_path), "--output-dir", str(output_dir),
        ],
        monkeypatch,
    )

    label = PanopticLabel.load(output_dir / f"{STEM}.tif")
    intersection_segments = [s for s in label.segments if s.class_id == int(PanopticClass.INTERSECTION)]
    assert len(intersection_segments) == 1
    assert intersection_segments[0].name == "Test St & Cross St"
    assert intersection_segments[0].attributes["INTERSECTIONTYPE"] == "4 Leg"


def test_build_ground_truth_finds_a_junction_whose_other_road_misses_the_tiles_exact_bbox(
    tmp_path, monkeypatch
):
    # Real incident: a derived intersection was missing from a tile its
    # circle plainly reached into, because scripts/build_ground_truth.py's
    # own STRtree prefilter (tree.query(tile_box), the exact box) excluded
    # one of the two crossing roads before GroundTruthBuilder.rasterize()
    # ever got a chance to consider it - no amount of padding *inside*
    # rasterize() can recover a candidate the caller never handed it.
    center_lat = (BOUNDS[1] + BOUNDS[3]) / 2.0
    past_edge_lon = BOUNDS[2] + 0.00004  # ~3.5 m past this tile's east edge
    crossing_streets = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString", "coordinates": [[BOUNDS[0], center_lat], [past_edge_lon, center_lat]],
                },
                "properties": {"OBJECTID": 1, "WIDTH": 100.0},
            },
            {
                "type": "Feature",
                # Entirely east of this tile's own bbox - the old
                # tile_box-only STRtree query would have dropped this
                # before it ever reached rasterize().
                "geometry": {
                    "type": "LineString", "coordinates": [[past_edge_lon, BOUNDS[1]], [past_edge_lon, BOUNDS[3]]],
                },
                "properties": {"OBJECTID": 2, "WIDTH": 100.0},
            },
        ],
    }
    streets_path = tmp_path / "crossing_streets.geojson"
    streets_path.write_text(json.dumps(crossing_streets))

    output_dir = tmp_path / "out"
    _run(
        [*_aoi(), "--streets-geojson", str(streets_path), "--output-dir", str(output_dir)],
        monkeypatch,
    )

    label = PanopticLabel.load(output_dir / f"{STEM}.tif")
    intersection_segments = [s for s in label.segments if s.class_id == int(PanopticClass.INTERSECTION)]
    assert len(intersection_segments) == 1
    assert set(intersection_segments[0].intersection_segment_ids) == {"1", "2"}
    assert np.count_nonzero(label.semantic == int(PanopticClass.INTERSECTION)) > 0


@pytest.mark.parametrize("argv", [[], ["--bbox", "0", "0", "1", "1"], ["--level", "18"],
                                  ["--manifest", "m.json", "--level", "18"]])  # fmt: skip
def test_the_tiles_come_from_an_aoi_and_level_or_from_a_manifest(tmp_path, streets_geojson, monkeypatch, argv, capsys):
    with pytest.raises(SystemExit):
        _run(["--streets-geojson", str(streets_geojson), "--output-dir", str(tmp_path / "out"), *argv], monkeypatch)
    assert "--manifest" in capsys.readouterr().err


def test_labels_sit_on_the_grid_of_their_tile(tmp_path, streets_geojson, monkeypatch):
    output_dir = tmp_path / "out"
    _run([*_aoi(), "--streets-geojson", str(streets_geojson), "--output-dir", str(output_dir)], monkeypatch)
    with rasterio.open(output_dir / f"{STEM}.tif") as src:
        assert (src.width, src.height, src.transform) == (GRID.width, GRID.height, GRID.transform)
        assert src.crs.to_epsg() == 4326
    label = PanopticLabel.load(output_dir / f"{STEM}.tif")
    assert label.tile.bounds == Extent(*GRID.bounds)
    assert label.imagery_source is None  # no imagery was read


def test_tiles_are_consumed_one_at_a_time_in_a_single_pass(tmp_path):
    """At full-AOI scale there are hundreds of thousands of tiles: none may be collected before labels are written."""
    asked = []

    def tiles():
        for k in range(4):
            written = sorted(p.name for p in tmp_path.glob("*.tif"))
            assert written == [f"18_{ROW}_{COL + i}.tif" for i in range(k)], "a tile was read ahead"
            asked.append(k)
            yield 18, ROW, COL + k
        # A second pass over a generator would silently see nothing, so the counts below would not match.

    counts = bgt.build_labels(tiles(), [], bgt.GroundTruthBuilder(), tmp_path)
    assert asked == [0, 1, 2, 3]
    assert counts == {"written": 4, "background_only": 4, "skipped_existing": 0}


def test_query_pad_degrees_tracks_buffer_pad_m_instead_of_a_fixed_literal(monkeypatch):
    # PR #8 review comment: a hand-picked CANDIDATE_QUERY_PAD_DEG literal had
    # already needed a manual bump once to stay ahead of rasterize.BUFFER_PAD_M.
    # The pad is now derived from BUFFER_PAD_M itself, so doubling that margin
    # must double the resulting degree pad - not require a second hand edit here.
    tile = TileRef(level=18, row=1, col=1, bounds=Extent(xmin=BOUNDS[0], ymin=BOUNDS[1], xmax=BOUNDS[2], ymax=BOUNDS[3]))
    baseline = bgt._query_pad_degrees(tile)

    monkeypatch.setattr(bgt, "BUFFER_PAD_M", bgt.BUFFER_PAD_M * 2.0)
    doubled = bgt._query_pad_degrees(tile)

    # Not exactly 2x: the WGS84 ellipsoid projection isn't perfectly linear
    # over tens of meters, but it must track BUFFER_PAD_M, not stay fixed.
    assert doubled == pytest.approx(baseline * 2.0, rel=1e-3)


def test_query_pad_degrees_is_latitude_aware(monkeypatch):
    # A flat degrees constant is wrong at every latitude except the one it was
    # tuned for - a meter margin covers fewer degrees of longitude near the
    # equator than it does near a pole, so the same BUFFER_PAD_M must produce
    # a smaller longitude pad at low latitude than at high latitude.
    low_lat_tile = TileRef(level=18, row=1, col=1, bounds=Extent(xmin=-121.9008, ymin=0.0, xmax=-121.8992, ymax=0.0016))
    high_lat_tile = TileRef(level=18, row=1, col=1, bounds=Extent(xmin=-121.9008, ymin=79.0, xmax=-121.8992, ymax=79.0016))

    assert bgt._query_pad_degrees(high_lat_tile) > bgt._query_pad_degrees(low_lat_tile)
