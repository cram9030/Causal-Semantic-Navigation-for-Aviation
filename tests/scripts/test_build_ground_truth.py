"""End-to-end run of scripts/build_ground_truth.py against synthetic tiles + streets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import build_ground_truth as bgt  # noqa: E402

from csnav.data.ground_truth.labels import PanopticClass, PanopticLabel  # noqa: E402
from csnav.trajectory.manifest import ManifestBundle  # noqa: E402
from csnav.trajectory.trajectory import TrajectoryWindow  # noqa: E402
from csnav.trajectory.manifest import LandmarkManifest  # noqa: E402
from csnav.data.arcgis.models import Extent  # noqa: E402
from csnav.trajectory.coverage import TileRef  # noqa: E402
from shapely.geometry import box  # noqa: E402


def _run(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build_ground_truth", *argv])
    bgt.main()


BOUNDS = (-121.9008, 37.3300, -121.8992, 37.3316)
WIDTH, HEIGHT = 64, 64


def _write_imagery(path: Path, level: int, row: int, col: int) -> None:
    transform = from_bounds(*BOUNDS, WIDTH, HEIGHT)
    with rasterio.open(
        path / f"{level}_{row}_{col}.tif", "w", driver="GTiff", height=HEIGHT, width=WIDTH, count=3,
        dtype="uint8", crs="EPSG:4326", transform=transform,
    ) as dst:
        dst.write(np.zeros((3, HEIGHT, WIDTH), dtype="uint8"))


def _write_streets(path: Path) -> None:
    streets = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[BOUNDS[0], 37.3308], [BOUNDS[2], 37.3308]]},
                "properties": {"OBJECTID": 1, "WIDTH": 40.0},
            },
        ],
    }
    path.write_text(json.dumps(streets))


@pytest.fixture
def imagery_dir(tmp_path):
    directory = tmp_path / "imagery"
    directory.mkdir()
    _write_imagery(directory, 18, 100, 200)
    return directory


@pytest.fixture
def streets_geojson(tmp_path):
    path = tmp_path / "streets.geojson"
    _write_streets(path)
    return path


def test_build_ground_truth_rasterizes_every_tile_in_imagery_dir(tmp_path, imagery_dir, streets_geojson, monkeypatch):
    output_dir = tmp_path / "out"
    _run(
        ["--imagery-dir", str(imagery_dir), "--streets-geojson", str(streets_geojson), "--output-dir", str(output_dir)],
        monkeypatch,
    )
    assert (output_dir / "18_100_200.tif").exists()
    assert (output_dir / "18_100_200.json").exists()
    label = PanopticLabel.load(output_dir / "18_100_200.tif")
    assert label.segments


def test_build_ground_truth_skips_existing_unless_overwrite(tmp_path, imagery_dir, streets_geojson, monkeypatch):
    output_dir = tmp_path / "out"
    _run(
        ["--imagery-dir", str(imagery_dir), "--streets-geojson", str(streets_geojson), "--output-dir", str(output_dir)],
        monkeypatch,
    )
    first_mtime = (output_dir / "18_100_200.tif").stat().st_mtime_ns

    _run(
        ["--imagery-dir", str(imagery_dir), "--streets-geojson", str(streets_geojson), "--output-dir", str(output_dir)],
        monkeypatch,
    )
    assert (output_dir / "18_100_200.tif").stat().st_mtime_ns == first_mtime

    _run(
        [
            "--imagery-dir", str(imagery_dir), "--streets-geojson", str(streets_geojson),
            "--output-dir", str(output_dir), "--overwrite",
        ],
        monkeypatch,
    )
    # overwrite ran without error and the file still exists (content is deterministic, so mtime
    # alone isn't a reliable rewritten-vs-not signal on a fast filesystem).
    assert (output_dir / "18_100_200.tif").exists()


def test_build_ground_truth_restricts_to_manifest_tiles(tmp_path, streets_geojson, monkeypatch):
    imagery_dir = tmp_path / "imagery"
    imagery_dir.mkdir()
    _write_imagery(imagery_dir, 18, 100, 200)
    _write_imagery(imagery_dir, 18, 999, 999)  # not referenced by the manifest below

    tile_ref = TileRef(level=18, row=100, col=200, bounds=Extent(xmin=BOUNDS[0], ymin=BOUNDS[1], xmax=BOUNDS[2], ymax=BOUNDS[3]))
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
            "--imagery-dir", str(imagery_dir), "--streets-geojson", str(streets_geojson),
            "--output-dir", str(output_dir), "--manifest", str(manifest_path),
        ],
        monkeypatch,
    )
    assert (output_dir / "18_100_200.tif").exists()
    assert not (output_dir / "18_999_999.tif").exists()


def test_build_ground_truth_enriches_intersection_from_street_intersections_geojson(tmp_path, imagery_dir, monkeypatch):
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
            "--imagery-dir", str(imagery_dir), "--streets-geojson", str(streets_path),
            "--street-intersections-geojson", str(intersections_path), "--output-dir", str(output_dir),
        ],
        monkeypatch,
    )

    label = PanopticLabel.load(output_dir / "18_100_200.tif")
    intersection_segments = [s for s in label.segments if s.class_id == int(PanopticClass.INTERSECTION)]
    assert len(intersection_segments) == 1
    assert intersection_segments[0].name == "Test St & Cross St"
    assert intersection_segments[0].attributes["INTERSECTIONTYPE"] == "4 Leg"


def test_build_ground_truth_finds_a_junction_whose_other_road_misses_the_tiles_exact_bbox(
    tmp_path, imagery_dir, monkeypatch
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
        ["--imagery-dir", str(imagery_dir), "--streets-geojson", str(streets_path), "--output-dir", str(output_dir)],
        monkeypatch,
    )

    label = PanopticLabel.load(output_dir / "18_100_200.tif")
    intersection_segments = [s for s in label.segments if s.class_id == int(PanopticClass.INTERSECTION)]
    assert len(intersection_segments) == 1
    assert set(intersection_segments[0].intersection_segment_ids) == {"1", "2"}
    assert np.count_nonzero(label.semantic == int(PanopticClass.INTERSECTION)) > 0


def test_build_ground_truth_rejects_non_4326_imagery(tmp_path, streets_geojson, monkeypatch):
    imagery_dir = tmp_path / "imagery"
    imagery_dir.mkdir()
    transform = from_bounds(0, 0, 1000, 1000, WIDTH, HEIGHT)
    with rasterio.open(
        imagery_dir / "18_1_1.tif", "w", driver="GTiff", height=HEIGHT, width=WIDTH, count=3, dtype="uint8",
        crs="EPSG:3857", transform=transform,
    ) as dst:
        dst.write(np.zeros((3, HEIGHT, WIDTH), dtype="uint8"))

    output_dir = tmp_path / "out"
    with pytest.raises(ValueError):
        _run(
            [
                "--imagery-dir", str(imagery_dir), "--streets-geojson", str(streets_geojson),
                "--output-dir", str(output_dir),
            ],
            monkeypatch,
        )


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
