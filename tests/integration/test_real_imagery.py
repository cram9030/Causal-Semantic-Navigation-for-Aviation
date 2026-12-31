"""The pipeline on real San Jose pixels (``tests/fixtures/san_jose_imagery/``).

Every other test paints its own tiles, so a tile grid, codec or georeferencing
problem that only real imagery has would pass them all. The segmentation model
here is the tiny random one: these tests show that the pipeline runs on real
tiles and that its geometry is right, not that segmentation is accurate.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml
from pyproj import CRS, Transformer

from csnav.data.ground_truth.labels import PanopticClass, PanopticLabel
from csnav.data.imagery import read_imagery_rgb
from csnav.geometry.camera import Attitude, Camera
from csnav.geometry.fov import FieldOfView
from csnav.segmentation.noise_priors import NoisePriors
from csnav.segmentation.splits import read_split_manifest
from csnav.segmentation.windows import fill_seam_gaps, paste_nearest, read_tile, window_grid
from csnav.sim.frames import TileMosaic, camera_view, render_imagery_frame
from csnav.trajectory.waypoints import Waypoint
from tests.geoid import needs_grid
from tests.integration.conftest import COLS, IMAGERY, ROWS, VINTAGES, run_script

#: One xdist worker (`--dist loadgroup`): the tests share a project and the review directory.
pytestmark = pytest.mark.xdist_group("real_imagery")

EXPECTED = Path(__file__).with_name("expected_labels.json")


def _tiles(vintage: str) -> list[Path]:
    return sorted((IMAGERY / vintage).glob("*.tif"))


def _slippy_bounds(level: int, row: int, col: int) -> tuple[float, float, float, float]:
    """WGS84 bounds (degrees) of a web-mercator tile from the closed-form formula, independent of ``csnav``."""
    n = 2**level

    def lat(r: int) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * r / n))))

    return col / n * 360 - 180, lat(row + 1), (col + 1) / n * 360 - 180, lat(row)


# --- georeferencing ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("vintage", VINTAGES)
def test_tiles_sit_where_their_names_say(vintage):
    paths = _tiles(vintage)
    assert len(paths) == len(ROWS) * len(COLS)
    for path in paths:
        level, row, col = map(int, path.stem.split("_"))
        with rasterio.open(path) as src:
            assert src.crs == CRS.from_epsg(4326)
            assert np.abs(np.subtract(src.bounds, _slippy_bounds(level, row, col))).max() < 1.5 * src.res[0]  # degrees
        assert read_imagery_rgb(path).std() > 2  # not a blank tile


@pytest.mark.parametrize("vintage", VINTAGES)
def test_the_ground_continues_across_tile_seams(vintage, window_bounds):
    """Neighbouring pixels differ no more across a seam than inside a tile, unless a tile is misplaced or flipped."""
    tiles = [read_tile(p) for p in _tiles(vintage)]
    b = window_bounds
    grid = window_grid((b.xmin, b.ymin, b.xmax, b.ymax), [(t.a, t.e) for _, t in tiles])
    image = np.zeros((*grid.shape, 3), dtype=np.uint8)
    covered = np.zeros(grid.shape, dtype=bool)
    for rgb, transform in tiles:
        covered[paste_nearest(image, grid.transform, rgb, transform)] = True
    covered = fill_seam_gaps(covered, image)
    assert covered.mean() > 0.995

    gray = image.astype(float).mean(axis=2)
    for axis, count in ((0, len(ROWS)), (1, len(COLS))):
        step = 4  # pixels: a seam may sit a pixel off, so compare across it with some room
        line = np.moveaxis(gray, axis, 0)
        diff = np.abs(line[step:] - line[:-step]).mean(axis=1)
        seams = [round(k * line.shape[0] / count) - step // 2 for k in range(1, count)]
        assert diff[seams].mean() < 1.35 * np.median(diff)


# --- labels -----------------------------------------------------------------------------------------------


def _label_summary(labels_dir: Path) -> dict[str, list[int]]:
    """Per tile: road pixels, intersection pixels, road instances, intersection instances."""
    out = {}
    for path in sorted(labels_dir.glob("*.tif")):
        label = PanopticLabel.load(path)
        classes = [s.class_id for s in label.segments]
        out[path.stem] = [int((label.semantic == c).sum()) for c in (PanopticClass.ROAD, PanopticClass.INTERSECTION)]
        out[path.stem] += [classes.count(c) for c in (PanopticClass.ROAD, PanopticClass.INTERSECTION)]
    return out


def test_labels_match_the_stored_result(real_project):
    """Rebuild ``expected_labels.json`` with ``python -m tests.integration.test_real_imagery <labels dir>``
    after a deliberate change to the labelling rules."""
    actual = _label_summary(real_project / "data/ground_truth/v2026")
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    assert actual.keys() == expected.keys()
    for stem, want in expected.items():
        got = actual[stem]
        assert got[2:] == want[2:], stem
        assert got[:2] == pytest.approx(want[:2], abs=20), stem  # a few edge pixels may move between GDAL versions


def test_labels_pass_the_ground_truth_checks(real_project, tmp_path, monkeypatch):
    for vintage in VINTAGES:
        run_script(monkeypatch, "check_ground_truth", "--labels-dir", real_project / "data/ground_truth" / vintage,
                   "--report", tmp_path / f"{vintage}.json")  # fmt: skip


# --- segmentation pipeline --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def segmented(real_project, review_dir) -> Path:
    """make_splits -> train (tiny model, 2 steps) -> evaluate -> noise priors -> calibrate_features."""
    root = real_project
    common = ("--params", root / "params.yaml", "--manifest", root / "splits.jsonl")
    checkpoint = root / "models/best.pt"
    with pytest.MonkeyPatch.context() as mp:
        run_script(mp, "make_splits", *common, "--stats", root / "split_stats.json")
        run_script(mp, "train_mask2former", *common, "--checkpoint-dir", root / "models", "--out-dir", root / "train",
                   "--tiny", "--epochs", 1, "--max-steps-per-epoch", 2, "--device", "cpu")  # fmt: skip
        run_script(mp, "evaluate_segmentation", *common, "--checkpoint", checkpoint, "--out-dir", root / "eval",
                   "--device", "cpu")  # fmt: skip
        run_script(mp, "build_noise_priors", "--params", root / "params.yaml", "--confusion-dir",
                   root / "eval/confusion", "--checkpoint", checkpoint, "--output", root / "priors.json")  # fmt: skip
        run_script(mp, "calibrate_features", *common, "--checkpoint", checkpoint, "--out-dir", review_dir / "features")
    return root


def test_no_place_is_both_trained_on_and_tested(segmented):
    records = list(read_split_manifest(segmented / "splits.jsonl"))
    assert len(records) == 200
    roles = {role: {r.stem for r in records if r.role == role} for role in ("train", "val", "test", "holdout")}
    assert all(roles.values())
    assert {r.vintage for r in records if r.role == "holdout"} == {"v2026"}
    strict = {r.stem for r in records if r.role == "holdout" and r.spatial == "test"}
    assert strict and not strict & roles["train"]


def test_training_and_priors_come_out_of_real_tiles(segmented):
    assert (segmented / "models/best.pt").stat().st_size > 0
    NoisePriors.load(segmented / "priors.json")


def test_stage_a_measures_true_widths_on_the_real_grid(segmented, review_dir):
    summary = json.loads((review_dir / "features/width_summary.json").read_text())
    assert summary["windows_per_vintage"].keys() == VINTAGES.keys()
    assert "windows_skipped" not in summary or not summary["windows_skipped"]
    with (review_dir / "features/road_errors.csv").open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["source"] == "gt"]
    assert rows
    assert (review_dir / "features/feature_map.html").stat().st_size > 100_000  # imagery is embedded


# --- simulated flight -------------------------------------------------------------------------------------


@needs_grid
def test_simulated_flight_over_real_pixels(real_project, review_dir, monkeypatch):
    """simulate_flights -> build_sim_manifests -> visualize_slices, with the real DEM and GEOID18 grid."""
    root, out = real_project, review_dir / "slices"
    params = ("--params", root / "params.yaml")
    run_script(monkeypatch, "simulate_flights", *params, "--output", root / "sim/tracks.parquet")
    run_script(monkeypatch, "build_sim_manifests", *params, "--output", root / "sim/manifests.json")
    run_script(monkeypatch, "visualize_slices", *params, "--map", out / "slices.html", "--summary", out / "summary.json")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["slices"] == 4
    assert summary["n2_recall"]["roads"] == 1.0  # the pinned manifest holds every road the camera sees
    assert summary["roads_observed"] > 0 and summary["false_positives"] == 0
    assert abs(summary["road_width_error"]["median"]) < 0.05
    assert summary["road_offset_residual_m"]["rms"] < 0.5
    page = (out / "slices.html").read_text(encoding="utf-8")
    assert len(re.findall("data:image/jpeg;base64,", page)) >= 4


@needs_grid
def test_solved_slices_over_real_pixels(real_project, review_dir, monkeypatch):
    """simulate_flights -> build_sim_manifests -> solve_slices on the real streets, with masks that make no error."""
    root, out = real_project, review_dir / "solved"
    raw = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
    raw["causal_model"]["solve_slices"]["segmenter"] = "oracle"
    (root / "oracle.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    params = ("--params", root / "oracle.yaml")
    run_script(monkeypatch, "simulate_flights", *params, "--output", root / "sim/tracks.parquet")
    run_script(monkeypatch, "build_sim_manifests", *params, "--output", root / "sim/manifests.json")
    run_script(monkeypatch, "solve_slices", *params, "--page", out / "inspector.html", "--errors", out / "errors.csv",
               "--traces", out / "traces.jsonl", "--summary", out / "summary.json")  # fmt: skip
    runs = json.loads((out / "summary.json").read_text())["runs"]
    assert {(run, name): s["slices"] for run, by in runs.items() for name, s in by.items()} == {
        (f"{noise}/{mode}", name): 12 for noise in ("expert", "measured") for mode in ("joint", "two_stage")
        for name in ("prediction", "updated")
    }  # fmt: skip
    best = runs["expert/joint"]["updated"]
    assert best["horizontal_m"]["median"] < 1.0
    assert best["ids_right"] >= 0.8
    with (out / "errors.csv").open(newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 12 * 4 * 2
    assert sum(1 for _ in (out / "traces.jsonl").open()) == 12 * 4
    page = (out / "inspector.html").read_text(encoding="utf-8")
    assert page.count("data:image/jpeg;base64,") == 12


@needs_grid
def test_the_network_flies(segmented, review_dir, monkeypatch):
    """... -> predict_flight_masks -> solve_slices with a network's own masks. This one is barely trained, so only
    that every slice is solved and shown is checked, not how well."""
    root, out = segmented, review_dir / "network"
    params = ("--params", root / "params.yaml")
    run_script(monkeypatch, "simulate_flights", *params, "--output", root / "sim/tracks.parquet")
    run_script(monkeypatch, "build_sim_manifests", *params, "--output", root / "sim/manifests.json")
    run_script(monkeypatch, "predict_flight_masks", *params, "--checkpoint", root / "models/best.pt", "--out-dir", root / "flight_masks")
    assert len(list((root / "flight_masks").glob("track_*/slice_*.npz"))) == 12
    run_script(monkeypatch, "solve_slices", *params, "--page", out / "inspector.html", "--summary", out / "summary.json")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["segmenter"] == "mask2former" and 0.0 <= summary["trained_ground_share_mean"] <= 1.0
    assert all(run["updated"]["slices"] == 12 for run in summary["runs"].values())
    assert "SYNTHETIC" not in (out / "inspector.html").read_text(encoding="utf-8")


def test_camera_frame_shows_the_pixels_under_it(window_bounds):
    """Each frame pixel equals a tile pixel at the ground point an independent PROJ projection gives."""
    b = window_bounds
    lat, lon = (b.ymin + b.ymax) / 2, (b.xmin + b.xmax) / 2
    camera = Camera(FieldOfView(horizontal_deg=60.0, vertical_deg=45.0), image_width_px=512, image_height_px=368)
    view = camera_view(camera, Waypoint(lat, lon, 52.0), Attitude(2.0, -1.0, 30.0), -8.4)  # ~60 m AGL
    rgb, covered = render_imagery_frame(TileMosaic(IMAGERY / "v2026", 21), view)
    assert covered.all()

    tangent_plane = CRS.from_proj4(f"+proj=ortho +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m")
    rng = np.random.default_rng(0)
    v, u = rng.integers(0, view.shape[0], 200), rng.integers(0, view.shape[1], 200)
    east, north = camera.pixel_to_ground(u.astype(float), v.astype(float), view.position_enu, view.attitude,
                                         view.ground_up)  # fmt: skip
    x, y = Transformer.from_crs(tangent_plane, "EPSG:4326", always_xy=True).transform(east, north)
    same = np.zeros(len(u), dtype=bool)
    for path in _tiles("v2026"):
        tile, transform = read_tile(path)
        rows, cols = np.floor((y - transform.f) / transform.e), np.floor((x - transform.c) / transform.a)
        for i in np.flatnonzero((rows >= 0) & (rows < tile.shape[0]) & (cols >= 0) & (cols < tile.shape[1])):
            r, c = int(rows[i]), int(cols[i])
            patch = tile[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2]  # within one ~5 cm pixel
            same[i] |= bool((patch == rgb[v[i], u[i]]).all(axis=-1).any())
    assert same.mean() > 0.98


if __name__ == "__main__":
    import sys

    EXPECTED.write_text(json.dumps(_label_summary(Path(sys.argv[1]))).replace("], ", "],\n") + "\n", encoding="utf-8")
