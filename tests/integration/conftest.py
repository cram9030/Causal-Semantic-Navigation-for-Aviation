"""A small project on the real San Jose window: labels, params and scenario around the committed imagery."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from csnav.data.arcgis.models import Extent
from csnav.segmentation.config import SplitConfig
from csnav.segmentation.splits import block_split

ROOT = Path(__file__).resolve().parents[2]
IMAGERY = ROOT / "tests" / "fixtures" / "san_jose_imagery"
VINTAGES = {"v2025": 2025, "v2026": 2026}  # trained on, held out
LABEL_SET = "streets_current_l21"  # one set of labels for both
#: Level-21 cells of the fixture: 10 x 10, i.e. 2 x 2 blocks of 4 cells and a one-cell ring.
ROWS, COLS = range(813815, 813825), range(338511, 338521)
BLOCK_TILES = 4


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_script(monkeypatch: pytest.MonkeyPatch, name: str, *argv: object) -> None:
    """Run ``scripts/<name>.py`` in this process with a command line, as ``dvc.yaml`` does."""
    monkeypatch.setattr(sys, "argv", [name, *map(str, argv)])
    assert load_script(name).main() in (None, 0)


def _split() -> dict:
    """Split settings whose four whole blocks include train, val and test (the first seed that does)."""
    blocks = [(r // BLOCK_TILES, c // BLOCK_TILES) for r in (ROWS[1], ROWS[5]) for c in (COLS[1], COLS[5])]
    for seed in range(1000):
        cfg = SplitConfig(block_tiles=BLOCK_TILES, buffer_tiles=1, fractions=(0.5, 0.25, 0.25), seed=seed)
        if {block_split(b, cfg) for b in blocks} == {"train", "val", "test"}:
            return {"block_tiles": BLOCK_TILES, "buffer_tiles": 1, "fractions": [0.5, 0.25, 0.25], "seed": seed,
                    "min_intersections": 1}  # fmt: skip
    raise RuntimeError("no seed gives all three splits")


def _scenario(root: Path) -> None:
    """The dev scenario's CONOPS on a ~60 m AGL flight that keeps every frame on the fixture's imagery."""
    raw = yaml.safe_load((ROOT / "configs/scenarios/san_jose_dev_block.yaml").read_text(encoding="utf-8"))
    start = {"lat": 37.3356, "lon": -121.8901, "height_m": 52.0, "time_s": 0.0}  # WGS84 ellipsoidal meters
    end = {"lat": 37.3359, "lon": -121.8897, "height_m": 52.0, "time_s": 2.0}
    raw["trajectory_set"].update(
        x0=start, trajectories=[{"id": "t_dev", "role": "primary", "waypoints": [start, end]}],
        transitions=[{"source": "x0", "target": "t_dev"}],
    )  # fmt: skip
    raw["conops"].update(tube_radius_m=15.0, transition_tube_radius_m=20.0, vertical_containment_m=5.0)
    raw["conops"]["camera"].update(image_width_px=512, image_height_px=368)
    (root / "scenario.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")


@pytest.fixture(scope="session")
def window_bounds() -> Extent:
    """WGS84 bounds (degrees) of the fixture's cells."""
    from csnav.segmentation.windows import cells_bounds

    return Extent(*cells_bounds((ROWS[0], ROWS[-1], COLS[0], COLS[-1]), 21), 4326)


@pytest.fixture(scope="session")
def review_dir(tmp_path_factory) -> Path:
    """Where the review pages go: ``CSNAV_REVIEW_DIR`` (CI uploads it) or a temporary directory."""
    path = Path(os.environ.get("CSNAV_REVIEW_DIR") or tmp_path_factory.mktemp("review")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="session")
def real_project(tmp_path_factory, window_bounds) -> Path:
    """The repository's own ``params.yaml``, cut down to the fixture, with labels built by the pipeline's script."""
    root = tmp_path_factory.mktemp("real_project")
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    streets = str(IMAGERY / "streets.geojson")
    params["ground_truth"]["label_sets"] = {LABEL_SET: {"streets_geojson": streets, "level": 21}}
    params["ground_truth"]["vintages"] = {
        key: {"imagery_dir": str(IMAGERY / key), "label_set": LABEL_SET, "year": year}
        for key, year in VINTAGES.items()
    }
    params["streets"]["output"] = streets
    params["lidar"]["output"] = str(IMAGERY / "dem.tif")
    seg = params["segmentation"]
    seg.update(train_vintages=["v2025"], holdout_vintages=["v2026"], split=_split())
    seg["model"]["input_size"] = 64
    seg["train"].update(epochs=1, batch_size=4, num_workers=0, canary_tiles=2, canary_every=1)
    seg["bootstrap"]["n"] = 50
    cm = params["causal_model"]
    cm["calibration"].update(map_windows_per_vintage=1, map_imagery_px=512)
    cm["sim"].update(scenario="scenario.yaml", n_tracks=3, dt_s=0.5)
    cm["sim"]["wander"].update(cross_track_sigma_m=3.0, vertical_sigma_m=1.0)
    cm["slice_view"].update(tracks=[0], every_n_slices=1, max_slices=4, imagery_dir=str(IMAGERY / "v2026"))
    cm["noise_sets"]["measured"] = str(ROOT / cm["noise_sets"]["measured"])
    cm["solve_slices"].update(compare_modes=True, tracks=[0, 1, 2], every_n_slices=1, max_slices=12, imagery_dir=str(IMAGERY / "v2026"),
                              occlusion={"broken_share": 0.5, "crowns": 3, "crown_radius_m": 3.0})  # fmt: skip
    cm["output"] = {"features_dir": "features", "sim_dir": "sim"}
    (root / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    _scenario(root)
    gt = params["ground_truth"]
    b, inset = window_bounds, 1e-7  # degrees (~1 cm): the window's edges also touch the tiles around it
    with pytest.MonkeyPatch.context() as mp:
        run_script(mp, "build_ground_truth", "--bbox", b.xmin + inset, b.ymin + inset, b.xmax - inset, b.ymax - inset,
                   "--level", 21, "--streets-geojson", streets, "--output-dir", root / gt["output_dir"] / LABEL_SET,
                   "--default-width-m", gt["default_width_m"], "--intersection-radius-m", gt["intersection_radius_m"],
                   "--intersection-snap-m", gt["intersection_snap_m"])  # fmt: skip
    return root
