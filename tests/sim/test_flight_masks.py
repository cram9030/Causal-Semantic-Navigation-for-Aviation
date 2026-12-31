"""The network's masks over a flight: run at training scale, once per piece of ground, on held-out imagery only."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import box

from csnav.data.arcgis.models import Extent
from csnav.data.ground_truth.labels import PanopticClass
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.segmentation.config import EvalConfig, SplitConfig, load_params
from csnav.segmentation.splits import block_split, canonical_cell, cell_bounds
from csnav.sim.flight_masks import FrameMasks, SavedMasks
from csnav.sim.flight_prediction import GroundSegmenter, holdout_vintage, trained_share
from csnav.sim.frames import StreetIndex, TileMosaic, render_label_frame
from csnav.sim.segmenters import OracleSource
from csnav.trajectory.coverage import TileRef
from tests.scripts.test_visualize_slices import ROOT
from tests.sim.occluded import OccludedSource
from tests.sim.test_frames import _view, streets  # noqa: F401  (fixture)

LEVEL, ROAD, JUNCTION = 21, int(PanopticClass.ROAD), int(PanopticClass.INTERSECTION)
TILE = (45, 57)  # pixels: no even number either way, as in the real tiles


class Painted:
    """A stand-in network: reads each crop's true class and instance off its colors."""

    def __init__(self):
        self.shapes = []

    def infer(self, images, *_):
        out = []
        for im in images:
            self.shapes.append(im.shape[:2])
            semantic = np.select([im[..., 0] == 200, im[..., 0] == 150], [ROAD, JUNCTION], 0).astype(np.uint8)
            instance = im[..., 1].astype(np.int32)
            out.append(SimpleNamespace(semantic=semantic, instance=instance, scores=dict.fromkeys(set(np.unique(instance)) - {0}, 0.9)))
        return out


@pytest.fixture(scope="module")
def imagery(tmp_path_factory, streets):  # noqa: F811
    """Tiles under a ~60 m AGL frame and its neighbour, painted with each tile's own labels."""
    root = tmp_path_factory.mktemp("tiles")
    xmin, ymin, xmax, ymax = _view(height=110.0, d_east=0.0).footprint_wgs84().union(_view(height=110.0, d_east=20.0).footprint_wgs84()).bounds
    (r0, c0), (r1, c1) = canonical_cell(xmin, ymax, LEVEL), canonical_cell(xmax, ymin, LEVEL)
    for r in range(r0 - 2, r1 + 3):
        for c in range(c0 - 2, c1 + 3):
            b = cell_bounds(r, c, LEVEL)
            transform = from_bounds(*b, TILE[1], TILE[0])
            label = GroundTruthBuilder().rasterize(streets, TileRef(LEVEL, r, c, Extent(*b)), TILE[1], TILE[0], transform)
            red = np.select([label.semantic == ROAD, label.semantic == JUNCTION], [200, 150], 60)
            with rasterio.open(root / f"{LEVEL}_{r}_{c}.tif", "w", driver="GTiff", width=TILE[1], height=TILE[0], count=3,
                               dtype="uint8", crs="EPSG:4326", transform=transform) as dst:  # fmt: skip
                dst.write(np.stack([red, label.instance, red]).astype(np.uint8))
    return root


def _ground(imagery, model=None, **kw):
    return GroundSegmenter(model or Painted(), TileMosaic(imagery, LEVEL), EvalConfig(), SplitConfig(), **kw)


def test_the_masks_line_up_with_the_streets_in_the_camera(imagery, streets):  # noqa: F811
    model, view = Painted(), _view(height=110.0, yaw=25.0)
    masks, label = _ground(imagery, model).segment(view), render_label_frame(GroundTruthBuilder(), StreetIndex(streets), view)
    assert masks.covered_share == 1.0 and set(model.shapes) == {(46, 58)}  # always a tile's size: the training scale
    for cls in (ROAD, JUNCTION):
        got, true = masks.semantic == cls, label.semantic == cls
        assert (got & true).sum() / (got | true).sum() > 0.93
    seg = SavedMasks(masks).segment(label)
    # Roads run on across tiles as one instance, and each is known for what it is.
    assert set(seg.true_instance.values()) == {s.instance_id for s in label.segments}
    assert set(seg.scores) == set(np.unique(seg.instance).tolist()) - {0}


def test_ground_seen_before_is_not_predicted_again(imagery):
    model = Painted()
    ground = _ground(imagery, model)
    first = ground.segment(_view(height=110.0))
    seen = ground.predicted
    again = ground.segment(_view(height=110.0))
    assert ground.predicted == seen == len(model.shapes) and np.array_equal(first.instance > 0, again.instance > 0)
    ground.segment(_view(height=110.0, d_east=20.0))
    new = ground.predicted - seen
    assert 0 < new < 0.6 * seen
    alone = _ground(imagery).segment(_view(height=110.0, d_east=20.0))  # reuse changes nothing
    assert np.array_equal(ground.segment(_view(height=110.0, d_east=20.0)).semantic, alone.semantic)


def test_missing_imagery_shows_nothing(imagery, tmp_path):
    view = _view(height=110.0)
    none = _ground(tmp_path).segment(view)
    assert none.covered_share == 0.0 and not none.instance.any() and none.scores == {}
    kept = sorted(imagery.glob("*.tif"))
    for path in kept[: len(kept) // 2]:
        (tmp_path / path.name).symlink_to(path)
    half = _ground(tmp_path).segment(view)
    assert 0.2 < half.covered_share < 0.8 and half.instance.any()
    with pytest.raises(ValueError, match="tile_overlap"):
        _ground(tmp_path, tile_overlap=0.4)


def test_masks_are_kept_with_the_frame_they_belong_to(tmp_path):
    view = _view()
    masks = FrameMasks(np.ones(view.shape, np.uint8), np.full(view.shape, 7), {7: 0.5}, 0.75, 0.25)
    masks.save(tmp_path / "a" / "m.npz", view)
    back = FrameMasks.load(tmp_path / "a" / "m.npz", view)
    assert np.array_equal(back.instance, masks.instance) and back.scores == {7: 0.5}
    assert (back.covered_share, back.trained_share) == (0.75, 0.25)
    with pytest.raises(ValueError, match="another flight"):
        FrameMasks.load(tmp_path / "a" / "m.npz", _view(d_east=1.0))
    with pytest.raises(FileNotFoundError, match="predict_flight_masks"):
        FrameMasks.load(tmp_path / "b.npz", view)


def test_a_piece_of_a_road_is_not_a_false_positive(streets):  # noqa: F811
    label = render_label_frame(GroundTruthBuilder(), StreetIndex(streets), _view())
    broken = OccludedSource(OracleSource(), 1.0, 8, 30.0).segment(label)
    masks = FrameMasks(broken.semantic, broken.instance, broken.scores, 1.0, 0.0)
    shown = {i: t for i, t in broken.true_instance.items() if (broken.instance == i).any()}
    assert {i: t for i, t in SavedMasks(masks).segment(label).true_instance.items() if i in shown} == shown
    assert 0 in SavedMasks(masks, piece_min_inside=None).segment(label).true_instance.values()
    ghost = np.where((label.instance == 0) & (np.arange(label.instance.shape[1]) < 200), 1, 0)
    seg = SavedMasks(FrameMasks(ghost * ROAD, ghost, {1: 0.9}, 1.0, 0.0)).segment(label)
    assert seg.true_instance == {1: 0}


def test_only_held_out_imagery_is_accepted():
    params = load_params(ROOT / "params.yaml")
    assert holdout_vintage(params, params.vintages["v2026"].imagery_dir) == "v2026"
    with pytest.raises(ValueError, match="hold-out"):
        holdout_vintage(params, params.vintages["current"].imagery_dir)


def test_training_ground_is_counted():
    cfg = SplitConfig()
    r, c = canonical_cell(-121.89, 37.3385, LEVEL)
    b = cfg.block_tiles
    blocks = {block_split((r // b + i, c // b + j), cfg): (r // b + i, c // b + j) for i in range(9) for j in range(9)}

    def inner(block):  # the block without its outer cells: those next to a test block are never trained on
        x0, _, _, y1 = cell_bounds(block[0] * b + 1, block[1] * b + 1, LEVEL)
        _, y0, x1, _ = cell_bounds(block[0] * b + b - 2, block[1] * b + b - 2, LEVEL)
        return box(x0, y0, x1, y1).buffer(-1e-6)

    assert trained_share(inner(blocks["train"]), cfg) == 1.0 and trained_share(inner(blocks["test"]), cfg) == 0.0
    assert trained_share(inner(blocks["train"]), replace(cfg, fractions=(0.0, 0.5, 0.5))) == 0.0
