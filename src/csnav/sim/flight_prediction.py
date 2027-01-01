"""Runs the trained network over the ground a simulated flight sees.

The network was trained on native tiles, about 15 m of ground each. A camera
frame shows about 200 m, so running the network on the frame itself would show
it roads some 14 times smaller than in training. It runs on tile-sized crops of
the ground at native resolution instead, as for the feature map, and the
result is projected into the camera.

Crops lie on one fixed lattice, whatever frame asks for them: a tile, shifted by
fractions of a tile. Neighbouring frames and tracks see mostly the same ground,
so each crop is predicted once. Overlapping crops are merged by
`csnav.segmentation.windows.OverlapPrediction`, as in `predict_window`.

Frames: the lattice is WGS84 (canonical tile cells); masks end in camera pixels.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from rasterio.transform import Affine
from shapely.geometry import Polygon, box

from csnav.segmentation.config import EvalConfig, SegmentationParams, SplitConfig
from csnav.segmentation.splits import canonical_cell, cell_bounds, spatial_split_for_bounds
from csnav.segmentation.windows import OverlapPrediction, fill_seam_gaps, paste_nearest
from csnav.sim.flight_masks import FrameMasks
from csnav.sim.frames import CameraView, TileMosaic, ground_under_pixels, nearest_pixels


def holdout_vintage(params: SegmentationParams, imagery_dir) -> str:
    """The hold-out vintage whose imagery is in ``imagery_dir``; raises for any other imagery.

    On a vintage it was trained on, the network would look better than it is (CLAUDE.md, decision 8).
    """
    for name in params.plan.holdout:
        if params.vintages[name].imagery_dir.resolve() == imagery_dir.resolve():
            return name
    allowed = ", ".join(str(params.vintages[v].imagery_dir) for v in params.plan.holdout)
    raise ValueError(f"{imagery_dir} is not a hold-out vintage's imagery, so the network may have been trained on it. "
                     f"Set causal_model.solve_slices.imagery_dir to one of: {allowed}")  # fmt: skip


def _cells(polygon: Polygon, level: int) -> tuple[int, int, int, int]:
    """Canonical cells ``(row0, row1, col0, col1)``, inclusive, around a WGS84 polygon (degrees)."""
    xmin, ymin, xmax, ymax = polygon.bounds
    (r0, c0), (r1, c1) = canonical_cell(xmin, ymax, level), canonical_cell(xmax, ymin, level)
    return r0, r1, c0, c1


def trained_share(footprint: Polygon, split: SplitConfig) -> float:
    """Share of a WGS84 footprint's canonical cells (~15 m) that are training ground."""
    level = split.canonical_level
    r0, r1, c0, c1 = _cells(footprint, level)
    bounds = [cell_bounds(r, c, level) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    seen = [spatial_split_for_bounds(b, split)[0] == "train" for b in bounds if footprint.intersects(box(*b))]
    return float(np.mean(seen))


def _pack(a: np.ndarray, dtype: type) -> bytes:
    return zlib.compress(a.astype(dtype).tobytes(), 1)


@dataclass
class GroundSegmenter:
    """The network's masks over the ground, crop by crop.

    ``mosaic`` holds the native imagery, ``tile_overlap`` is the share
    neighbouring crops have in common and ``min_vote`` the share that must
    agree on a pixel (``causal_model.calibration``). 1 / (1 - ``tile_overlap``)
    must be a whole number of at least 2, so that crops repeat from tile to
    tile. ``predicted`` counts the crops the network ran on. Finished crops are
    kept compressed, well under a kilobyte for most.
    """

    model: object
    mosaic: TileMosaic
    thresholds: EvalConfig
    split: SplitConfig
    tile_overlap: float = 0.5
    min_vote: float = 0.5
    predicted: int = field(init=False, default=0)
    _done: dict[tuple[int, int], tuple[bytes, bytes, dict[int, float]] | None] = field(init=False, default_factory=dict)
    _cell_px: tuple[int, int] | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        steps = 1.0 / (1.0 - self.tile_overlap) if 0.0 < self.tile_overlap < 1.0 else 0.0
        if steps < 2 or abs(steps - round(steps)) > 1e-6:
            raise ValueError(f"tile_overlap must be 1/2, 2/3, 3/4, ... to predict a flight, got {self.tile_overlap}")
        self.steps = round(steps)

    def _shape(self, cells: tuple[int, int, int, int]) -> tuple[int, int] | None:
        """Pixels ``(rows, cols)`` per cell: a native tile's, rounded up to a whole number per lattice step."""
        if self._cell_px is None:
            r0, r1, c0, c1 = cells
            tiles = (self.mosaic.tile(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1))
            first = next((t for t in tiles if t is not None), None)
            if first is not None:
                self._cell_px = tuple(math.ceil(n / self.steps) * self.steps for n in first[0].shape[:2])
        return self._cell_px

    def _transform(self, row: float, col: float, shape: tuple[int, int]) -> Affine:
        """Pixel -> WGS84 degrees of a cell-sized crop whose top-left corner is at (fractional) cell ``row, col``."""
        xmin, ymin, xmax, ymax = cell_bounds(row, col, self.mosaic.level)
        return Affine((xmax - xmin) / shape[1], 0.0, xmin, 0.0, -(ymax - ymin) / shape[0], ymax)

    def _image(self, i: int, j: int, shape: tuple[int, int]) -> np.ndarray | None:
        """RGB of the crop at lattice position ``i, j``; ``None`` without any imagery. Missing tiles stay black."""
        row, col = i / self.steps, j / self.steps
        transform, image, covered = self._transform(row, col, shape), np.zeros((*shape, 3), np.uint8), np.zeros(shape, bool)
        for r in range(math.floor(row), math.ceil(row) + 1):
            for c in range(math.floor(col), math.ceil(col) + 1):
                tile = self.mosaic.tile(r, c)
                written = None if tile is None else paste_nearest(image, transform, tile[0], tile[1])
                if written is not None:
                    covered[written] = True
        if not covered.any():
            return None
        fill_seam_gaps(covered, image)
        return image

    def _run(self, wanted: list[tuple[int, int]], shape: tuple[int, int]) -> None:
        """Predict the crops not seen before."""
        todo = [at for at in wanted if at not in self._done]
        size, t = max(1, self.thresholds.batch_size), self.thresholds
        for k in range(0, len(todo), size):
            images = {at: self._image(*at, shape) for at in todo[k : k + size]}
            self._done.update(dict.fromkeys(images))
            images = {at: image for at, image in images.items() if image is not None}
            if not images:
                continue
            for at, p in zip(images, self.model.infer(list(images.values()), t.score_thresh, t.mask_thresh, t.overlap_thresh)):
                self._done[at] = (_pack(p.semantic, np.uint8), _pack(p.instance, np.int32), dict(p.scores or {}))
            self.predicted += len(images)

    def _crops(self, footprint: Polygon, cells: tuple[int, int, int, int]) -> Iterator[tuple[int, int]]:
        """Lattice positions of the crops inside ``cells`` that touch the footprint."""
        n, (r0, r1, c0, c1) = self.steps, cells
        for i in range(r0 * n, r1 * n + 1):
            for j in range(c0 * n, c1 * n + 1):
                xmin, ymin, xmax, ymax = cell_bounds(i / n, j / n, self.mosaic.level)
                if footprint.intersects(box(xmin, ymin, xmax, ymax)):
                    yield i, j

    def segment(self, view: CameraView) -> FrameMasks:
        """The masks of one camera frame."""
        footprint = view.footprint_wgs84()
        cells = _cells(footprint, self.mosaic.level)
        # one cell more on each side: the crops at the frame's edge get all their votes
        cells = (cells[0] - 1, cells[1] + 1, cells[2] - 1, cells[3] + 1)
        trained = trained_share(footprint, self.split)
        blank = np.zeros(view.shape, dtype=np.uint8)
        shape = self._shape(cells)
        if shape is None:
            return FrameMasks(blank, blank.astype(np.int32), {}, 0.0, trained)
        wanted = list(self._crops(footprint, cells))
        self._run(wanted, shape)
        rows, cols = (cells[1] - cells[0] + 1) * shape[0], (cells[3] - cells[2] + 1) * shape[1]
        merged = OverlapPrediction((rows, cols), self.min_vote)
        step = shape[0] // self.steps, shape[1] // self.steps
        for i, j in wanted:
            done = self._done[i, j]
            if done is not None:
                merged.add((i - cells[0] * self.steps) * step[0], (j - cells[2] * self.steps) * step[1],
                           np.frombuffer(zlib.decompress(done[0]), np.uint8).reshape(shape),
                           np.frombuffer(zlib.decompress(done[1]), np.int32).reshape(shape), done[2])  # fmt: skip
        semantic, instance, scores = merged.finish()
        xmin, _, _, ymax = cell_bounds(cells[0], cells[2], self.mosaic.level)
        _, ymin, xmax, _ = cell_bounds(cells[1], cells[3], self.mosaic.level)
        transform = Affine((xmax - xmin) / cols, 0.0, xmin, 0.0, -(ymax - ymin) / rows, ymax)
        out_semantic, out_instance, covered = blank.copy(), blank.astype(np.int32), np.zeros(view.shape, dtype=bool)
        for at, lon, lat in ground_under_pixels(view):
            r, c = nearest_pixels(transform, (rows, cols), lon, lat)
            _, has = self.mosaic.sample(lon, lat, footprint)
            has = has.reshape(lon.shape)
            covered[at] = has
            out_semantic[at], out_instance[at] = np.where(has, semantic[r, c], 0), np.where(has, instance[r, c], 0)
        kept = set(np.unique(out_instance).tolist()) - {0}
        return FrameMasks(out_semantic, out_instance, {i: s for i, s in scores.items() if i in kept}, float(covered.mean()), trained)
