"""The segmenter's masks over one stitched window, and their file.

The network runs on crops the size of a native tile, as it was trained:
once per tile, or on overlapping crops put to a vote
(`csnav.segmentation.windows.OverlapPrediction`). Masks are saved so that what is
measured on them can change without running the network again.

Frame: masks are on the window's north-up WGS84 pixel grid.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from rasterio.transform import Affine

from csnav.segmentation.windows import OverlapPrediction, StitchedPrediction, WindowGrid, crop_origins

if TYPE_CHECKING:
    from csnav.segmentation.config import EvalConfig

#: A tile as read: ``(H, W, 3)`` RGB and its pixel -> WGS84 degrees transform.
Tile = tuple[np.ndarray, Affine]


@dataclass(frozen=True)
class WindowMasks:
    """One window's prediction. ``covered`` marks the pixels that had imagery; the masks are 0 elsewhere.

    ``semantic`` holds class ids, ``instance`` instance ids (0 = none),
    ``scores`` each instance's confidence.
    """

    semantic: np.ndarray
    instance: np.ndarray
    scores: dict[int, float]
    covered: np.ndarray

    def save(self, path: str | Path) -> None:
        """Write a compressed ``.npz``."""
        ids = sorted(self.scores)
        np.savez_compressed(path, semantic=self.semantic.astype(np.uint8), instance=self.instance.astype(np.uint16),
                            covered=np.packbits(self.covered), score_ids=np.array(ids, dtype=np.int64),
                            scores=np.array([self.scores[i] for i in ids], dtype=np.float32))  # fmt: skip

    @classmethod
    def load(cls, path: str | Path) -> WindowMasks:
        """Read `save`'s file back."""
        with np.load(path) as raw:
            semantic = raw["semantic"]
            covered = np.unpackbits(raw["covered"], count=semantic.size).reshape(semantic.shape).astype(bool)
            scores = dict(zip(raw["score_ids"].tolist(), raw["scores"].tolist()))
            return cls(semantic, raw["instance"].astype(np.int32), scores, covered)


def native_tile_shape(grid: WindowGrid, tile: Tile) -> tuple[int, int]:
    """Rows and columns one native tile takes on the window's grid."""
    rgb, transform = tile
    return (round(rgb.shape[0] * transform.e / grid.transform.e), round(rgb.shape[1] * transform.a / grid.transform.a))


def predict_window(model, grid: WindowGrid, image: np.ndarray, covered: np.ndarray, tiles: Sequence[Tile],
                   thresholds: EvalConfig, tile_overlap: float, min_vote: float) -> WindowMasks:  # fmt: skip
    """Run ``model`` over a stitched window.

    ``image`` and ``covered`` come from `csnav.segmentation.windows.stitch_tiles` on
    ``tiles``. ``tile_overlap`` is the share neighbouring crops have in common
    (0: one crop per native tile) and ``min_vote`` the share that must agree on a pixel.
    """
    if tile_overlap > 0:
        stitched = OverlapPrediction(grid.shape, min_vote)
        shape = native_tile_shape(grid, tiles[0])
        rows, cols = (crop_origins(n, size, tile_overlap) for n, size in zip(grid.shape, shape))
        crops = [((r, c), image[r : r + shape[0], c : c + shape[1]]) for r in rows for c in cols]
    else:
        stitched = StitchedPrediction(grid)
        crops = [((transform,), rgb) for rgb, transform in tiles]
    batch = max(1, thresholds.batch_size)
    for i in range(0, len(crops), batch):
        chunk = crops[i : i + batch]
        preds = model.infer([rgb for _, rgb in chunk], thresholds.score_thresh, thresholds.mask_thresh,
                            thresholds.overlap_thresh)  # fmt: skip
        for (where, _), pred in zip(chunk, preds):
            stitched.add(*where, pred.semantic, pred.instance, dict(pred.scores or {}))
    semantic, instance, scores = stitched.finish()
    return WindowMasks(np.where(covered, semantic, 0).astype(semantic.dtype),
                       np.where(covered, instance, 0).astype(instance.dtype), dict(scores), covered)  # fmt: skip
