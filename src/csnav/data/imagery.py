"""Reading fetched imagery GeoTIFFs as RGB arrays.

The one reader for imagery pixels: training, evaluation, simulated frames and
the review pages all use it, so the model sees exactly what a person reviews.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio


def read_imagery_rgb(imagery_path: Path) -> np.ndarray:
    """The first up-to-3 bands of an imagery GeoTIFF as an (H, W, 3) uint8 array, on the file's own pixel grid."""
    with rasterio.open(imagery_path) as src:
        band_count = min(src.count, 3)
        data = src.read(list(range(1, band_count + 1)))
    if data.shape[0] == 1:
        data = np.repeat(data, 3, axis=0)
    elif data.shape[0] == 2:
        data = np.concatenate([data, data[:1]], axis=0)
    if data.dtype != np.uint8:
        peak = float(data.max()) or 1.0
        data = (data.astype(np.float64) / peak * 255).astype(np.uint8)
    return np.moveaxis(data, 0, -1)
