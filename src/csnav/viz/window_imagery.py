"""What the pages that show camera frames or native imagery share: JPEG encoding, class tints, a basemap that zooms past its tiles."""

from __future__ import annotations

import base64
import io
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from csnav.data.ground_truth.labels import PanopticClass

if TYPE_CHECKING:
    import folium

#: Deepest map zoom (basemaps are upscaled past their native levels; ~1 cm/px on screen).
MAX_ZOOM = 24
#: Tint of each class over a camera frame, RGB.
CLASS_TINTS = {PanopticClass.ROAD: (255, 230, 0), PanopticClass.INTERSECTION: (220, 0, 220)}


def encode_jpeg(image: np.ndarray, max_px: int | None = None, quality: int = 80) -> bytes:
    """``(H, W, 3)`` uint8 RGB as JPEG bytes, downsampled so its longest side is at most ``max_px`` pixels."""
    img = Image.fromarray(np.ascontiguousarray(image[..., :3]).astype(np.uint8))
    scale = 1.0 if max_px is None else min(1.0, max_px / max(img.size))
    if scale < 1.0:
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def jpeg_data_uri(image: np.ndarray, max_px: int | None = None) -> str:
    """`encode_jpeg` as a ``data:`` URI, for a page that must work offline."""
    return "data:image/jpeg;base64," + base64.b64encode(encode_jpeg(image, max_px)).decode("ascii")


def tint_classes(image: np.ndarray, semantic: np.ndarray, alpha: float) -> np.ndarray:
    """``image`` ``(rows, cols, 3)`` with the pixels of each class mixed with its `CLASS_TINTS`, as uint8. ``alpha`` is the tint's share."""
    out = image.astype(float)
    for cls, tint in CLASS_TINTS.items():
        mask = semantic == int(cls)
        out[mask] = (1.0 - alpha) * out[mask] + alpha * np.asarray(tint, dtype=float)
    return out.clip(0, 255).astype(np.uint8)


def deep_zoom_map(center: tuple[float, float], zoom: int) -> folium.Map:
    """The project basemap centred on ``(lat, lon)`` degrees, zoomable to `MAX_ZOOM` to inspect ~6 cm imagery."""
    import folium

    from csnav.viz.map_view import base_map

    fmap = base_map(center, zoom=zoom, include_imagery=True)
    fmap.options["max_zoom"] = MAX_ZOOM
    for child in fmap._children.values():
        if isinstance(child, folium.TileLayer):
            child.options["max_native_zoom"] = child.options.get("max_native_zoom") or child.options.get("max_zoom", 18)
            child.options["max_zoom"] = MAX_ZOOM
    return fmap
