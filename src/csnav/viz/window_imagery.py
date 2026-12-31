"""What every page showing a window's own native imagery needs: JPEG encoding and a basemap that zooms past its tiles."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import folium

#: Deepest map zoom (basemaps are upscaled past their native levels; ~1 cm/px on screen).
MAX_ZOOM = 24


def encode_jpeg(image: np.ndarray, max_px: int | None = None, quality: int = 80) -> bytes:
    """``(H, W, 3)`` uint8 RGB as JPEG bytes, downsampled so its longest side is at most ``max_px`` pixels."""
    img = Image.fromarray(np.ascontiguousarray(image[..., :3]).astype(np.uint8))
    scale = 1.0 if max_px is None else min(1.0, max_px / max(img.size))
    if scale < 1.0:
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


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
