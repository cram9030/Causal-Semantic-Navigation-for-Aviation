#!/usr/bin/env python3
"""Rebuild ``san_jose_imagery/``: one real San Jose window, pixels included, small enough to commit.

Needs the fetched data (``data/raw``); the tests only need the output. Writes,
for the ``dense_downtown`` window of ``san_jose_windows.json`` (10 x 10 level-21
cells, ~150 m of ground):

* ``v2025/`` and ``v2026/`` - every imagery tile, on its original WGS84 pixel
  grid, re-encoded as JPEG (quality 90): ~15 KB a tile instead of ~190 KB;
* ``streets.geojson`` - the CSJ centerlines that can reach the window;
* ``dem.tif`` - the 3DEP elevations (NAVD88 meters) around it.

Run from the repository root::

    uv run python tests/fixtures/make_san_jose_imagery.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import rasterio
from rasterio.windows import from_bounds
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from csnav.data.arcgis.streets import segment_geometry, segments_from_geojson  # noqa: E402
from csnav.segmentation.config import SplitConfig  # noqa: E402
from csnav.segmentation.windows import cells_bounds, query_pad_degrees, window_cells  # noqa: E402

OUT = Path(__file__).with_name("san_jose_imagery")
VINTAGES = {"v2025": "DPW_ImageryCached2025", "v2026": "DPW_ImageryCached2026"}
BLOCK = (101727, 42314)  # dense_downtown in make_san_jose_windows.py
LEVEL = 21


def main() -> None:
    cells = window_cells(BLOCK, SplitConfig(block_tiles=8, canonical_level=LEVEL), 1)
    r0, r1, c0, c1 = cells
    for key, service in VINTAGES.items():
        (OUT / key).mkdir(parents=True, exist_ok=True)
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                name = f"{LEVEL}_{row}_{col}.tif"
                with rasterio.open(ROOT / "data/raw/dpw_imagery" / service / name) as src:
                    data = src.read()
                    grid = {k: src.profile[k] for k in ("width", "height", "count", "dtype", "crs", "transform")}
                with rasterio.open(OUT / key / name, "w", driver="GTiff", compress="jpeg", photometric="ycbcr",
                                   jpeg_quality=90, **grid) as dst:  # fmt: skip
                    dst.write(data)

    bounds = cells_bounds(cells, LEVEL)
    pad = query_pad_degrees(bounds)
    area = box(bounds[0] - pad, bounds[1] - pad, bounds[2] + pad, bounds[3] + pad)
    raw = json.loads((ROOT / "data/raw/csj_streets/aoi.geojson").read_text(encoding="utf-8"))
    raw["features"] = [f for f in raw["features"]
                       if any(segment_geometry(s).intersects(area)
                              for s in segments_from_geojson({"type": "FeatureCollection", "features": [f]}))]  # fmt: skip
    (OUT / "streets.geojson").write_text(json.dumps(raw, separators=(",", ":")) + "\n", encoding="utf-8")

    with rasterio.open(ROOT / "data/raw/lidar/aoi_dem.tif") as src:
        margin = 0.001  # degrees (~100 m): room for wandering tracks
        w = from_bounds(bounds[0] - margin, bounds[1] - margin, bounds[2] + margin, bounds[3] + margin,
                        src.transform).round_offsets().round_lengths()  # fmt: skip
        profile = {"driver": "GTiff", "width": int(w.width), "height": int(w.height), "count": 1, "dtype": src.dtypes[0],
                   "crs": src.crs, "transform": src.window_transform(w), "nodata": src.nodata, "compress": "deflate"}  # fmt: skip
        with rasterio.open(OUT / "dem.tif", "w", **profile) as dst:
            dst.write(src.read(1, window=w), 1)
            dst.update_tags(**{k: v for k, v in src.tags().items() if k != "AREA_OR_POINT"})  # VERTICAL_CRS
    print(f"{bounds=} {len(raw['features'])} streets, {sum(1 for _ in OUT.rglob('*.tif')) - 1} tiles")


if __name__ == "__main__":
    main()
