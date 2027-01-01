#!/usr/bin/env python3
"""Rebuild ``san_jose_windows.json``: real calibration windows small enough to commit.

Needs the fetched data (``data/raw``, ``data/segmentation/splits.jsonl``); the
tests only need the JSON. For each block below it stores the window's WGS84
bounds, the exact pixel grid of every v2026 imagery tile over it (no pixels),
and the CSJ centerlines the label is built from, with only the attributes the
label reads. Run from the repository root::

    uv run python tests/fixtures/make_san_jose_windows.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from csnav.data.arcgis.streets import segment_geometry, segments_from_geojson  # noqa: E402
from csnav.geometry.tile_grid import tile_grid  # noqa: E402
from csnav.segmentation.config import load_params  # noqa: E402
from csnav.segmentation.splits import covered_cells, read_split_manifest  # noqa: E402
from csnav.segmentation.windows import cells_bounds, query_pad_degrees, window_cells  # noqa: E402

VINTAGE = "v2026"
MARGIN_CELLS = 1
KEEP = ("OBJECTID", "FOCWIDTH", "FULLNAME", "STREETMASTERID")
BLOCKS = {
    "cut_junction": (101722, 42314),  # N 4th / E St James: circle cut by the window's bottom edge
    "skewed_cross": (101726, 42311),  # W St John / N Market: legs not opposite each other; Sharks Way
    "dense_downtown": (101727, 42314),  # four junctions, an alley, 22 m and 5 m roads
    "split_widths": (101723, 42312),  # Devine / N 1st / N 2nd: widths change along a street
    "curved_road": (101726, 42312),  # W St John St bends (sagitta 12 % of its chord)
}


def main() -> None:
    seg = load_params(ROOT / "params.yaml")
    level = seg.split.canonical_level
    spec = seg.vintages[VINTAGE]
    raw = json.loads((ROOT / spec.streets_source).read_text(encoding="utf-8"))
    streets = segments_from_geojson(raw)
    cells = {name: window_cells(block, seg.split, MARGIN_CELLS) for name, block in BLOCKS.items()}
    tiles: dict[str, list] = {name: [] for name in BLOCKS}
    for rec in read_split_manifest(ROOT / "data/segmentation/splits.jsonl"):
        if rec.vintage != VINTAGE:
            continue
        r0, r1, c0, c1 = covered_cells(rec.bounds, level)
        for name, (wr0, wr1, wc0, wc1) in cells.items():
            if r0 <= wr1 and wr0 <= r1 and c0 <= wc1 and wc0 <= c1:
                grid = tile_grid(*map(int, rec.stem.split("_")))
                t = grid.transform
                tiles[name].append([t.a, t.c, t.e, t.f, grid.width, grid.height])
    windows = {}
    for name, block in BLOCKS.items():
        bounds = cells_bounds(cells[name], level)
        pad = query_pad_degrees(bounds)
        area = box(bounds[0] - pad, bounds[1] - pad, bounds[2] + pad, bounds[3] + pad)
        windows[name] = {
            "block": block,
            "bounds": bounds,
            "tiles": tiles[name],  # [pixel width deg, left lon, pixel height deg (<0), top lat, columns, rows]
            "streets": [
                {"object_id": s.object_id, "parts": s.parts, "attributes": {k: s.attributes.get(k) for k in KEEP}}
                for s in streets
                if segment_geometry(s).intersects(area)
            ],
        }
        print(name, len(tiles[name]), "tiles", len(windows[name]["streets"]), "streets")
    out = Path(__file__).with_name("san_jose_windows.json")
    out.write_text(json.dumps({"source": "City of San Jose Streets layer (open data); v2026 tile grids",
                               "windows": windows}, separators=(",", ":")) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
