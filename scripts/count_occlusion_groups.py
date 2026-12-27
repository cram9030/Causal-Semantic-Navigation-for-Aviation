#!/usr/bin/env python3
"""How many held-out windows and CSJ rows each occlusion group has, before any imagery is fetched.

Design: ``docs/occlusion_labeling.md``. Prints and writes, for the
``occlusion_labels.aoi`` in ``params.yaml``:

* the distribution of recorded curb-to-curb widths among the rows that would
  be counted, which is what the narrow/medium/wide cut-offs are chosen from;
* windows and rows per width class for each candidate pair of cut-offs, and how
  many windows must be opened, in sampling order, before every class has N;
* rows without a recorded width (in no class) and rows that lie mostly in the
  strip two neighbouring windows share;
* with ``--probe-imagery N``, for each hold-out vintage, how many of the first
  N windows have imagery at their centre and what a tile weighs. This requests
  N tiles per vintage and keeps none of them.

``--fetch-streets`` downloads the street snapshot first. It is pinned: an
existing file is never replaced, because labels are tied to it.

Example::

    uv run python scripts/count_occlusion_groups.py --params params.yaml \\
        --fetch-streets --probe-imagery 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
import yaml
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.data.arcgis.catalog import ArcGISCatalog  # noqa: E402
from csnav.data.arcgis.client import ArcGISTileClient  # noqa: E402
from csnav.data.arcgis.models import Extent, ServiceRef  # noqa: E402
from csnav.data.arcgis.reproject import reproject_tile_to_4326  # noqa: E402
from csnav.data.arcgis.streets import CSJStreetsClient, segments_from_geojson  # noqa: E402
from csnav.data.arcgis.tiles import tile_bounds, web_mercator_tile_info  # noqa: E402
from csnav.data.street_topology import StreetRules  # noqa: E402
from csnav.geometry import shapes  # noqa: E402
from csnav.occlusion_labels.config import WIDTH_CLASSES, OcclusionLabelConfig, width_class  # noqa: E402
from csnav.occlusion_labels.rows import StreetIndex, window_rows  # noqa: E402
from csnav.segmentation.config import load_params  # noqa: E402
from csnav.segmentation.windows import query_pad_degrees, windows_in_aoi  # noqa: E402

FOOT_M = 0.3048
#: "Windows to open" is reported for these numbers of windows per class.
TARGET_WINDOWS = (8, 30, 50)


def fetch_streets(cfg: OcclusionLabelConfig, streets: dict, output: Path) -> None:
    """Pin the street snapshot at ``output`` and record its origin beside it; refuses to replace one."""
    if output.exists():
        print(f"{output} exists: keeping the pinned snapshot")
        return
    if not streets["layer_url"]:
        raise SystemExit("streets.layer_url is empty in params.yaml: pin the CSJ Streets layer first")
    pad = query_pad_degrees(cfg.aoi)
    xmin, ymin, xmax, ymax = cfg.aoi
    bbox = Extent(xmin - pad, ymin - pad, xmax + pad, ymax + pad)
    client = CSJStreetsClient(streets["layer_url"], page_size=int(streets["page_size"]))
    segments = client.query(bbox=bbox, where=streets["where"])
    if not segments:
        raise SystemExit("the street server returned no rows for the labeling AOI")
    text = json.dumps({"type": "FeatureCollection", "features": [s.to_geojson_feature() for s in segments]})
    info = {
        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "layer_url": streets["layer_url"],
        "where": streets["where"],
        "bbox": [bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax],
        "rows": len(segments),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".source.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    part = output.with_name(output.name + ".part")
    part.write_text(text, encoding="utf-8")
    part.replace(output)
    print(f"wrote {output}: {len(segments)} rows")


def collect(sites, index: StreetIndex, rules: StreetRules, min_visible_m: float) -> tuple[list[list[dict]], list[int]]:
    """Per window, in sampling order: its counted rows, and its number of whole junctions."""
    windows, junctions = [], []
    earlier: dict[tuple[int, int], tuple] = {}
    for site in sites:
        found = window_rows(index.near(site.bounds), site.bounds, rules)
        r, c = site.block
        shared = [shapes.to_enu(box(*earlier[b]), found.frame)
                  for b in ((r + i, c + j) for i in (-1, 0, 1) for j in (-1, 0, 1)) if b in earlier]  # fmt: skip
        earlier[site.block] = site.bounds
        rows = []
        for row in found.rows:
            if row.visible_m < min_visible_m:
                continue
            fresh = row.visible
            for other in shared:
                fresh = fresh.difference(other)
            rows.append({"width_m": row.recorded_width_m, "repeat": fresh.length < 0.5 * row.visible_m})
        windows.append(rows)
        junctions.append(len(found.whole_junctions))
    return windows, junctions


def tabulate(windows: list[list[dict]], edges: tuple[float, float]) -> dict:
    """Windows and rows per width class for one pair of cut-offs, and windows to open per target."""
    per_window = [Counter(width_class(r["width_m"], edges) for r in rows) for rows in windows]
    classes = {}
    for name in WIDTH_CLASSES:
        counts = [c[name] for c in per_window if c[name]]
        classes[name] = {"windows": len(counts), "rows": sum(counts),
                         "rows_per_window": round(sum(counts) / len(counts), 2) if counts else 0.0}  # fmt: skip
    to_open = {}
    for target in TARGET_WINDOWS:
        opened, have = set(), Counter()
        for i, counts in enumerate(per_window):
            needed = [n for n in WIDTH_CLASSES if counts[n] and have[n] < target]
            if needed:
                opened.add(i)
                have.update(needed)
        to_open[target] = {"windows": len(opened), "reached": all(have[n] >= target for n in WIDTH_CLASSES)}
    return {"edges_m": list(edges), "classes": classes, "windows_to_open": to_open}


def probe(sites, seg, base_url: str, n: int) -> dict:
    """Centre tile of the first ``n`` windows in each hold-out vintage: is it there, and how big is it?"""
    level, half = seg.split.canonical_level, seg.split.block_tiles // 2
    info = web_mercator_tile_info(max_level=level)
    out = {}
    for vintage in seg.plan.holdout:
        name = Path(seg.vintages[vintage].imagery_dir).name
        client = ArcGISTileClient(ArcGISCatalog(base_url).service_rest_url(ServiceRef("Imagery", name, "MapServer")))
        status, sent, stored = Counter(), [], []
        with tempfile.TemporaryDirectory() as tmp:
            for site in sites[:n]:
                row, col = site.block[0] * seg.split.block_tiles + half, site.block[1] * seg.split.block_tiles + half
                try:
                    data = client.fetch_tile(level, row, col)
                except requests.HTTPError as exc:
                    if exc.response is None or exc.response.status_code != 404:
                        raise
                    status["missing"] += 1
                    continue
                tile = reproject_tile_to_4326(data, tile_bounds(info, level, row, col))
                if np.ptp(tile.data[:3], axis=(1, 2)).max() == 0:
                    status["blank"] += 1
                    continue
                status["ok"] += 1
                path = Path(tmp) / "tile.tif"
                tile.to_geotiff(path)
                sent.append(len(data))
                stored.append(path.stat().st_size)
        out[vintage] = {"service": name, "probed": min(n, len(sites)), **{k: status[k] for k in ("ok", "missing", "blank")},
                        "mean_download_bytes": float(np.mean(sent)) if sent else None,
                        "mean_stored_bytes": float(np.mean(stored)) if stored else None}  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--fetch-streets", action="store_true", help="download the street snapshot if there is none")
    parser.add_argument("--probe-imagery", type=int, default=0, metavar="N", help="request N tiles per hold-out vintage")
    parser.add_argument("--edges-m", type=float, nargs=2, action="append", default=[], metavar=("NARROW", "WIDE"),
                        help="another pair of width cut-offs (meters) to tabulate; repeatable")  # fmt: skip
    parser.add_argument("--output", type=Path, default=Path("out/occlusion_labels/group_counts.json"))
    args = parser.parse_args(argv)

    raw = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    seg = load_params(args.params)
    cfg = OcclusionLabelConfig.from_params(raw["occlusion_labels"])
    streets_path = args.params.resolve().parent / cfg.streets
    if args.fetch_streets:
        fetch_streets(cfg, raw["streets"], streets_path)
    if not streets_path.exists():
        raise SystemExit(f"{streets_path} not found: run again with --fetch-streets")

    sites = windows_in_aoi(cfg.aoi, seg.split, cfg.window_margin_cells, cfg.seed)
    if not sites:
        raise SystemExit("no whole test window lies inside occlusion_labels.aoi")
    index = StreetIndex(segments_from_geojson(json.loads(streets_path.read_text(encoding="utf-8"))))
    windows, junctions = collect(sites, index, StreetRules.from_params(raw["ground_truth"]), cfg.min_visible_m)

    rows = [r for w in windows for r in w]
    widths = np.array([r["width_m"] for r in rows if r["width_m"] is not None])
    result = {
        "windows": len(sites),
        "windows_with_rows": sum(bool(w) for w in windows),
        "rows": len(rows),
        "rows_without_width": len(rows) - len(widths),
        "rows_mostly_in_an_earlier_window": sum(r["repeat"] for r in rows),
        "whole_junctions": sum(junctions),
        "windows_with_whole_junctions": sum(j > 0 for j in junctions),
    }
    print(json.dumps(result, indent=2))
    if len(widths):
        feet = Counter((np.round(widths / FOOT_M) // 4 * 4).astype(int).tolist())
        result["width_histogram_ft"] = {f"{k}-{k + 4}": feet[k] for k in sorted(feet)}
        print("\nrecorded width, feet (meters): counted rows")
        for low in sorted(feet):
            print(f"  {low:3d}-{low + 4:<3d} ({low * FOOT_M:4.1f}-{(low + 4) * FOOT_M:4.1f} m) {feet[low]:5d}")
        candidates = [tuple(e) for e in args.edges_m]
        if cfg.width_class_edges_m is not None:
            candidates.insert(0, cfg.width_class_edges_m)
        thirds = tuple(round(float(q), 1) for q in np.quantile(widths, (1 / 3, 2 / 3)))
        if 0 < thirds[0] < thirds[1]:
            candidates.append(thirds)
        result["candidate_edges"] = [tabulate(windows, e) for e in dict.fromkeys(candidates)]
        for table in result["candidate_edges"]:
            print(f"\ncut-offs {table['edges_m'][0]} / {table['edges_m'][1]} m (the same in every vintage)")
            for name, t in table["classes"].items():
                print(f"  {name:7s} {t['windows']:4d} windows {t['rows']:5d} rows  {t['rows_per_window']} rows per window")
            for target, t in table["windows_to_open"].items():
                note = "" if t["reached"] else "  (not reached: windows run out)"
                print(f"  {target} windows per class: open {t['windows']} windows per vintage{note}")
    if args.probe_imagery > 0:
        result["imagery"] = probe(sites, seg, raw["imagery"]["base_url"], args.probe_imagery)
        tiles = (seg.split.block_tiles + 2 * cfg.window_margin_cells) ** 2
        print()
        for vintage, p in result["imagery"].items():
            print(f"{vintage}: of {p['probed']} windows probed, {p['ok']} have imagery, "
                  f"{p['missing']} missing, {p['blank']} blank")  # fmt: skip
            if p["ok"]:
                print(f"  one window: about {p['mean_download_bytes'] * tiles / 1e6:.1f} MB to download, "
                      f"{p['mean_stored_bytes'] * tiles / 1e6:.1f} MB on disk")  # fmt: skip
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
