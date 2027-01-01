#!/usr/bin/env python3
"""Rasterize CSJ street geometry into panoptic ground-truth labels, one per imagery tile.

Phase 2 (`docs/INTEGRATION_PLAN.md` §5): "rasterize ground-truth panoptic
labels using CSJ street geometry/widths over San Jose imagery tiles". For
each tile this writes a `csnav.data.ground_truth.PanopticLabel` - a 2-band
GeoTIFF (semantic class id, instance id) plus a JSON sidecar - under
``--output-dir``.

**No imagery is read.** A label depends on the streets and on where the tile
is, not on what was photographed there, so one label set serves every imagery
vintage with the same street snapshot and level. The pixel grid comes from
`csnav.geometry.tile_grid`, the same rule the imagery is reprojected with, so
labels and imagery line up pixel for pixel.

Two ways to choose which tiles get labeled:

* **``--bbox`` and ``--level`` - every tile touching the AOI**, the same tiles
  `scripts/fetch_historic_imagery.py` asks the server for. A tile the server
  has no imagery for gets a label too; ``make_splits`` marks it ``no_imagery``.
* **``--manifest`` - only the tiles a pinned `ManifestBundle` references**
  (`ManifestBundle.all_tiles()`). Narrows the run to one CONOPS/trajectory
  set's actual coverage - useful for a quick regional-sensitivity check
  without rasterizing the whole AOI.

Street geometry always comes from an archived GeoJSON pull
(``--streets-geojson``, e.g. written by ``scripts/fetch_csj_streets.py``),
never a live query - CSJ Streets refreshes weekly and ground truth for a
given imagery vintage should stay pinned to one street network. **This script never re-fetches that
file itself** - if ``fetch_csj_streets.py``'s own layer/filter defaults
change, an already-downloaded ``--streets-geojson`` is untouched until you
explicitly re-run it; pointing ``--overwrite`` here at a stale file just
re-rasterizes the same (stale) street data. See
``docs/phase2_ground_truth_rasterization.md``'s "Keeping a labels directory
in sync" section for the full fetch -> build -> visualize sequence.
Pairing older imagery with a matching
historic street snapshot (rather than today's network) is what
``fetch_csj_streets.py --historic-moment`` is for, where the live layer turns
out to support it - see `docs/phase2_ground_truth_rasterization.md`.

Example (every tile of the AOI)::

    uv run python scripts/build_ground_truth.py \\
        --bbox -121.895 37.335 -121.885 37.342 --level 21 \\
        --streets-geojson data/raw/csj_streets/aoi.geojson \\
        --output-dir data/ground_truth/streets_current_l21

Example (scoped to one pinned manifest bundle, for a sensitivity check)::

    uv run python scripts/build_ground_truth.py \\
        --streets-geojson data/raw/csj_streets/aoi.geojson \\
        --manifest data/manifests/san_jose_downtown.json \\
        --output-dir out/ground_truth_review/san_jose_downtown_r250
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from shapely.geometry import box
from shapely.strtree import STRtree

from csnav.data.arcgis.imagery_scheme import imagery_tiles_covering
from csnav.data.arcgis.intersections import (
    StreetIntersection,
    intersection_point,
    intersections_from_geojson,
)
from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.streets import (
    StreetSegment,
    segment_geometry,
    segments_from_geojson,
)
from csnav.data.ground_truth.rasterize import (
    BUFFER_PAD_M,
    DEFAULT_INTERSECTION_RADIUS_M,
    DEFAULT_INTERSECTION_SNAP_M,
    DEFAULT_WIDTH_M,
    GroundTruthBuilder,
)
from csnav.geometry.local_frame import LocalFrame
from csnav.geometry.tile_grid import tile_grid
from csnav.trajectory.coverage import TileRef
from csnav.trajectory.manifest import ManifestBundle

logger = logging.getLogger("build_ground_truth")

#: Safety factor applied to `rasterize.BUFFER_PAD_M` when deriving this
#: script's own candidate-query pad (`_query_pad_degrees` below). The
#: query is only a cheap STRtree prefilter; the exact clip/match happens
#: inside `rasterize()` itself against the tile's exact box (roads/
#: intersections) or `intersection_snap_m` (CSJ Street Intersections
#: points). Without a pad here, a street whose own geometry never crosses
#: a tile's exact box - but which is still the far side of a junction
#: whose circle reaches into that tile - would never even be handed to
#: `rasterize()` to consider, no matter how its own internal candidacy is
#: scoped; this was a real, confirmed cause of a derived intersection
#: missing from a tile its own circle plainly reached into. The pad is
#: derived from `BUFFER_PAD_M` (the actual meter margin `rasterize()` uses
#: internally) rather than a hand-picked degrees literal, so the two
#: margins can't silently drift back out of sync - a fixed-degrees
#: constant here had to be bumped once already for exactly that reason.
QUERY_PAD_SAFETY_FACTOR = 2.0


def _query_pad_degrees(tile: TileRef) -> float:
    """Degrees to pad ``tile``'s box by before the candidate STRtree query.

    Degrees-per-meter varies with latitude, so per `CLAUDE.md`'s WGS84/ENU
    rule this is computed via a `LocalFrame` anchored at the tile's own
    center, in meters (``BUFFER_PAD_M * QUERY_PAD_SAFETY_FACTOR``), and
    converted back to degrees - never a flat degrees constant guessed once
    and left to go stale as `BUFFER_PAD_M` or the AOI's latitude changes.
    """
    frame = LocalFrame.centered_on((tile.bounds.xmin, tile.bounds.ymin, tile.bounds.xmax, tile.bounds.ymax))
    pad_m = BUFFER_PAD_M * QUERY_PAD_SAFETY_FACTOR
    corner = frame.to_wgs84(pad_m, pad_m)
    return max(abs(corner.lat - frame.origin_lat), abs(corner.lon - frame.origin_lon))


def build_labels(
    tiles: Iterable[tuple[int, int, int]],
    segments: Sequence[StreetSegment],
    builder: GroundTruthBuilder,
    output_dir: Path,
    streets_source: str | None = None,
    street_intersections: Sequence[StreetIntersection] | None = None,
    overwrite: bool = False,
) -> dict[str, int]:
    """Write the label of every ``(level, row, col)`` in ``tiles``; returns the counts.

    ``tiles`` is consumed once, one tile at a time: each label is on disk
    before the next tile is asked for. ``segments`` are WGS84 centerlines.
    """
    tree = STRtree([segment_geometry(segment) for segment in segments])
    intersections_tree = None
    if street_intersections is not None:
        intersections_tree = STRtree([intersection_point(i) for i in street_intersections])

    counts = {"written": 0, "background_only": 0, "skipped_existing": 0}
    for level, row, col in tiles:
        if (output_dir / f"{level}_{row}_{col}.tif").exists() and not overwrite:
            counts["skipped_existing"] += 1
            continue
        grid = tile_grid(level, row, col)
        tile = TileRef(level=level, row=row, col=col, bounds=Extent(*grid.bounds))

        pad_deg = _query_pad_degrees(tile)
        query_box = box(
            tile.bounds.xmin - pad_deg, tile.bounds.ymin - pad_deg,
            tile.bounds.xmax + pad_deg, tile.bounds.ymax + pad_deg,
        )
        candidates = [segments[i] for i in tree.query(query_box)]

        intersection_candidates = None
        if intersections_tree is not None:
            intersection_candidates = [street_intersections[i] for i in intersections_tree.query(query_box)]

        label = builder.rasterize(
            candidates, tile, grid.width, grid.height, grid.transform,
            streets_source=streets_source,
            street_intersections=intersection_candidates,
        )
        label.save(output_dir)
        counts["written"] += 1
        counts["background_only"] += not label.segments
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--bbox", type=float, nargs=4, default=None, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"),
        help="area of interest, WGS84 degrees; needs --level",
    )
    parser.add_argument("--level", type=int, default=None, help="tile level, e.g. 21; needs --bbox")
    parser.add_argument("--streets-geojson", type=Path, required=True, help="archived CSJ Streets GeoJSON pull")
    parser.add_argument(
        "--street-intersections-geojson", type=Path, default=None,
        help="archived CSJ Street Intersections GeoJSON pull (scripts/fetch_csj_intersections.py) - "
        "optional; when given, a derived intersection close to one of these points is enriched with "
        "its real name/leg-count/traffic-control metadata (does not change where or how big an "
        "intersection is rasterized - see docs/phase2_ground_truth_rasterization.md)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=None,
        help="label only the tiles referenced by this pinned ManifestBundle JSON, instead of --bbox/--level",
    )
    parser.add_argument("--default-width-m", type=float, default=DEFAULT_WIDTH_M)
    parser.add_argument(
        "--intersection-radius-m", type=float, default=DEFAULT_INTERSECTION_RADIUS_M,
        help="floor for a derived intersection's radius - it also grows to half the widest "
        "intersecting road's width where that's bigger (default: %(default)s)",
    )
    parser.add_argument("--intersection-snap-m", type=float, default=DEFAULT_INTERSECTION_SNAP_M)
    parser.add_argument(
        "--overwrite", action="store_true", help="re-rasterize tiles even if their label already exists"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if args.manifest is not None and (args.bbox is not None or args.level is not None):
        parser.error("--manifest already names the tiles: leave out --bbox and --level")
    if args.manifest is None and (args.bbox is None or args.level is None):
        parser.error("pass --bbox and --level, or --manifest")

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")

    segments = segments_from_geojson(json.loads(args.streets_geojson.read_text(encoding="utf-8")))
    logger.info("loaded %d street segments from %s", len(segments), args.streets_geojson)

    street_intersections = None
    if args.street_intersections_geojson is not None:
        street_intersections = intersections_from_geojson(
            json.loads(args.street_intersections_geojson.read_text(encoding="utf-8"))
        )
        logger.info(
            "loaded %d street intersection(s) from %s", len(street_intersections), args.street_intersections_geojson
        )

    if args.manifest is not None:
        tiles = ((t.level, t.row, t.col) for t in ManifestBundle.load(args.manifest).all_tiles())
        logger.info("labeling the tiles referenced by manifest %s", args.manifest)
    else:
        tiles = imagery_tiles_covering(Extent(*args.bbox), args.level)
        logger.info("labeling the level-%d tiles covering %s", args.level, args.bbox)

    builder = GroundTruthBuilder(
        default_width_m=args.default_width_m,
        intersection_radius_m=args.intersection_radius_m,
        intersection_snap_m=args.intersection_snap_m,
    )

    counts = build_labels(
        tiles, segments, builder, args.output_dir,
        streets_source=str(args.streets_geojson),
        street_intersections=street_intersections,
        overwrite=args.overwrite,
    )
    logger.info(
        "done: wrote %d label(s) (%d background-only), %d already present",
        counts["written"], counts["background_only"], counts["skipped_existing"],
    )


if __name__ == "__main__":
    main()
