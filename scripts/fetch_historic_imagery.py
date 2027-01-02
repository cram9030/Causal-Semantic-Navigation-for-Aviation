#!/usr/bin/env python3
"""Fetch San Jose DPW imagery tiles across *all* historic vintages for an AOI.

Phase 0 data collection: discovers every ``DPW_Imagery*`` service published
under the ``Imagery`` folder of geo.sanjoseca.gov (the current cached
basemap, ``DPW_ImageryCached``, plus every dated historic capture), fetches
the tiles covering the requested area of interest for each one, and saves the
server's bytes unchanged as ``<output-dir>/<service-name>/<level>_<row>_<col>``
plus ``.jpg`` or ``.png``. The caches are "MIXED", so the suffix comes from
each tile's content. Nothing is reprojected here: `csnav.data.imagery` does that
in memory when a tile is read, and takes the tile's position from its name. A
service whose published tile grid is not the one
`csnav.geometry.tile_grid` computes is therefore refused.

Training data for this project needs the full historic archive, not just the
newest imagery, so this script never limits itself to the most recent
service - every match returned by the catalog is fetched.

Re-running the same command resumes rather than re-downloading: a tile already
on disk, in either format, is skipped unless ``--overwrite`` is passed.

``--workers`` tiles are downloaded at a time. This is a public city server, so
keep that small. A request that fails with 429, 5xx or a broken connection is
retried a few times, waiting longer each time or as long as the server asks.

Before committing to a full run, each service's chosen level is sanity
checked with a small sample of tile requests spread across the AOI. Some
ArcGIS caches only generate tiles for part of an extent at their finest
zoom level (or not at all for a given AOI) - without this check, a level
with zero coverage would silently grind through every tile in the AOI as
individual 404s, which can take hours to fail. When no ``--level`` is
given, the default is *not* simply "the finest level" - it's the finest
level that the sample check finds any coverage for, probed from finest to
coarsest.

Example::

    uv run python scripts/fetch_historic_imagery.py \\
        --bbox -121.95 37.30 -121.85 37.36 \\
        --output-dir data/raw/dpw_imagery_native
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import requests
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.data.arcgis.catalog import ArcGISCatalog, DEFAULT_BASE_URL, extract_year  # noqa: E402
from csnav.data.arcgis.client import (  # noqa: E402
    ArcGISTileClient,
    detect_finest_covered_level,
    has_any_coverage,
)
from csnav.data.arcgis.models import Extent, TileInfo  # noqa: E402
from csnav.data.arcgis.projections import extent_4326_to_3857  # noqa: E402
from csnav.data.arcgis.tiles import (  # noqa: E402
    sample_tiles_covering_extent,
    tile_bounds,
    tile_count_covering_extent,
    tiles_covering_extent,
)
from csnav.data.imagery import NATIVE_SIGNATURES, check_native  # noqa: E402
from csnav.geometry.tile_grid import TILE_PX, tile_bounds_3857  # noqa: E402

logger = logging.getLogger("fetch_historic_imagery")

# How many tiles to sample when checking whether a level has any cached
# coverage at all for the AOI, before committing to a full run. Spread
# across the AOI rather than clustered, so a small sample can distinguish
# "nothing cached here" from "normal, scattered gaps" in seconds instead of
# requesting every one of what can be millions of tiles at a fine level.
COVERAGE_SAMPLE_SIZE = 25

#: Tries per tile, and the seconds waited after the first failure; the wait doubles each time.
MAX_ATTEMPTS = 5
BACKOFF_S = 1.0
MAX_WAIT_S = 60.0
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
#: How far (pixels) a service's own grid may be from `csnav.geometry.tile_grid`. 2011 is 6e-8 px away.
GRID_TOLERANCE_PX = 0.01


def _retry_wait_s(exc: requests.RequestException, attempt: int) -> float | None:
    """Seconds to wait before trying again after the ``attempt``-th failure (from 0); ``None`` to give up."""
    if attempt + 1 >= MAX_ATTEMPTS:
        return None
    wait_s = BACKOFF_S * 2**attempt * random.uniform(1.0, 1.5)  # spread out, so workers do not retry together
    if exc.response is not None:
        if exc.response.status_code not in RETRY_STATUS:
            return None
        asked = exc.response.headers.get("Retry-After", "")
        wait_s = max(wait_s, float(asked) if asked.isdigit() else 0.0)
    return min(wait_s, MAX_WAIT_S)


def _download(client: ArcGISTileClient, level: int, row: int, col: int) -> bytes:
    """One tile's bytes as the server sent them, retrying what may pass; the last error is raised."""
    attempt = 0
    while True:
        try:
            return client.fetch_tile_auto(level, row, col)
        except requests.RequestException as exc:
            wait_s = _retry_wait_s(exc, attempt)
            if wait_s is None:
                raise
            logger.debug("tile z%d/%d/%d: %s - trying again in %.1f s", level, row, col, exc, wait_s)
            time.sleep(wait_s)
            attempt += 1


def _fetch_one(client: ArcGISTileClient, dest: Path, level: int, row: int, col: int, overwrite: bool) -> str:
    """Fetch one tile into ``dest``; returns ``"written"``, ``"skipped"``, ``"missing"`` (404) or ``"failed"``."""
    stem = f"{level}_{row}_{col}"
    if not overwrite and any((dest / f"{stem}{suffix}").exists() for suffix in NATIVE_SIGNATURES):
        return "skipped"
    try:
        data = _download(client, level, row, col)
        suffix = check_native(data)  # ArcGIS can answer 200 with an error page: never store that as a tile
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            # No cached tile at this level/row/col - normal at fine zoom
            # levels where only part of the AOI has that much detail.
            logger.debug("no cached tile for %s z%d/%d/%d", dest.name, level, row, col)
            return "missing"
        logger.exception("failed to fetch %s tile z%d/%d/%d", dest.name, level, row, col)
        return "failed"
    except Exception:  # noqa: BLE001 - keep collecting the rest of the AOI
        logger.exception("failed to fetch %s tile z%d/%d/%d", dest.name, level, row, col)
        return "failed"

    # Write under a temp name and rename into place atomically, so a run
    # interrupted mid-write never leaves a partial file that a later resume
    # would mistake for a completed download.
    part = dest / f"{stem}.part"
    try:
        part.write_bytes(data)
        part.replace(dest / f"{stem}{suffix}")
    finally:
        part.unlink(missing_ok=True)
    for other in NATIVE_SIGNATURES.keys() - {suffix}:  # an --overwrite may change the format
        (dest / f"{stem}{other}").unlink(missing_ok=True)
    return "written"


def _in_parallel(fetch: Callable, items: Iterable, workers: int) -> Iterator[str]:
    """``fetch(item)`` for each item on ``workers`` threads, as they finish. Items are taken only as needed."""
    items = iter(items)
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = set()
    try:
        while True:
            while len(pending) < 2 * workers and (item := next(items, None)) is not None:
                pending.add(pool.submit(fetch, item))
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
    finally:
        pool.shutdown(cancel_futures=True)


def _check_grid(name: str, tile_info: TileInfo, level: int, aoi_3857: Extent) -> None:
    """Raise unless the service's tiles in the AOI (EPSG:3857) lie where `csnav.geometry.tile_grid` puts them.

    A stored tile carries no position but its name, so a service on another grid would be read out of place.
    """
    if (tile_info.rows, tile_info.cols) != (TILE_PX, TILE_PX):
        raise ValueError(f"{name}: serves {tile_info.cols} x {tile_info.rows} px tiles, expected {TILE_PX} x {TILE_PX}")
    resolution = tile_info.lod_for_level(level).resolution
    for row, col in sample_tiles_covering_extent(tile_info, level, aoi_3857, 4):
        b = tile_bounds(tile_info, level, row, col)
        ours = tile_bounds_3857(level, row, col)
        off_px = max(abs(x - y) for x, y in zip((b.xmin, b.ymin, b.xmax, b.ymax), ours, strict=True)) / resolution
        if off_px > GRID_TOLERANCE_PX:
            raise ValueError(f"{name}: level {level} is {off_px:.3g} px away from csnav.geometry.tile_grid; its tiles "
                             "cannot be stored without their position")  # fmt: skip


def fetch_service(
    ref,
    catalog: ArcGISCatalog,
    aoi_4326: Extent,
    output_dir: Path,
    level: int | None,
    overwrite: bool = False,
    coverage_sample_size: int = COVERAGE_SAMPLE_SIZE,
    skip_coverage_check: bool = False,
    levels_map: dict[str, int] | None = None,
    workers: int = 1,
) -> int:
    """Fetch one service's tiles touching the AOI (WGS84 degrees); returns how many were written."""
    service_url = catalog.service_rest_url(ref)
    client = ArcGISTileClient(service_url)
    meta = client.get_metadata()

    if not meta.supports_tiles:
        logger.warning("skipping %s: not a cached tile service", ref.full_name)
        return 0

    tile_info = meta.tile_info
    aoi_3857 = extent_4326_to_3857(aoi_4326)

    # `levels_map` (from --levels-file, keyed by ref.name - the same name
    # each vintage's output subfolder uses) pins each vintage to *its own*
    # finest covered level, not one shared value - see
    # scripts/discover_imagery_levels.py. A service missing from the map
    # (e.g. a vintage the catalog just added) falls back to this run's own
    # `level`/auto-detection rather than being skipped, so a stale map
    # degrades gracefully instead of silently dropping a new vintage.
    if levels_map is not None:
        if ref.name in levels_map:
            level = levels_map[ref.name]
        else:
            logger.warning(
                "%s: not in the pinned levels map - auto-detecting for this run; re-run "
                "scripts/discover_imagery_levels.py to pin it",
                ref.full_name,
            )

    if level is not None:
        target_level = level
        total = tile_count_covering_extent(tile_info, target_level, aoi_3857)
        if (
            not skip_coverage_check
            and total > 0
            and not has_any_coverage(client, tile_info, target_level, aoi_3857, coverage_sample_size)
        ):
            logger.error(
                "%s: level %d has no cached tiles anywhere in this AOI (sampled %d of "
                "%d tiles) - pick a different --level, or pass --skip-coverage-check if "
                "you believe this is a false negative. Levels this service has: %s",
                ref.full_name, target_level, min(total, coverage_sample_size),
                total, sorted(lod.level for lod in tile_info.lods),
            )
            return 0
    elif skip_coverage_check:
        # No level given and no check requested - fall back to the naive
        # "finest level" default, uncoverage-checked, as before this feature
        # existed.
        target_level = tile_info.max_level
        logger.warning(
            "%s: --skip-coverage-check set, using finest level %d without checking for "
            "coverage first",
            ref.full_name, target_level,
        )
    else:
        # The naive default would be "the finest level", but that's often
        # only cached for part of the AOI - or none of it, as at San Jose's
        # deepest levels. Probe from finest to coarsest and use the first
        # one with any sampled coverage instead. Only counts/samples are
        # computed per candidate level - never the full tile list - since a
        # level we end up rejecting can still cover a huge grid.
        target_level = detect_finest_covered_level(
            client, tile_info, aoi_3857, coverage_sample_size,
            on_level_rejected=lambda lod: logger.info(
                "%s: level %d (%.3f units/px) has no sampled coverage for this AOI, "
                "trying a coarser level",
                ref.full_name, lod.level, lod.resolution,
            ),
        )
        if target_level is None:
            logger.error("%s: no cached tiles found for this AOI at any level - skipping", ref.full_name)
            return 0

    _check_grid(ref.full_name, tile_info, target_level, aoi_3857)
    total = tile_count_covering_extent(tile_info, target_level, aoi_3857)
    resolution = tile_info.lod_for_level(target_level).resolution
    logger.info(
        "%s: fetching level %d (%.3f units/px), %d tile(s) in the AOI's grid - not every "
        "one is necessarily cached; missing individual tiles are expected and skipped, "
        "not an error",
        ref.full_name, target_level, resolution, total,
    )

    dest = output_dir / ref.name
    dest.mkdir(parents=True, exist_ok=True)

    counts = dict.fromkeys(("written", "skipped", "missing", "failed"), 0)
    tiles = tiles_covering_extent(tile_info, target_level, aoi_3857)
    with tqdm(total=total, desc=ref.name, unit="tile", leave=False) as progress:
        for outcome in _in_parallel(lambda rc: _fetch_one(client, dest, target_level, *rc, overwrite), tiles, workers):
            counts[outcome] += 1
            progress.update()
            progress.set_postfix(counts)
    written, skipped, missing, failed = counts.values()

    logger.info(
        "%s: wrote %d tiles, %d already downloaded, %d not cached at this level, %d failed (year=%s)",
        ref.full_name, written, skipped, missing, failed, extract_year(ref.name),
    )
    if failed:
        logger.error("%s: %d tile(s) failed and are not on disk - run the same command again to retry them",
                     ref.full_name, failed)  # fmt: skip
    if written == 0 and skipped == 0 and missing > 0 and failed == 0:
        logger.warning(
            "%s: every requested tile was missing at level %d - try a coarser --level "
            "(this service may only have deep-zoom coverage for part of the AOI)",
            ref.full_name, target_level,
        )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--base-url", default=DEFAULT_BASE_URL, help="ArcGIS REST services directory root"
    )
    parser.add_argument(
        "--name-contains", default="DPW_Imagery",
        help="substring used to match imagery service names (matches all historic vintages)",
    )
    parser.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--level", type=int, default=None,
        help=(
            "tile LOD level; defaults to the finest level the coverage check finds any "
            "cached tiles at for this AOI (see --coverage-sample-size)"
        ),
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="re-fetch tiles that are already on disk (default: skip them)",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="tiles downloaded at a time (default: 4); keep it small, this is a public server",
    )
    parser.add_argument(
        "--coverage-sample-size", type=int, default=COVERAGE_SAMPLE_SIZE,
        help=(
            "tiles to sample when checking a level has any cached coverage before "
            f"committing to a full run (default: {COVERAGE_SAMPLE_SIZE})"
        ),
    )
    parser.add_argument(
        "--skip-coverage-check", action="store_true",
        help=(
            "skip the coverage sample check entirely: with --level, fetch it "
            "unconditionally; without --level, fall back to the finest level "
            "unchecked"
        ),
    )
    parser.add_argument(
        "--levels-file", type=Path, default=None,
        help=(
            "YAML file (e.g. params.yaml) holding a per-service {service-name: level} map "
            "(see --levels-key) - pins each historic vintage to its own level rather than "
            "one shared --level. A service missing from the map falls back to --level / "
            "auto-detection for that run. Built by scripts/discover_imagery_levels.py."
        ),
    )
    parser.add_argument(
        "--levels-key", default="imagery.levels",
        help="dotted path to the {service-name: level} map within --levels-file (default: imagery.levels)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    pinned = args.output_dir.with_name(args.output_dir.name + ".dvc")
    if pinned.exists():
        parser.error(f"{args.output_dir} is a pinned archive ({pinned} records it): fetch into another directory")

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")

    levels_map = None
    if args.levels_file is not None:
        levels_map = _load_dotted_key(args.levels_file, args.levels_key)
        logger.info("loaded %d pinned level(s) from %s (%s)", len(levels_map), args.levels_file, args.levels_key)

    catalog = ArcGISCatalog(base_url=args.base_url)
    services = catalog.discover_imagery_services(name_contains=args.name_contains)
    if not services:
        logger.error("no imagery services matched %r under the catalog", args.name_contains)
        raise SystemExit(1)

    logger.info("found %d imagery service(s): %s", len(services), ", ".join(s.name for s in services))

    aoi = Extent(xmin=args.bbox[0], ymin=args.bbox[1], xmax=args.bbox[2], ymax=args.bbox[3], wkid=4326)

    total = 0
    for ref in tqdm(services, desc="services", unit="service"):
        total += fetch_service(
            ref, catalog, aoi, args.output_dir, args.level,
            overwrite=args.overwrite, coverage_sample_size=args.coverage_sample_size,
            skip_coverage_check=args.skip_coverage_check, levels_map=levels_map, workers=args.workers,
        )

    logger.info("done: %d tiles written across %d service(s)", total, len(services))


def _load_dotted_key(path: Path, dotted_key: str) -> dict[str, int]:
    """Resolve e.g. ``"imagery.levels"`` to a nested dict value inside a YAML file."""
    data = yaml.safe_load(path.read_text())
    for part in dotted_key.split("."):
        if not isinstance(data, dict) or part not in data:
            raise SystemExit(f"{dotted_key!r} not found in {path}")
        data = data[part]
    if not isinstance(data, dict):
        raise SystemExit(f"{dotted_key!r} in {path} is not a mapping (got {type(data).__name__})")
    return data


if __name__ == "__main__":
    main()
