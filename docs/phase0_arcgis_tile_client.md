# Phase 0: ArcGIS tile client for DPW imagery

Phase 0 data collection needs aerial imagery tiles from San Jose's ArcGIS
Server (`geo.sanjoseca.gov`), specifically the `DPW_ImageryCached` service
and its historic counterparts. Tiles are stored exactly as the server sends
them, in its native EPSG:3857 (Web Mercator), and reprojected into EPSG:4326
when they are read (see "Stored as served, reprojected on read" below).

## Why discovery instead of a hardcoded service name

`DPW_ImageryCached` is the current/default cached basemap, but San Jose
publishes each imagery capture as its own service under the `Imagery`
folder (e.g. a service per flown year). Training data should draw from the
**full historic archive**, not just the newest layer, so
`csnav.data.arcgis.catalog.ArcGISCatalog.discover_imagery_services()` walks
the REST services directory recursively and returns every service matching
a name substring (default `DPW_Imagery`) instead of assuming one fixed URL.
That keeps the pipeline correct even if the exact set of historic service
names isn't known ahead of time, and it will keep picking up newly
published vintages without a code change.

## Module layout

```
src/csnav/data/arcgis/
├── models.py        # ServiceRef, TileInfo, LevelOfDetail, Extent, ServiceMetadata
├── projections.py    # EPSG:4326 <-> EPSG:3857 helpers (pyproj)
├── catalog.py         # ArcGISCatalog: recursive service discovery + historic-year extraction
├── tiles.py            # ArcGIS tileInfo-based tile bounds / row-col-for-extent math
├── imagery_scheme.py    # the services' tile scheme without a server: which tiles cover an area
├── client.py            # ArcGISTileClient: WMTS / /tile / /export, picks the best transport
└── reproject.py          # warp fetched tile bytes from EPSG:3857 to EPSG:4326 (rasterio)

src/csnav/geometry/tile_grid.py   # a tile's (level, row, col) -> its bounds and WGS84 pixel grid
src/csnav/data/imagery.py         # the reader: native tile or GeoTIFF -> RGB and transform
```

`scripts/fetch_historic_imagery.py` ties these together: discover every
matching service, fetch the tiles covering a bounding box for each one, and
save the server's bytes under `<output-dir>/<service-name>/`.

## Stored as served, reprojected on read

A tile is saved unchanged as `{level}_{row}_{col}.jpg` or `.png`. The caches
are "MIXED" format, so the suffix comes from the first bytes of each tile, not
from the metadata or the response header. Before it is saved, a tile must
decode to 256 x 256 pixels: ArcGIS can answer an error with status 200.

`csnav.data.imagery.read_tile` is the only reader. It takes the tile's position
from its name (`csnav.geometry.tile_grid`), reprojects it in memory with
`reproject_tile_to_4326`, and returns RGB plus the WGS84 transform: the same
pixels the project used to store as GeoTIFFs. It still reads `.tif` tiles as
they are. If one tile is stored more than once, `.jpg` wins over `.png`, and
both win over `.tif`.

- **A stored tile has no georeferencing**, so the fetch refuses a service whose
  published grid is more than 0.01 px from `tile_grid`.
- **Cost.** On one CPU core, with the 100 fixture tiles encoded as JPEG quality
  90, a native tile takes about 13 ms to load and a DEFLATE GeoTIFF of the same
  tile about 1.2 ms. They take 14 KB and 83 KB on disk; the server's own files
  may differ.
- **`data/raw/dpw_imagery/` holds the GeoTIFFs fetched before this.** It is a
  frozen archive that occlusion labeling still reads
  (`occlusion_labels.geotiff_dir`), because the hand labels' fingerprints cover
  those files' bytes. Nothing writes to it, and once `dvc add` has recorded it
  the fetch script refuses it as `--output-dir`.
  `scripts/compare_tile_storage.py` compares the archive with the native tiles,
  and per-vintage labels and splits with the shared ones, over every tile.

## Transport selection

`ArcGISTileClient.best_transport()` prefers, in order:

1. **`/tile/{level}/{row}/{col}`** - ArcGIS's native cached-tile resource,
   used whenever the service metadata includes a `tileInfo` block (i.e. it's
   a cached/tiled MapServer). This is preferred over WMTS because it
   addresses tiles with the *exact* level/row/col grid computed from the
   service's own `tileInfo` (see `tiles.tile_bounds`), so there's no risk of
   the WMTS `TileMatrix` identifiers not lining up with that grid.
2. **WMTS** - used when the service exposes `WMTS/1.0.0/WMTSCapabilities.xml`
   (checked with a lightweight probe request) but has no native tile cache,
   e.g. a dynamic MapServer with the WMTS capability enabled.
3. **`/export`** - dynamic image export, used when the service isn't
   pre-tiled and doesn't expose WMTS, or as a fallback for an arbitrary
   (non tile-aligned) bounding box via `fetch_export()` directly.

Earlier revisions of this client preferred WMTS first. In practice,
geo.sanjoseca.gov's WMTS `ResourceURL` template returned a 400 for tile
requests built from the MapServer's own tileInfo level/row/col - the WMTS
`TileMatrix` identifiers for a given `TileMatrixSet` aren't guaranteed to
equal the cache's level numbers, and this client doesn't parse the
`TileMatrixSet`'s own matrix definitions to translate between the two. The
native `/tile` resource has no such ambiguity, so it's tried first whenever
it's available.

## Reprojection

Tiles come back as raw PNG/JPEG bytes with no embedded georeferencing.
`reproject_tile_to_4326()` combines the tile's *known* bounds (computed from
the service's `tileInfo`, see `tiles.tile_bounds`) with the pixel data to
build a source raster in EPSG:3857, then warps it to EPSG:4326 with
`rasterio.warp.reproject`.

## 404s at the finest zoom level are expected, not a bug

ArcGIS cache generation only creates tiles that intersect actual source
imagery, especially at the deepest LODs - `tileInfo.lods` can list a level
(e.g. `DPW_ImageryCached2025`'s level 23, ~1.9cm/pixel) without every tile
in that level's theoretical row/col grid having been generated across the
whole service extent. Requesting one of those un-generated tiles returns a
plain `404`, not an error condition. `fetch_historic_imagery.py` treats a
404 from `/tile` as "not cached here" and skips it (logged at `DEBUG`,
counted separately from real failures); if *every* tile in an AOI comes
back 404 at the default (finest) level, that's a sign the service's
deep-zoom coverage doesn't reach that area - rerun with a coarser
`--level` to confirm.

## Running it

Normally run via DVC (`dvc repro fetch_imagery` - see the top-level
README's "Running the pipeline" section); the direct CLI is useful for a
one-off AOI or debugging:

```bash
uv run python scripts/fetch_historic_imagery.py \
    --bbox -121.95 37.30 -121.85 37.36 \
    --output-dir data/raw/dpw_imagery_native
```

This discovers every `DPW_Imagery*` service under the `Imagery` folder
(current + all historic vintages), fetches the tiles covering the bounding
box for each one, and writes them under
`data/raw/dpw_imagery_native/<service-name>/`.

| Flag | Required | Default | Description |
| --- | --- | --- | --- |
| `--bbox MINLON MINLAT MAXLON MAXLAT` | yes | - | Area of interest, as four floats in EPSG:4326 (lon/lat degrees). |
| `--output-dir PATH` | yes | - | Directory to write tiles into; one subfolder per discovered service, created if missing. |
| `--base-url URL` | no | `https://geo.sanjoseca.gov/server/rest/services` | Root of the ArcGIS REST services directory to search. |
| `--name-contains TEXT` | no | `DPW_Imagery` | Substring used to match service names under `Imagery` - matches every historic vintage whose name contains it (e.g. also matches `DPW_ImageryCached2025`), not just one exact name. |
| `--level N` | no | auto-detected (see below) | Tile LOD level to fetch, per that service's own `tileInfo`. Used as the fallback for any service not found in `--levels-file` (or for all services, if `--levels-file` isn't given). |
| `--levels-file PATH` | no | none | YAML file (e.g. `params.yaml`) holding a `{service-name: level}` map (see `--levels-key`) - pins each historic vintage to its own level instead of one shared `--level`. See "Pinning each vintage to its own level" below. |
| `--levels-key KEY` | no | `imagery.levels` | Dotted path to the `{service-name: level}` map within `--levels-file`. |
| `--workers N` | no | 4 | Tiles downloaded at a time (`imagery.workers` in `params.yaml`). Keep it small: it is a public city server. |
| `--overwrite` | no | off | Re-fetch a tile even if it is already on disk. Without it, a tile already on disk is skipped - see "Resuming a run" below. |
| `--coverage-sample-size N` | no | 25 | Tiles to sample when checking a level actually has cached coverage for the AOI before committing to a full run - see "Auto-detected level" below. |
| `--skip-coverage-check` | no | off | Skip that sample check entirely. With `--level`, fetches it unconditionally; without `--level`, falls back to the naive finest-level default, unchecked. |
| `-v`, `--verbose` | no | off | Enable DEBUG-level logging, including per-tile "not cached at this level" messages that are otherwise suppressed. |

### Auto-detected level

Without `--level`, the script does **not** just use the finest level - some
ArcGIS caches (San Jose's included) only generate tiles for part of an AOI
at their finest zoom, or none of it at all. Before committing to a full run,
it samples `--coverage-sample-size` tiles spread across the AOI at each
level, from finest to coarsest, and uses the first level with any sampled
coverage. This check is deliberately cheap (a handful of requests per
level, not the whole grid) so a level with zero coverage is skipped in
seconds instead of grinding through possibly millions of individual 404s
over several hours. Passing an explicit `--level` runs the same check
against just that level and stops with an error - rather than quietly
running for hours - if it finds no coverage; the error lists the levels the
service actually has, in case you meant a different one. This is a sample,
not an exhaustive check, so it's possible (if rare in practice) for it to
miss extremely sparse coverage - pass `--skip-coverage-check` to force that
`--level` through anyway if you suspect a false negative.

### Resuming a run

Re-running the same command skips any tile that already exists in
`<output-dir>/<service-name>/`, as `.jpg` or `.png`,
instead of re-downloading it - safe to interrupt (Ctrl-C) and
restart, or to rerun with a larger/overlapping `--bbox`. Each tile is written
to a temp file and renamed into place only once it's complete, so an
interrupted write never leaves a partial file that a later run would
mistake for a finished download. Pass `--overwrite` to force re-fetching
everything instead.

A request that fails with 429, a 5xx status or a broken connection is tried up
to 5 times. The wait starts at about a second and doubles, or is as long as the
server's `Retry-After` asks, at most a minute. A tile that still fails is
counted as failed and leaves no file; run the same command again to retry it.
**The script still exits 0 then**, so check its log for failures before relying
on the result.

Even at the auto-detected (or explicitly requested) level, ArcGIS only
generates cache tiles where source imagery actually exists, so it's normal
for *some* individual tiles within the AOI to still come back "not cached" -
that's different from the whole-level "no coverage at all" case the
coverage check screens out above. The script logs a per-service summary of
tiles written vs. not cached vs. failed either way.

Progress is shown live via a `tqdm` bar (services overall, plus a per-service
tile bar with running written/missing/failed counts) - useful since a large
AOI at a fine `--level` can mean fetching thousands of tiles.

### Pinning each vintage to its own level (`scripts/discover_imagery_levels.py`)

The DVC pipeline (`dvc.yaml`'s `fetch_imagery` stage) does **not** rely on
`--level`'s auto-detection at run time - it pins a `{service-name: level}`
map, `imagery.levels` in `params.yaml`, and passes
`--levels-file params.yaml` explicitly (`--levels-key` selects the dotted
key within that file, default `imagery.levels`; a service missing from the
map falls back to `--level`/auto-detection for that run rather than being
skipped). Two reasons this is pinned per vintage rather than left to
auto-detect, or pinned to one shared value:

- Auto-detection re-probes the live server on every run. Output filenames
  start with `<level>_<row>_<col>`, so if a rerun's live probe happens to land
  on a different level than an earlier run did, every already-downloaded
  tile becomes invisible to the "Resuming a run" skip check above under the
  new level's filename prefix - what looks like (and, over the network,
  actually is) a full re-download of data already on disk.
- Coverage genuinely differs by vintage, so no single shared level is
  right for all of them. In this project's AOI, every vintage has coverage
  at level 21 *except* `DPW_ImageryCached2011`, which only reaches 19.
  Pinning 21 globally would silently skip 2011 every time (`--level`'s
  coverage check rejects that one service and moves on, rather than
  failing the whole run - see the flag table above - so the omission is
  easy to miss); pinning 19 globally would fetch every other vintage at a
  needlessly coarse resolution just to accommodate the one outlier. Each
  vintage should get its own ceiling.

`scripts/discover_imagery_levels.py` probes every currently-discovered
vintage the same way `--level`'s auto-detection would (same underlying
`detect_finest_covered_level` in `csnav.data.arcgis.client`, so the two
never disagree) and pins each one's own finest-covered level - keyed by the
short service name that matches each vintage's output subfolder - into
`params.yaml`:

```bash
uv run python scripts/discover_imagery_levels.py \
    --bbox -121.95 37.30 -121.85 37.36
```

Re-run it (manually, not via `dvc repro` - writing to `params.yaml` from a
stage that reads `params.yaml` would be circular) whenever the AOI changes
or the catalog gains a new historic vintage, then run
`dvc repro fetch_imagery` as usual. Pass `--dry-run` to preview the table
without writing anything. The `imagery.levels` block in `params.yaml` is
fully machine-owned - a refresh replaces every entry (dropping a vintage no
longer in the catalog) rather than merging, so don't hand-edit entries
there. A vintage with *no* coverage at any level is left out of the map and
reported as a separate warning - no level pins that; it means that service
has nothing to fetch for this AOI regardless.

### Why an interrupted `dvc repro` doesn't lose downloaded tiles

`fetch_imagery`'s output in `dvc.yaml` is declared `persist: true`. Without
it, DVC's default stage behavior deletes a stage's declared outputs
*before* running its `cmd` on every rerun (`Stage.run` -> `remove_outs`) -
and a `dvc repro` after any interrupted run is a rerun, since DVC only
records a stage as done in `dvc.lock` once its `cmd` exits `0`. For a
resumable, many-hour download like this one, that default would delete the
whole output directory - including everything already downloaded - right
before the script even starts, which defeats "Resuming a run" above
entirely. `persist: true` tells DVC this output is managed incrementally by
the command itself, not something to clean before every run.

## Running the tests

```bash
uv sync --extra dev
uv run pytest
```
