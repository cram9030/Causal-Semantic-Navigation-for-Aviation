"""Stitched calibration windows for N3 Stage A (V5/V6): held-out ground larger than one tile.

Plan reference: ``docs/phase3_feature_extraction_plan.md`` §5 (F2) and §8 (V5, V6).

Why windows: a native imagery tile is 256 px at ~6 cm/px, about 15 m of
ground. A 20 m arterial or a 30 m intersection does not fit in one, so
Stage A on single tiles cuts every road at the tile edge (nothing left to
measure once border samples are excluded) and every intersection into
pieces (one ring per piece, with legs missing). The camera sees ~200 m. A
**window** is a stretch of ground at that scale, stitched from the tiles
that cover it:

* **Where.** One window per held-out spatial block (the split's canonical
  level-21 block, `csnav.segmentation.splits`), widened by
  ``margin_cells`` canonical cells on every side. The block must be a
  spatial ``test`` block, in every vintage (training vintages' test tiles
  and hold-out vintages' tiles alike: CLAUDE.md's hold-out-vintage x
  spatial-test rule). The ring around it lies in a neighbouring block; a
  train block's cells within ``buffer_tiles`` of a test block are
  ``buffer`` (never trained on), so with ``margin_cells <= buffer_tiles`` no
  pixel in a window was trained on. A window holding a ``train``-role tile
  anyway is rejected, not used. With the default 8-cell blocks and a
  1-cell ring a window is 10 x 10 cells, about 150 m at San Jose's
  latitude.
* **Which.** Blocks are ranked by a stable hash, the same in every vintage,
  and the lowest ``max_per_vintage`` per vintage are taken, so runs are
  reproducible and the vintages show the same ground where they all have
  imagery.
* **Overlap.** With ``causal_model.calibration.tile_overlap`` > 0 the model
  runs on overlapping crops of the stitched image, each the size of a native
  tile, and `OverlapPrediction` puts them to a vote, so one crop that misses
  a road no longer blanks it. `count_seam_breaks` measures how often a road
  is broken at the native tile seams compared with inside tiles.
* **Pixels.** A north-up WGS84 grid over the window's exact canonical-cell
  bounds at the finest member tile's resolution. Imagery and per-tile model
  output are pasted onto it by nearest-neighbour sampling of pixel centres
  (`paste_nearest`); predicted instances split by a tile seam are joined
  (`merge_seam_instances`). Tile bounds do not land exactly on the window
  grid, which leaves 1 px lines no tile covers; `fill_seam_gaps` closes them
  before anything is joined or blanked. Ground truth is **re-rasterized** over the
  whole window from the same CSJ street file and builder settings as the
  per-tile labels (`WindowGroundTruth`), so a road is one instance across
  the window, as in the per-tile labels' own construction.

Memory (CLAUDE.md's per-tile dataset rule): `select_windows` streams the
split manifest twice and keeps only bounded state - a heap of at most
``max_per_vintage`` blocks per vintage, then the `TileRecord` metadata of
the selected windows' tiles. Pixels are read one window at a time by the
caller.
"""

from __future__ import annotations

import heapq
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box
from shapely.strtree import STRtree

from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.streets import StreetSegment, segment_geometry, segments_from_geojson
from csnav.data.ground_truth.labels import PanopticClass, PanopticLabel
from csnav.data.ground_truth.rasterize import BUFFER_PAD_M, GroundTruthBuilder
from csnav.data.imagery import read_imagery_rgb
from csnav.geometry.local_frame import LocalFrame
from csnav.geometry.raster import equal_area_scale_m, pixel_jacobian_enu
from csnav.segmentation.config import SplitConfig
from csnav.segmentation.reference import WindowReference, build_reference
from csnav.segmentation.splits import (
    TileRecord,
    block_split,
    canonical_cell,
    cell_bounds,
    covered_cells,
    read_split_manifest,
    stable_fraction,
)
from csnav.trajectory.coverage import TileRef

#: Bounds tuple ``(min_lon, min_lat, max_lon, max_lat)`` in WGS84 degrees.
Bounds = tuple[float, float, float, float]

#: The street-candidate query is padded by this multiple of `BUFFER_PAD_M`,
#: matching `scripts/build_ground_truth.py`'s ``QUERY_PAD_SAFETY_FACTOR`` so a
#: window's label is built from the same candidate streets a tile's would be.
QUERY_PAD_SAFETY_FACTOR = 2.0


# ----------------------------------------------------------------------------- selection


@dataclass
class CalibrationWindow:
    """One stitched window: a held-out block plus a ring, in one vintage.

    ``block`` is the split block ``(block_row, block_col)``; ``cells`` the
    inclusive canonical-cell range ``(row0, row1, col0, col1)`` the window
    covers; ``bounds`` its exact WGS84 extent (degrees); ``rank`` the stable
    hash it was selected by; ``tiles`` the manifest records of every tile
    whose core overlaps it.
    """

    vintage: str
    block: tuple[int, int]
    cells: tuple[int, int, int, int]
    bounds: Bounds
    rank: float
    tiles: list[TileRecord] = field(default_factory=list)

    @property
    def key(self) -> str:
        """``<vintage>/block_<row>_<col>`` - stands in for a tile key in records and the map."""
        return f"{self.vintage}/block_{self.block[0]}_{self.block[1]}"

    @property
    def role(self) -> str:
        """The window's evaluation role: ``holdout`` for a hold-out vintage, else ``test``.

        Taken from the tiles in the window's own block (its ring may hold
        ``excluded`` buffer tiles of a neighbouring block).
        """
        roles = {t.role for t in self.tiles if t.block == self.block}
        return "holdout" if "holdout" in roles else "test"

    def has_training_tiles(self) -> bool:
        """Whether any member tile was a training tile (the window is then unusable)."""
        return any(t.role == "train" for t in self.tiles)


def window_cells(block: tuple[int, int], cfg: SplitConfig, margin_cells: int) -> tuple[int, int, int, int]:
    """Inclusive canonical-cell range ``(row0, row1, col0, col1)`` of ``block`` widened by ``margin_cells``."""
    b = cfg.block_tiles
    r0, c0 = block[0] * b - margin_cells, block[1] * b - margin_cells
    return r0, r0 + b - 1 + 2 * margin_cells, c0, c0 + b - 1 + 2 * margin_cells


def cells_bounds(cells: tuple[int, int, int, int], level: int) -> Bounds:
    """Exact WGS84 bounds (degrees) of an inclusive canonical-cell range."""
    r0, r1, c0, c1 = cells
    xmin, _, _, ymax = cell_bounds(r0, c0, level)
    _, ymin, xmax, _ = cell_bounds(r1, c1, level)
    return xmin, ymin, xmax, ymax


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1] and a[2] <= b[3] and b[2] <= a[3]


def check_margin(margin_cells: int, cfg: SplitConfig) -> None:
    """Raise unless a window ring of ``margin_cells`` canonical cells stays clear of trained-on tiles.

    Only the ``cfg.buffer_tiles`` cells around a test block are never trained on.
    """
    if not 0 <= margin_cells <= cfg.buffer_tiles:
        raise ValueError(
            f"margin_cells ({margin_cells}) must be in [0, segmentation.split.buffer_tiles={cfg.buffer_tiles}]: "
            "a wider ring could include tiles the segmenter trained on"
        )


def is_window_block(block: tuple[int, int], cfg: SplitConfig) -> bool:
    """Whether a split block may carry a window: spatial ``test`` blocks only."""
    return block_split(block, cfg) == "test"


def window_rank(block: tuple[int, int], seed: int) -> float:
    """A window's place in the selection order: a stable hash in [0, 1), the same in every vintage."""
    return stable_fraction(f"window:{block[0]}:{block[1]}", seed)


@dataclass(frozen=True)
class WindowSite:
    """Where a window lies, before any vintage or tile is involved. Fields as in `CalibrationWindow`."""

    block: tuple[int, int]
    cells: tuple[int, int, int, int]
    bounds: Bounds
    rank: float


def windows_in_aoi(aoi: Bounds, cfg: SplitConfig, margin_cells: int, seed: int) -> list[WindowSite]:
    """Every window that lies wholly inside ``aoi`` (WGS84 degrees), in selection order.

    The same blocks, ranking and margin rule as `select_windows`, but computed
    from location alone, so it needs no labels, imagery or split manifest.
    Growing the AOI adds windows without reordering the ones already there.
    Holds one small record per test block (hundreds at the pilot AOI), no tiles.
    """
    check_margin(margin_cells, cfg)
    xmin, ymin, xmax, ymax = aoi
    level = cfg.canonical_level
    r0, c0 = canonical_cell(xmin, ymax, level)
    r1, c1 = canonical_cell(xmax, ymin, level)
    b = cfg.block_tiles
    sites = []
    for block in ((br, bc) for br in range(r0 // b, r1 // b + 1) for bc in range(c0 // b, c1 // b + 1)):
        if not is_window_block(block, cfg):
            continue
        cells = window_cells(block, cfg, margin_cells)
        w = cells_bounds(cells, level)
        if w[0] >= xmin and w[1] >= ymin and w[2] <= xmax and w[3] <= ymax:
            sites.append(WindowSite(block, cells, w, window_rank(block, seed)))
    return sorted(sites, key=lambda site: (site.rank, site.block))


def earlier_neighbours(sites: Sequence[WindowSite]) -> dict[tuple[int, int], list[Bounds]]:
    """Per block, the bounds of the windows before it in ``sites`` that share ground with it."""
    seen: dict[tuple[int, int], WindowSite] = {}
    out = {}
    for site in sites:
        r, c = site.block
        near = (seen.get((r + i, c + j)) for i in (-1, 0, 1) for j in (-1, 0, 1))
        out[site.block] = [n.bounds for n in near if n is not None and _overlaps(n.cells, site.cells)]
        seen[site.block] = site
    return out


def select_windows(
    manifest: str | Path,
    cfg: SplitConfig,
    roles: Sequence[str],
    max_per_vintage: int,
    margin_cells: int = 1,
    seed: int = 0,
) -> list[CalibrationWindow]:
    """Pick calibration windows from a split manifest, streaming it twice.

    Pass 1 ranks every spatial-``test`` block that holds a tile with a role
    in ``roles`` (and imagery) by ``stable_fraction("window:<block>", seed)``,
    keeping the lowest ``max_per_vintage`` per vintage in a bounded heap.
    Pass 2 attaches to each selected window the records of the same vintage
    whose core cells (`covered_cells`) overlap it. Returns windows sorted by
    ``(vintage, rank)``; empty windows are dropped.

    ``margin_cells`` must not exceed ``cfg.buffer_tiles``, or the ring could
    reach trained-on tiles.
    """
    if "train" in roles:
        raise ValueError("calibration windows must not be built from training tiles")
    if max_per_vintage < 1:
        raise ValueError("max_per_vintage must be >= 1")
    check_margin(margin_cells, cfg)
    role_set = set(roles)

    # Pass 1: bounded max-heap (negated rank) of the best blocks per vintage.
    heaps: dict[str, list[tuple[float, tuple[int, int]]]] = {}
    members: dict[str, set[tuple[int, int]]] = {}
    for rec in read_split_manifest(manifest):
        if rec.role not in role_set or rec.note or not is_window_block(rec.block, cfg):
            continue
        chosen = members.setdefault(rec.vintage, set())
        if rec.block in chosen:
            continue
        rank = window_rank(rec.block, seed)
        heap = heaps.setdefault(rec.vintage, [])
        if len(heap) < max_per_vintage:
            heapq.heappush(heap, (-rank, rec.block))
            chosen.add(rec.block)
        elif rank < -heap[0][0]:
            _, evicted = heapq.heapreplace(heap, (-rank, rec.block))
            chosen.discard(evicted)
            chosen.add(rec.block)

    level = cfg.canonical_level
    windows: dict[tuple[str, tuple[int, int]], CalibrationWindow] = {}
    for vintage, heap in heaps.items():
        for neg_rank, block in heap:
            cells = window_cells(block, cfg, margin_cells)
            windows[(vintage, block)] = CalibrationWindow(vintage, block, cells, cells_bounds(cells, level), -neg_rank)

    # Pass 2: attach member tiles. A tile can sit in the ring of a neighbouring window too.
    b = cfg.block_tiles
    for rec in read_split_manifest(manifest):
        if rec.note or rec.vintage not in heaps:
            continue
        cells = covered_cells(rec.bounds, level)
        r0, r1, c0, c1 = cells
        for br in range((r0 - margin_cells) // b, (r1 + margin_cells) // b + 1):
            for bc in range((c0 - margin_cells) // b, (c1 + margin_cells) // b + 1):
                window = windows.get((rec.vintage, (br, bc)))
                if window is not None and _overlaps(cells, window.cells):
                    window.tiles.append(rec)

    return sorted((w for w in windows.values() if w.tiles), key=lambda w: (w.vintage, w.rank))


# ----------------------------------------------------------------------------- pixel grid

#: Seam join threshold (`merge_seam_instances`): shared contact over the
#: longer of the two instances' runs along the seam.
SEAM_MIN_CONTACT_FRACTION = 0.5

#: Widest blank line (pixels) between pasted tiles treated as a rounding gap
#: and filled (`fill_seam_gaps`). Real tiles' bounds do not land on the window
#: grid, so a destination pixel centre can fall between two neighbours; a
#: missing tile leaves a gap hundreds of pixels wide and is never filled.
MAX_SEAM_GAP_PX = 2


@dataclass(frozen=True)
class WindowGrid:
    """A north-up WGS84 pixel grid: ``transform`` maps pixel (col, row) to (lon, lat) degrees."""

    transform: Affine
    width: int
    height: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width


def window_grid(bounds: Bounds, resolutions: Sequence[tuple[float, float]]) -> WindowGrid:
    """Grid over WGS84 ``bounds`` at the finest of ``resolutions`` (``(deg/px lon, deg/px lat)`` pairs).

    The pixel size is adjusted slightly so a whole number of pixels spans the
    bounds exactly.
    """
    if not resolutions:
        raise ValueError("need at least one tile resolution")
    res_x = min(abs(r[0]) for r in resolutions)
    res_y = min(abs(r[1]) for r in resolutions)
    xmin, ymin, xmax, ymax = bounds
    width = max(1, round((xmax - xmin) / res_x))
    height = max(1, round((ymax - ymin) / res_y))
    transform = Affine((xmax - xmin) / width, 0.0, xmin, 0.0, -(ymax - ymin) / height, ymax)
    return WindowGrid(transform, width, height)


def _axis_map(n_dst: int, dst_origin: float, dst_step: float, src_origin: float, src_step: float, n_src: int):
    """Source index for each destination pixel centre along one axis, and the valid destination slice."""
    centres = dst_origin + (np.arange(n_dst) + 0.5) * dst_step
    idx = np.floor((centres - src_origin) / src_step).astype(np.int64)
    valid = np.flatnonzero((idx >= 0) & (idx < n_src))
    if valid.size == 0:
        return None, None
    return slice(int(valid[0]), int(valid[-1]) + 1), idx[valid[0] : valid[-1] + 1]


def paste_nearest(
    dst: np.ndarray, dst_transform: Affine, src: np.ndarray, src_transform: Affine
) -> tuple[slice, slice] | None:
    """Write ``src`` into ``dst`` by nearest-neighbour sampling at ``dst``'s pixel centres (in place).

    Both transforms map pixel (col, row) to WGS84 (lon, lat) degrees and must
    be north-up (no rotation terms): the mapping is then separable per axis
    and monotone, so the destination pixels ``src`` covers form one block.
    Trailing dimensions (e.g. RGB) are carried. Returns the destination
    ``(rows, cols)`` slices written, or ``None`` when the rasters do not overlap.
    """
    for t in (dst_transform, src_transform):
        if t.b != 0.0 or t.d != 0.0:
            raise ValueError("paste_nearest needs north-up transforms (no rotation)")
    cols, src_cols = _axis_map(dst.shape[1], dst_transform.c, dst_transform.a, src_transform.c, src_transform.a,
                               src.shape[1])  # fmt: skip
    rows, src_rows = _axis_map(dst.shape[0], dst_transform.f, dst_transform.e, src_transform.f, src_transform.e,
                               src.shape[0])  # fmt: skip
    if cols is None or rows is None:
        return None
    dst[rows, cols] = src[src_rows[:, None], src_cols[None, :]]
    return rows, cols


def fill_seam_gaps(covered: np.ndarray, *rasters: np.ndarray, max_gap_px: int = MAX_SEAM_GAP_PX) -> np.ndarray:
    """Fill hairline gaps between pasted tiles from the nearest covered pixel (``rasters`` in place).

    ``covered`` is the window's boolean coverage mask; ``rasters`` share its
    first two dimensions (image frame, pixels). An uncovered run no longer
    than ``max_gap_px`` along a column, then along a row, is copied from the
    nearer end of the run; runs reaching the window edge count too. The second
    pass also closes the pixels where a horizontal and a vertical gap cross.
    Longer runs (missing tiles) stay uncovered. Returns the updated coverage
    mask; ``covered`` itself is not modified.

    Left unfilled, a one-pixel gap blanked into a label cuts every road and
    junction it crosses in two, and the distance transform and skeleton then
    describe the pieces instead of the road.
    """
    covered = covered.copy()
    for axis in (0, 1):
        pos = np.argwhere(~covered)
        if not len(pos):
            break
        n = covered.shape[axis]
        far = max_gap_px + 1
        reach = {}  # steps to the nearest covered pixel (or the raster edge) each way, capped at `far`
        source = {}  # whether that stop is a covered pixel, i.e. has a value to copy
        for sign in (-1, 1):
            steps = np.full(len(pos), far)
            has_value = np.zeros(len(pos), dtype=bool)
            for k in range(max_gap_px, 0, -1):
                at = pos.copy()
                at[:, axis] += sign * k
                inside = (at[:, axis] >= 0) & (at[:, axis] < n)
                at[:, axis] = np.clip(at[:, axis], 0, n - 1)
                hit = covered[at[:, 0], at[:, 1]] & inside
                stop = hit | ~inside
                steps[stop] = k
                has_value[stop] = hit[stop]
            reach[sign], source[sign] = steps, has_value
        short = (reach[-1] + reach[1] - 1 <= max_gap_px) & (source[-1] | source[1])
        back = source[-1] & (~source[1] | (reach[-1] <= reach[1]))
        offset = np.where(back, -reach[-1], reach[1])[short]
        to = pos[short]
        frm = to.copy()
        frm[:, axis] += offset
        for raster in rasters:
            raster[to[:, 0], to[:, 1]] = raster[frm[:, 0], frm[:, 1]]
        covered[to[:, 0], to[:, 1]] = True
    return covered


def merge_seam_instances(
    semantic: np.ndarray,
    instance: np.ndarray,
    owner: np.ndarray,
    scores: dict[int, float] | None = None,
    min_contact_fraction: float = SEAM_MIN_CONTACT_FRACTION,
) -> tuple[np.ndarray, dict[int, float]]:
    """Join predicted instances that a tile seam split in two.

    ``semantic``/``instance`` are a stitched panoptic prediction (image frame,
    instance ids already unique across tiles); ``owner`` holds, per pixel,
    the index of the tile it was pasted from (-1 = uncovered). Two instances
    ``a`` (tile A) and ``b`` (tile B) are joined when they have the same
    non-background class and share a substantial stretch of the A|B seam:
    their 4-adjacent contact (pixel pairs) is at least
    ``min_contact_fraction`` of the longer of ``a``'s and ``b``'s own
    lengths along that seam. A road cut by the seam meets itself across its
    whole width on both sides (fraction ~1, also for a sliver where a road
    clips a tile corner: both runs are then short); a road that reaches the
    seam only at a corner, beside a different road crossing it, shares a
    few pixels of that road's long run and stays apart. Joins are transitive. Returns the relabelled instance raster
    (consecutive ids from 1) and each merged instance's score, the
    pixel-area-weighted mean of its parts' scores.
    """
    instance = instance.astype(np.int64)
    n = int(instance.max()) + 1 if instance.size else 1
    parent = np.arange(n)
    n_owner = int(owner.max()) + 2  # owners -1..max, shifted to 0..max+1

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seam_len: dict[tuple[int, int], int] = {}  # (instance, owner across the seam) -> pixel pairs on that seam
    contact: dict[tuple[int, int], int] = {}  # (instance a, instance b) -> pixel pairs touching across a seam
    for a, b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                 ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):  # fmt: skip
        oa, ob = owner[a], owner[b]
        seam = oa != ob
        if not seam.any():
            continue
        ia, ib = instance[a][seam], instance[b][seam]
        oa, ob = oa[seam].astype(np.int64) + 1, ob[seam].astype(np.int64) + 1
        for inst, other in ((ia, ob), (ib, oa)):
            keys, counts = np.unique(inst[inst > 0] * n_owner + other[inst > 0], return_counts=True)
            for key, count in zip(keys.tolist(), counts.tolist()):
                k = (key // n_owner, key % n_owner)
                seam_len[k] = seam_len.get(k, 0) + count
        sa, sb = semantic[a][seam], semantic[b][seam]
        sel = (ia > 0) & (ib > 0) & (sa == sb) & (sa != int(PanopticClass.BACKGROUND))
        if sel.any():
            lo, hi = np.minimum(ia[sel], ib[sel]), np.maximum(ia[sel], ib[sel])
            keys, counts = np.unique(lo * n + hi, return_counts=True)
            for key, count in zip(keys.tolist(), counts.tolist()):
                k = (key // n, key % n)
                contact[k] = contact.get(k, 0) + count

    # Each instance lies in one tile: its owner is that of any of its pixels.
    flat_inst, flat_owner = instance.ravel(), owner.ravel().astype(np.int64) + 1
    owner_of = np.zeros(n, dtype=np.int64)
    owner_of[flat_inst] = flat_owner
    for (x, y), count in contact.items():
        run = max(seam_len.get((x, int(owner_of[y])), 0), seam_len.get((y, int(owner_of[x])), 0))
        if run and count >= min_contact_fraction * run:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[max(rx, ry)] = min(rx, ry)

    roots = np.array([find(i) for i in range(n)])
    roots[0] = 0
    present = np.unique(roots[np.unique(instance)])
    present = present[present > 0]
    new_id = np.zeros(n, dtype=np.int64)
    new_id[present] = np.arange(1, present.size + 1)
    merged = new_id[roots][instance].astype(np.int32)

    area = np.bincount(instance.ravel(), minlength=n)
    weighted: dict[int, list[float]] = {}
    for old in np.flatnonzero(area[1:]) + 1:
        nid = int(new_id[roots[old]])
        acc = weighted.setdefault(nid, [0.0, 0.0])
        acc[0] += float((scores or {}).get(int(old), 1.0)) * area[old]
        acc[1] += area[old]
    return merged, {k: v[0] / v[1] for k, v in weighted.items() if v[1] > 0}


@dataclass
class StitchedPrediction:
    """Accumulates per-tile panoptic predictions onto a window grid (`add`), then joins seams (`finish`)."""

    grid: WindowGrid
    semantic: np.ndarray = field(init=False)
    instance: np.ndarray = field(init=False)
    owner: np.ndarray = field(init=False)
    _scores: dict[int, float] = field(init=False, default_factory=dict)
    _next_id: int = field(init=False, default=1)
    _tiles: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.semantic = np.zeros(self.grid.shape, dtype=np.uint8)
        self.instance = np.zeros(self.grid.shape, dtype=np.int64)
        self.owner = np.full(self.grid.shape, -1, dtype=np.int32)

    def add(self, transform: Affine, semantic: np.ndarray, instance: np.ndarray, scores: dict[int, float]) -> None:
        """Paste one tile's prediction (its own pixel grid, ``transform`` WGS84) with ids made window-unique."""
        inst = instance.astype(np.int64)
        offset = self._next_id - 1
        shifted = np.where(inst > 0, inst + offset, 0)
        written = paste_nearest(self.semantic, self.grid.transform, semantic.astype(np.uint8), transform)
        if written is None:
            return
        paste_nearest(self.instance, self.grid.transform, shifted, transform)
        self.owner[written] = self._tiles
        for iid, score in scores.items():
            self._scores[int(iid) + offset] = float(score)
        self._next_id += int(inst.max()) if inst.size else 0
        self._tiles += 1

    def finish(self) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
        """``(semantic, instance, scores)``: hairline gaps filled, then seam-split instances joined.

        The fill (`fill_seam_gaps`) comes first because `merge_seam_instances`
        only joins instances that touch: a blank line between two tiles would
        keep a road's halves apart.
        """
        fill_seam_gaps(self.owner >= 0, self.semantic, self.instance, self.owner)
        instance, scores = merge_seam_instances(self.semantic, self.instance, self.owner, self._scores)
        return self.semantic, instance, scores


def crop_origins(n: int, size: int, overlap: float) -> list[int]:
    """First pixel of each crop of ``size`` px along an axis of ``n`` px, neighbours sharing ``overlap`` of it.

    The last crop is moved back to end exactly at ``n``, so every pixel is covered.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if size >= n:
        return [0]
    step = max(1, round(size * (1.0 - overlap)))
    return [*range(0, n - size, step), n - size]


@dataclass
class OverlapPrediction:
    """Merges predictions of overlapping crops of one window (image frame, pixels).

    **Class.** Every crop covering a pixel has one vote; a pixel takes the
    class (road or intersection) with the most votes if at least ``min_vote``
    of the crops covering it chose it, else background. At 50 % overlap an
    interior pixel has four votes, so one crop that misses a road cannot cut it.

    **Instance.** Instances of the same class from two crops are one object
    when they agree on the ground both crops see (IoU at least ``min_iou``
    there); joins are transitive. A pixel takes the instance of the crop whose
    centre is nearest. A merged score is the pixel-area-weighted mean.
    """

    shape: tuple[int, int]
    min_vote: float = 0.5
    min_iou: float = 0.5
    _crops: list[tuple[int, int, np.ndarray, np.ndarray]] = field(init=False, default_factory=list)
    _scores: dict[int, float] = field(init=False, default_factory=dict)
    _next_id: int = field(init=False, default=1)

    def add(self, row: int, col: int, semantic: np.ndarray, instance: np.ndarray, scores: dict[int, float]) -> None:
        """One crop's prediction, its top-left pixel at ``(row, col)`` of the window."""
        inst = instance.astype(np.int32)
        offset = self._next_id - 1
        self._crops.append((row, col, semantic.astype(np.uint8), np.where(inst > 0, inst + offset, 0)))
        self._scores.update({int(i) + offset: float(s) for i, s in scores.items()})
        self._next_id += int(inst.max()) if inst.size else 0

    def _joined(self) -> np.ndarray:
        """Root id of every crop instance after joining those that agree where their crops overlap."""
        parent = np.arange(self._next_id)

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for n, (ra, ca, sem_a, ins_a) in enumerate(self._crops):
            for rb, cb, sem_b, ins_b in self._crops[n + 1 :]:
                r0, r1 = max(ra, rb), min(ra + ins_a.shape[0], rb + ins_b.shape[0])
                c0, c1 = max(ca, cb), min(ca + ins_a.shape[1], cb + ins_b.shape[1])
                if r0 >= r1 or c0 >= c1:
                    continue
                in_a = (slice(r0 - ra, r1 - ra), slice(c0 - ca, c1 - ca))
                in_b = (slice(r0 - rb, r1 - rb), slice(c0 - cb, c1 - cb))
                a, b = ins_a[in_a], ins_b[in_b]
                both = (a > 0) & (b > 0) & (sem_a[in_a] == sem_b[in_b])
                if not both.any():
                    continue
                pairs, inter = np.unique(np.stack([a[both], b[both]]), axis=1, return_counts=True)
                area_a, area_b = np.bincount(a.ravel()), np.bincount(b.ravel())
                for (i, j), count in zip(pairs.T.tolist(), inter.tolist()):
                    if count >= self.min_iou * (area_a[i] + area_b[j] - count):
                        ri, rj = find(i), find(j)
                        parent[max(ri, rj)] = min(ri, rj)
        return np.array([find(i) for i in range(self._next_id)])

    def finish(self) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
        """``(semantic, instance, scores)`` of the window; instance ids run from 1."""
        things = (int(PanopticClass.ROAD), int(PanopticClass.INTERSECTION))
        covering = np.zeros(self.shape, dtype=np.float32)
        votes = np.zeros((len(things), *self.shape), dtype=np.float32)
        nearest = np.zeros_like(votes)
        owner = np.zeros(votes.shape, dtype=np.int32)
        for row, col, sem, ins in self._crops:
            h, w = ins.shape
            at = (slice(row, row + h), slice(col, col + w))
            y, x = (np.minimum(np.arange(k) + 1, k - np.arange(k)) / k for k in (h, w))
            central = np.minimum(y[:, None], x[None, :]).astype(np.float32)
            covering[at] += 1
            for k, cls in enumerate(things):
                mine = (sem == cls) & (ins > 0)
                votes[k][at] += mine
                closer = mine & (central > nearest[k][at])
                nearest[k][at][closer] = central[closer]
                owner[k][at][closer] = ins[closer]
        winner = votes.argmax(axis=0)
        top = np.take_along_axis(votes, winner[None], axis=0)[0]
        keep = (top > 0) & (top >= self.min_vote * covering)
        semantic = np.where(keep, np.asarray(things, dtype=np.uint8)[winner], 0).astype(np.uint8)
        raw = np.where(keep, np.take_along_axis(owner, winner[None], axis=0)[0], 0)

        roots = self._joined()
        present, merged = np.unique(roots[raw], return_inverse=True)
        merged = merged.reshape(self.shape).astype(np.int32) + (0 if present.size and present[0] == 0 else 1)
        area = np.bincount(raw.ravel(), minlength=self._next_id)
        new_of = {int(root): k for k, root in enumerate(present[present > 0], start=1)}
        total: dict[int, list[float]] = {}
        for old in np.flatnonzero(area[1:]) + 1:
            acc = total.setdefault(new_of[int(roots[old])], [0.0, 0.0])
            acc[0] += self._scores.get(int(old), 1.0) * area[old]
            acc[1] += area[old]
        return semantic, merged, {k: s / a for k, (s, a) in total.items()}


def count_seam_breaks(
    true_road: np.ndarray, predicted_road: np.ndarray, tile_shape: tuple[float, float], reach_px: int = 2
) -> dict[str, int]:
    """How often a predicted road starts or stops at a native tile seam, and, as a control, inside tiles.

    ``true_road`` and ``predicted_road`` are boolean ``(rows, cols)`` masks on
    the window grid, ``tile_shape`` a native tile's ``(rows, cols)`` there
    (fractional: a whole number of tiles spans the window, not of pixels).
    Along each line, every pixel where true road carries on across it (road at
    ``reach_px`` on both sides) is a chance to break; it is broken when the
    prediction has road on one side only. The control lines lie at a quarter
    and three quarters of a tile, which no 50 % crop edge falls on either.
    Occlusion does not know where the tiles are, so it breaks roads equally
    often on both; an excess at the seams comes from cutting the image up.
    Returns pixel counts ``seam_crossings``, ``seam_breaks``,
    ``inside_crossings``, ``inside_breaks``.
    """
    out = dict.fromkeys(("seam_crossings", "seam_breaks", "inside_crossings", "inside_breaks"), 0)
    for axis, size in enumerate(tile_shape):
        true, pred = np.moveaxis(true_road, axis, 0), np.moveaxis(predicted_road, axis, 0)
        n = true.shape[0]
        for kind, phases in (("seam", (0.0,)), ("inside", (0.25, 0.75))):
            for start in phases:
                for k in range(round(n / size) + 1):
                    line = round((k + start) * size)
                    before, after = line - reach_px, line + reach_px - 1
                    if before < 0 or after >= n:
                        continue
                    crossing = true[before] & true[after]
                    out[f"{kind}_crossings"] += int(crossing.sum())
                    out[f"{kind}_breaks"] += int((crossing & (pred[before] != pred[after])).sum())
    return out


def read_tile(path: str | Path) -> tuple[np.ndarray, Affine]:
    """An imagery tile's ``(H, W, 3)`` uint8 RGB (as the segmenter reads it) and its WGS84 transform."""
    with rasterio.open(path) as src:
        if str(src.crs) != "EPSG:4326":
            raise ValueError(f"{path} is {src.crs}, expected EPSG:4326")
        transform = src.transform
    return read_imagery_rgb(Path(path)), transform


def iter_window_tiles(window: CalibrationWindow, imagery_dir: Path) -> Iterator[tuple[TileRecord, np.ndarray, Affine]]:
    """The window's tiles as ``(record, rgb, transform)``, read one at a time; missing files are skipped."""
    for rec in window.tiles:
        path = Path(imagery_dir) / f"{rec.stem}.tif"
        if path.exists():
            rgb, transform = read_tile(path)
            yield rec, rgb, transform


def stitch_tiles(bounds: Bounds, tiles: Sequence[tuple[np.ndarray, Affine]]) -> tuple[WindowGrid, np.ndarray, np.ndarray]:
    """``(rgb, transform)`` tiles pasted onto one window: its grid, ``(H, W, 3)`` RGB and coverage mask.

    ``bounds`` WGS84 degrees. Hairline gaps between tiles are closed; missing tiles stay black and uncovered.
    """
    grid = window_grid(bounds, [(t.a, t.e) for _, t in tiles])
    image = np.zeros((grid.height, grid.width, 3), dtype=np.uint8)
    covered = np.zeros(grid.shape, dtype=bool)
    for rgb, transform in tiles:
        written = paste_nearest(image, grid.transform, rgb, transform)
        if written is not None:
            covered[written] = True
    return grid, image, fill_seam_gaps(covered, image)


# ----------------------------------------------------------------------------- ground truth


def query_pad_degrees(bounds: Bounds) -> float:
    """Degrees to pad ``bounds`` by for the street-candidate query (``BUFFER_PAD_M`` x safety, in ENU)."""
    frame = LocalFrame.centered_on(bounds)
    pad_m = BUFFER_PAD_M * QUERY_PAD_SAFETY_FACTOR
    corner = frame.to_wgs84(pad_m, pad_m)
    return max(abs(corner.lat - frame.origin_lat), abs(corner.lon - frame.origin_lon))


class WindowGroundTruth:
    """Rasterizes CSJ street geometry over a whole window, per vintage, like `build_ground_truth` per tile.

    ``streets_by_vintage`` maps a vintage to its archived CSJ Streets GeoJSON
    (``ground_truth.vintages.<v>.streets_geojson``); ``builder`` carries the
    ``ground_truth`` section's width/intersection settings. One street file
    is held at a time (windows arrive grouped by vintage).
    """

    def __init__(self, streets_by_vintage: dict[str, Path], builder: GroundTruthBuilder) -> None:
        self._paths = {k: Path(v) for k, v in streets_by_vintage.items()}
        self._builder = builder
        self._loaded: tuple[Path, list, STRtree] | None = None

    def _streets(self, vintage: str) -> tuple[list, STRtree]:
        path = self._paths[vintage]
        if self._loaded is None or self._loaded[0] != path:
            segments = segments_from_geojson(json.loads(path.read_text(encoding="utf-8")))
            self._loaded = (path, segments, STRtree([segment_geometry(s) for s in segments]))
        return self._loaded[1], self._loaded[2]

    def _candidates(self, window: CalibrationWindow) -> list[StreetSegment]:
        segments, tree = self._streets(window.vintage)
        pad = query_pad_degrees(window.bounds)
        xmin, ymin, xmax, ymax = window.bounds
        return [segments[i] for i in tree.query(box(xmin - pad, ymin - pad, xmax + pad, ymax + pad))]

    def reference(self, window: CalibrationWindow) -> WindowReference:
        """The window's true features, straight from the CSJ geometry (`csnav.segmentation.reference`).

        Instance ids are those of :meth:`label`: both come from the same
        candidates and builder.
        """
        return build_reference(self._builder, self._candidates(window), window.bounds)

    def label(self, window: CalibrationWindow, grid: WindowGrid, level: int) -> PanopticLabel:
        """The window's panoptic label on ``grid`` (WGS84), one instance per road run across the window."""
        candidates = self._candidates(window)
        xmin, ymin, xmax, ymax = window.bounds
        tile = TileRef(level=level, row=window.cells[0], col=window.cells[2],
                       bounds=Extent(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax))  # fmt: skip
        return self._builder.rasterize(candidates, tile, grid.width, grid.height, grid.transform,
                                       streets_source=str(self._paths[window.vintage]))  # fmt: skip


def blank_uncovered(label: PanopticLabel, covered: np.ndarray) -> PanopticLabel:
    """``label`` with every pixel outside ``covered`` set to background (no imagery there to predict from)."""
    if covered.all():
        return label
    semantic = np.where(covered, label.semantic, np.uint32(PanopticClass.BACKGROUND)).astype(label.semantic.dtype)
    instance = np.where(covered, label.instance, 0).astype(label.instance.dtype)
    return PanopticLabel(tile=label.tile, semantic=semantic, instance=instance, transform=label.transform,
                         crs=label.crs, segments=label.segments, streets_source=label.streets_source,
                         imagery_source=label.imagery_source)  # fmt: skip


def gsd_m(grid: WindowGrid) -> float:
    """Nominal ground sample distance of ``grid`` in meters (square root of the ENU pixel area)."""
    return equal_area_scale_m(pixel_jacobian_enu(grid.transform, grid.shape))
