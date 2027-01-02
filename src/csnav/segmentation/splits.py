"""Spatial x vintage train/val/test split - a pure function of location.

Two axes are held out (see ``docs/phase2_segmentation.md``):

* **Space.** Adjacent tiles share road continuations and visual context, so a
  random per-tile split leaks and inflates every metric (and would make the
  noise priors optimistically narrow - the wrong direction for an integrity
  argument). Tiles are grouped into square *blocks* and whole blocks are
  assigned to train/val/test by a seeded hash. A train tile within
  ``buffer_tiles`` of a val/test cell is dropped (``spatial="buffer"``).
* **Vintage.** Whole imagery vintages (e.g. 2026, 2016) are held out from
  training entirely, because a flight sees a capture the model never trained
  on. Hold-out vintages keep their spatial label too, so the strictest subset
  - hold-out vintage x spatial-test blocks, neither place nor capture seen -
  can be reported (and is what the noise priors are fitted on by default).

Blocks are defined on a **canonical web-mercator tile grid**
(``SplitConfig.canonical_level``, default 21), computed from each tile's own
WGS84 bounds - not from the ``level/row/col`` the tile was fetched at. Vintages
are pinned to different levels (2011 is level 19), and every vintage of the
same place must land in the same block or the same road leaks from train into
test through a different year. A coarse tile spanning several blocks with
different splits is marked ``buffer``.

Because assignment depends only on ``(location, seed, block_tiles,
buffer_tiles, fractions)``, growing the AOI from the dev block to the full
pilot AOI never moves an existing tile between splits, and computing it needs
no list of the whole tile set (CLAUDE.md "never materialize").

Frames: tile bounds in, and block polygons out, are WGS84 (EPSG:4326)
degrees. Canonical cells are integer web-mercator (EPSG:3857 tile-scheme)
indices; no metric distance math happens here (the buffer is in cell units).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from csnav.data.imagery import find_tile
from csnav.segmentation.config import SegmentationParams, SplitConfig, VintagePlan, VintageSpec

#: Spatial split names. ``buffer`` tiles are never trained or validated on.
SPATIAL_SPLITS = ("train", "val", "test", "buffer")

#: Tile roles in the split manifest. ``train``/``val``/``test`` only occur for
#: training vintages; every tile of a hold-out vintage is ``holdout``.
ROLES = ("train", "val", "test", "holdout", "excluded")

#: Fraction of a tile's width/height trimmed from each edge before finding the
#: canonical cells it covers. Reprojection (3857 -> 4326) grows a tile's
#: bounds slightly past its true cell, so the raw bounds of a level-21 tile can
#: touch its neighbours' cells; a generous inset keeps a native tile in exactly
#: one cell while a coarse (level-19) tile still covers its full 4x4 cells.
CORE_INSET_FRACTION = 0.1

MANIFEST_SCHEMA_VERSION = 1


# --------------------------------------------------------------------------------------
# Canonical cells and blocks
# --------------------------------------------------------------------------------------


def canonical_cell(lon: float, lat: float, level: int) -> tuple[int, int]:
    """Web-mercator ``(row, col)`` tile index at ``level`` containing WGS84 point ``(lon, lat)`` (degrees).

    Standard XYZ/ArcGIS-web-mercator scheme: row 0 at the north edge.
    """
    n = 2**level
    lat_r = math.radians(max(min(lat, 85.05112878), -85.05112878))
    col = math.floor((lon + 180.0) / 360.0 * n)
    row = math.floor((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return row, col


def cell_bounds(row: int, col: int, level: int) -> tuple[float, float, float, float]:
    """WGS84 ``(min_lon, min_lat, max_lon, max_lat)`` (degrees) of a canonical cell or cell range corner."""
    n = 2**level

    def lat_of(r: float) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * r / n))))

    return (col / n * 360.0 - 180.0, lat_of(row + 1), (col + 1) / n * 360.0 - 180.0, lat_of(row))


def covered_cells(bounds: tuple[float, float, float, float], level: int) -> tuple[int, int, int, int]:
    """Inclusive canonical cell range ``(row0, row1, col0, col1)`` covered by WGS84 ``bounds``.

    ``bounds`` is ``(min_lon, min_lat, max_lon, max_lat)`` in degrees, inset by
    `CORE_INSET_FRACTION` per edge first (see its docstring).
    """
    xmin, ymin, xmax, ymax = bounds
    dx = (xmax - xmin) * CORE_INSET_FRACTION
    dy = (ymax - ymin) * CORE_INSET_FRACTION
    row0, col0 = canonical_cell(xmin + dx, ymax - dy, level)
    row1, col1 = canonical_cell(xmax - dx, ymin + dy, level)
    return min(row0, row1), max(row0, row1), min(col0, col1), max(col0, col1)


def block_of(row: int, col: int, cfg: SplitConfig) -> tuple[int, int]:
    """Block index of a canonical cell."""
    return row // cfg.block_tiles, col // cfg.block_tiles


def block_split(block: tuple[int, int], cfg: SplitConfig) -> str:
    """``train``/``val``/``test`` for one block: a seeded hash, uniform in [0, 1), cut at ``cfg.fractions``."""
    digest = hashlib.sha256(f"csnav-split:{cfg.seed}:{block[0]}:{block[1]}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    f_train, f_val, _ = cfg.fractions
    if u < f_train:
        return "train"
    if u < f_train + f_val:
        return "val"
    return "test"


def _blocks_in_range(r0: int, r1: int, c0: int, c1: int, cfg: SplitConfig) -> Iterator[tuple[int, int]]:
    b = cfg.block_tiles
    for br in range(r0 // b, r1 // b + 1):
        for bc in range(c0 // b, c1 // b + 1):
            yield br, bc


def spatial_split_for_bounds(
    bounds: tuple[float, float, float, float], cfg: SplitConfig
) -> tuple[str, tuple[int, int]]:
    """Spatial split and home block for a tile with WGS84 ``bounds`` (degrees).

    * The tile's covered cells (after the core inset) decide its split; if they
      span blocks of different splits (only possible for a coarser-than-
      canonical tile), the tile is ``buffer``.
    * A ``train`` tile whose covered cells come within ``cfg.buffer_tiles``
      cells (Chebyshev) of a non-train block becomes ``buffer``. Val/test
      tiles are never trimmed.

    The home block is the block of the tile's centre cell.
    """
    r0, r1, c0, c1 = covered_cells(bounds, cfg.canonical_level)
    centre = block_of((r0 + r1) // 2, (c0 + c1) // 2, cfg)
    splits = {block_split(blk, cfg) for blk in _blocks_in_range(r0, r1, c0, c1, cfg)}
    if len(splits) > 1:
        return "buffer", centre
    (split,) = splits
    if split == "train" and cfg.buffer_tiles > 0:
        k = cfg.buffer_tiles
        for blk in _blocks_in_range(r0 - k, r1 + k, c0 - k, c1 + k, cfg):
            if block_split(blk, cfg) != "train":
                return "buffer", centre
    return split, centre


def role_for(vintage_role: str, spatial: str) -> str:
    """Manifest role of a tile from its vintage's role (`VintagePlan.role_of`) and its spatial split."""
    if vintage_role == "holdout":
        return "holdout"
    if vintage_role == "train":
        return "excluded" if spatial == "buffer" else spatial
    return "excluded"


def eval_strata(record: "TileRecord") -> tuple[str, ...]:
    """Evaluation strata a tile contributes to.

    * ``val`` - training vintages, spatial-val blocks (checkpoint selection only).
    * ``test_id`` - training vintages, spatial-test blocks: new place, known capture style.
    * ``holdout/<vintage>`` and ``holdout/pooled`` - every tile of a hold-out vintage: new capture.
    * ``holdout_strict/<vintage>`` and ``holdout_strict/pooled`` - hold-out vintage x spatial-test
      blocks: neither place nor capture seen. The deployment-like number; the default
      source of the noise priors.
    """
    if record.role == "val":
        return ("val",)
    if record.role == "test":
        return ("test_id",)
    if record.role == "holdout":
        strata = [f"holdout/{record.vintage}", "holdout/pooled"]
        if record.spatial == "test":
            strata += [f"holdout_strict/{record.vintage}", "holdout_strict/pooled"]
        return tuple(strata)
    return ()


# --------------------------------------------------------------------------------------
# Manifest records
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TileRecord:
    """One labelled tile's line in the split manifest.

    ``bounds`` is WGS84 ``(min_lon, min_lat, max_lon, max_lat)`` degrees.
    ``pixels`` is the per-class native pixel count ``(background, road, intersection)``.
    """

    vintage: str
    year: int
    stem: str
    bounds: tuple[float, float, float, float]
    role: str
    spatial: str
    block: tuple[int, int]
    road_instances: int = 0
    intersection_instances: int = 0
    default_width_instances: int = 0
    pixels: tuple[int, int, int] = (0, 0, 0)
    note: str = ""

    @property
    def key(self) -> str:
        """``<vintage>/<stem>`` - unique across the whole manifest."""
        return f"{self.vintage}/{self.stem}"

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["bounds"] = list(self.bounds)
        raw["block"] = list(self.block)
        raw["pixels"] = list(self.pixels)
        return raw

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TileRecord":
        return cls(
            vintage=raw["vintage"],
            year=int(raw["year"]),
            stem=raw["stem"],
            bounds=tuple(raw["bounds"]),  # type: ignore[arg-type]
            role=raw["role"],
            spatial=raw["spatial"],
            block=tuple(raw["block"]),  # type: ignore[arg-type]
            road_instances=raw.get("road_instances", 0),
            intersection_instances=raw.get("intersection_instances", 0),
            default_width_instances=raw.get("default_width_instances", 0),
            pixels=tuple(raw.get("pixels", (0, 0, 0))),  # type: ignore[arg-type]
            note=raw.get("note", ""),
        )


def _iter_sidecars(labels_dir: Path) -> Iterator[Path]:
    """Label sidecar paths under ``labels_dir``, streamed (``os.scandir``), never listed up front."""
    with os.scandir(labels_dir) as entries:
        for entry in entries:
            if entry.is_file() and entry.name.endswith(".json") and not entry.name.startswith("."):
                yield Path(entry.path)


def _pixel_counts(raster_path: Path) -> tuple[int, int, int]:
    import rasterio

    with rasterio.open(raster_path) as src:
        semantic = src.read(1)
    counts = np.bincount(semantic.ravel().astype(np.int64), minlength=3)
    return int(counts[0]), int(counts[1]), int(counts[2])


def record_for_sidecar(
    sidecar_path: Path,
    vintage: VintageSpec,
    vintage_role: str,
    cfg: SplitConfig,
    pixel_stats: bool = True,
) -> TileRecord:
    """Build one `TileRecord` from a label sidecar (and, with ``pixel_stats``, its raster's semantic band)."""
    raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
    b = raw["tile"]["bounds"]
    bounds = (float(b["xmin"]), float(b["ymin"]), float(b["xmax"]), float(b["ymax"]))
    spatial, block = spatial_split_for_bounds(bounds, cfg)
    role = role_for(vintage_role, spatial)
    stem = sidecar_path.stem

    roads = intersections = defaults = 0
    for seg in raw.get("segments", ()):
        if seg["class_id"] == 1:
            roads += 1
        elif seg["class_id"] == 2:
            intersections += 1
        if seg.get("default_width_used"):
            defaults += 1

    note = ""
    raster_path = sidecar_path.with_suffix(".tif")
    if find_tile(vintage.imagery_dir, stem) is None:
        role, note = "excluded", "no_imagery"
    elif not raster_path.exists():
        role, note = "excluded", "no_label_raster"
    pixels = _pixel_counts(raster_path) if pixel_stats and raster_path.exists() else (0, 0, 0)

    return TileRecord(
        vintage=vintage.key,
        year=vintage.year,
        stem=stem,
        bounds=bounds,
        role=role,
        spatial=spatial,
        block=block,
        road_instances=roads,
        intersection_instances=intersections,
        default_width_instances=defaults,
        pixels=pixels,
        note=note,
    )


def iter_tile_records(params: SegmentationParams, pixel_stats: bool = True) -> Iterator[TileRecord]:
    """Stream a `TileRecord` for every labelled tile of every train/hold-out vintage, one at a time."""
    for vintage in params.used_vintages():
        if not vintage.labels_dir.is_dir():
            raise FileNotFoundError(
                f"labels for vintage {vintage.key!r} not found at {vintage.labels_dir} - "
                "run `uv run dvc repro build_ground_truth` first"
            )
        vintage_role = params.plan.role_of(vintage.key)
        for sidecar in _iter_sidecars(vintage.labels_dir):
            yield record_for_sidecar(sidecar, vintage, vintage_role, params.split, pixel_stats)


# --------------------------------------------------------------------------------------
# Stats + gates
# --------------------------------------------------------------------------------------


@dataclass
class _Tally:
    tiles: int = 0
    road_instances: int = 0
    intersection_instances: int = 0
    default_width_instances: int = 0
    pixels: list[int] = field(default_factory=lambda: [0, 0, 0])

    def add(self, r: TileRecord) -> None:
        self.tiles += 1
        self.road_instances += r.road_instances
        self.intersection_instances += r.intersection_instances
        self.default_width_instances += r.default_width_instances
        for i in range(3):
            self.pixels[i] += r.pixels[i]

    def to_dict(self) -> dict[str, Any]:
        total_px = sum(self.pixels) or 1
        instances = self.road_instances + self.intersection_instances
        return {
            "tiles": self.tiles,
            "road_instances": self.road_instances,
            "intersection_instances": self.intersection_instances,
            "default_width_fraction": self.default_width_instances / instances if instances else 0.0,
            "pixel_fraction": {
                "background": self.pixels[0] / total_px,
                "road": self.pixels[1] / total_px,
                "intersection": self.pixels[2] / total_px,
            },
        }


class SplitStats:
    """Streaming aggregate over manifest records: per (vintage, role), per eval stratum, plus the gates."""

    def __init__(self, cfg: SplitConfig, plan: VintagePlan) -> None:
        self.cfg = cfg
        self.plan = plan
        self.by_vintage_role: dict[tuple[str, str], _Tally] = defaultdict(_Tally)
        self.by_stratum: dict[str, _Tally] = defaultdict(_Tally)
        self.by_note: dict[str, int] = defaultdict(int)
        self._block_split: dict[tuple[int, int], str] = {}
        self.block_conflicts: set[tuple[int, int]] = set()

    def add(self, r: TileRecord) -> None:
        self.by_vintage_role[(r.vintage, r.role)].add(r)
        for stratum in eval_strata(r):
            self.by_stratum[stratum].add(r)
        if r.note:
            self.by_note[r.note] += 1
        if r.spatial != "buffer":
            seen = self._block_split.setdefault(r.block, r.spatial)
            if seen != r.spatial:
                self.block_conflicts.add(r.block)

    def required_strata(self) -> list[str]:
        """Strata that must be non-trivially populated for the run to mean anything."""
        strata = ["val", "test_id"]
        strata += [f"holdout_strict/{v}" for v in self.plan.holdout]
        return strata

    def failures(self) -> list[str]:
        """Human-readable gate failures; empty means the split is usable."""
        out: list[str] = []
        for stratum in self.required_strata():
            tally = self.by_stratum.get(stratum)
            if tally is None or tally.tiles == 0:
                out.append(f"stratum {stratum!r} has no tiles")
            elif tally.intersection_instances < self.cfg.min_intersections:
                out.append(
                    f"stratum {stratum!r} has {tally.intersection_instances} intersection instances "
                    f"(< min_intersections={self.cfg.min_intersections})"
                )
        if not any(role == "train" for (_, role) in self.by_vintage_role):
            out.append("no training tiles")
        if self.block_conflicts:
            out.append(f"{len(self.block_conflicts)} block(s) got different splits in different vintages")
        return out

    def to_dict(self) -> dict[str, Any]:
        roles: dict[str, dict[str, Any]] = defaultdict(dict)
        for (vintage, role), tally in sorted(self.by_vintage_role.items()):
            roles[vintage][role] = tally.to_dict()
        failures = self.failures()
        return {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "split_config": asdict(self.cfg),
            "train_vintages": list(self.plan.train),
            "holdout_vintages": list(self.plan.holdout),
            "by_vintage": dict(roles),
            "by_stratum": {k: v.to_dict() for k, v in sorted(self.by_stratum.items())},
            "excluded_notes": dict(self.by_note),
            "blocks": len(self._block_split),
            "gates_passed": not failures,
            "gate_failures": failures,
        }

    def metrics(self) -> dict[str, Any]:
        """Flat numbers for ``dvc metrics``."""
        out: dict[str, Any] = {"gates_passed": not self.failures(), "blocks": len(self._block_split)}
        for stratum, tally in sorted(self.by_stratum.items()):
            out[f"{stratum}/tiles"] = tally.tiles
            out[f"{stratum}/intersections"] = tally.intersection_instances
        train_tiles = sum(t.tiles for (_, role), t in self.by_vintage_role.items() if role == "train")
        out["train/tiles"] = train_tiles
        return out


# --------------------------------------------------------------------------------------
# Manifest I/O (JSON lines, streamed both ways)
# --------------------------------------------------------------------------------------


def write_split_manifest(records: Iterable[TileRecord], path: str | Path, stats: SplitStats | None = None) -> int:
    """Stream ``records`` to a JSON-lines manifest at ``path``, feeding ``stats`` as it goes. Returns the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record.to_dict(), separators=(",", ":")) + "\n")
            if stats is not None:
                stats.add(record)
            count += 1
    tmp.replace(path)
    return count


def read_split_manifest(
    path: str | Path,
    roles: Iterable[str] | None = None,
    vintages: Iterable[str] | None = None,
) -> Iterator[TileRecord]:
    """Stream records from a manifest written by `write_split_manifest`, optionally filtered."""
    role_set = set(roles) if roles is not None else None
    vintage_set = set(vintages) if vintages is not None else None
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = TileRecord.from_dict(json.loads(line))
            if role_set is not None and record.role not in role_set:
                continue
            if vintage_set is not None and record.vintage not in vintage_set:
                continue
            yield record


def stable_fraction(key: str, seed: int = 0) -> float:
    """Deterministic pseudo-uniform [0, 1) value for a record key - used for reproducible subsampling."""
    digest = hashlib.sha256(f"csnav-sub:{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64
