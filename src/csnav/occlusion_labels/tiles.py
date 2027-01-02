"""Imagery for the windows being labeled: reused where it is on disk, fetched one window at a time where not.

Tiles come from the archive of reprojected GeoTIFFs (``occlusion_labels.geotiff_dir``)
where it has them, and are read in place. New ones go to the labeling tool's own
directory, in the same form. The pipeline's native tiles
(`csnav.data.imagery`) are never used here: `LabelImagery.fingerprint` hashes
file bytes, so a window stored another way would no longer match its labels. A tile the server does not have, or sends
as one flat color, leaves an empty ``.missing`` marker so it is asked for once.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

from csnav.data.arcgis.catalog import ArcGISCatalog
from csnav.data.arcgis.client import ArcGISTileClient
from csnav.data.arcgis.models import ServiceRef
from csnav.data.arcgis.reproject import ReprojectedTile, reproject_tile_to_4326
from csnav.data.arcgis.tiles import tile_bounds, web_mercator_tile_info
from csnav.occlusion_labels.config import Block
from csnav.segmentation.windows import WindowSite


def vintage_client(base_url: str, imagery_dir: str | Path) -> ArcGISTileClient:
    """The tile service of a vintage, which is named like its imagery directory. ``base_url`` is the services root."""
    ref = ServiceRef("Imagery", Path(imagery_dir).name, "MapServer")
    return ArcGISTileClient(ArcGISCatalog(base_url).service_rest_url(ref))


def is_blank(tile: ReprojectedTile) -> bool:
    """Whether a tile is one flat color, which is how the server sends ground it has no imagery of."""
    return bool(np.ptp(tile.data[:3], axis=(1, 2)).max() == 0)


@dataclass(frozen=True)
class WindowTiles:
    """A window's tiles on disk; ``unfetched`` were never asked for, ``absent`` do not exist on the server."""

    paths: tuple[Path, ...]
    unfetched: tuple[tuple[int, int], ...]
    absent: int

    def usable(self, min_coverage: float) -> bool | None:
        """Whether enough of the window has imagery; ``None`` while that still depends on unfetched tiles."""
        total = len(self.paths) + len(self.unfetched) + self.absent
        if len(self.paths) / total >= min_coverage:
            return True
        return None if (total - self.absent) / total >= min_coverage else False


class LabelImagery:
    """One vintage's tiles at the canonical level: ``existing_dir`` is only read, ``own_dir`` is written."""

    def __init__(self, existing_dir: str | Path, own_dir: str | Path, level: int) -> None:
        self.existing_dir, self.own_dir, self.level = Path(existing_dir), Path(own_dir), level
        if self.existing_dir.resolve() == self.own_dir.resolve():
            raise ValueError("labeling tiles must not be written into the archive of fetch_imagery's GeoTIFFs")

    def _name(self, row: int, col: int) -> str:
        return f"{self.level}_{row}_{col}.tif"

    def window(self, site: WindowSite) -> WindowTiles:
        """What is on disk for a window."""
        r0, r1, c0, c1 = site.cells
        paths, unfetched, absent = [], [], 0
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                name = self._name(row, col)
                found = next((p for p in (self.existing_dir / name, self.own_dir / name) if p.exists()), None)
                if found is not None:
                    paths.append(found)
                elif (self.own_dir / f"{name}.missing").exists():
                    absent += 1
                else:
                    unfetched.append((row, col))
        return WindowTiles(tuple(paths), tuple(unfetched), absent)

    def unavailable(self, sites: Iterable[WindowSite], min_coverage: float) -> set[Block]:
        """Blocks already known to have too little imagery, from the ``.missing`` markers alone."""
        if not self.own_dir.is_dir():
            return set()
        gone = {tuple(int(v) for v in p.name.split(".")[0].split("_")[1:]) for p in self.own_dir.glob("*.missing")}
        out = set()
        for site in sites:
            r0, r1, c0, c1 = site.cells
            absent = sum(r0 <= row <= r1 and c0 <= col <= c1 for row, col in gone)
            if absent > (1.0 - min_coverage) * (r1 - r0 + 1) * (c1 - c0 + 1) + 1e-9:
                out.add(site.block)
        return out

    def fetch(self, client: ArcGISTileClient, site: WindowSite) -> int:
        """Download a window's unfetched tiles; returns the bytes written. Interrupted runs resume."""
        self.own_dir.mkdir(parents=True, exist_ok=True)
        info = web_mercator_tile_info(max_level=self.level)
        written = 0
        for row, col in self.window(site).unfetched:
            path = self.own_dir / self._name(row, col)
            try:
                tile = reproject_tile_to_4326(client.fetch_tile(self.level, row, col), tile_bounds(info, self.level, row, col))
            except requests.HTTPError as exc:
                if exc.response is None or exc.response.status_code != 404:
                    raise
                tile = None
            if tile is None or is_blank(tile):
                path.with_name(path.name + ".missing").touch()
                continue
            part = path.with_name(path.name + ".part")
            tile.to_geotiff(part)
            part.replace(path)
            written += path.stat().st_size
        return written

    def fingerprint(self, site: WindowSite) -> str:
        """Hash of the window's tile names and contents."""
        digest = hashlib.sha256()
        for path in sorted(self.window(site).paths, key=lambda p: p.name):
            digest.update(path.name.encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        return digest.hexdigest()
