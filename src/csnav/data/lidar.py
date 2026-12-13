"""Client for ground elevation via USGS 3DEP's national elevation ImageServer.

San Jose's own "Imagery & Elevation" LIDAR product (Valley Water,
`gis.valleywater.org`) turned out, on inspection of a real download, to be
**contour lines** (a single `MultiLineString` layer inside an Esri File
Geodatabase), not a raster DEM - `ogrinfo`/`gdalinfo` against the extracted
archive confirmed there is no raster/mosaic dataset in there at all. Getting
an elevation *surface* value at an arbitrary `(lon, lat)` out of contour
lines needs interpolation (TIN, IDW, ...), which is real, unbuilt work with
its own accuracy tradeoffs for the 200-4000 ft AGL operating envelope this
project targets - not something to build silently. See
`docs/phase0_csj_streets_lidar.md` for that investigation; an earlier
version of this module tried to download + read that archive directly.

Instead, this module uses USGS's 3D Elevation Program (3DEP) national
elevation mosaic - a live ArcGIS ImageServer USGS maintains specifically for
this kind of programmatic per-AOI/per-point access::

    https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer

Unlike San Jose's own ArcGIS catalog (`csnav.data.arcgis`), there's no
discovery needed here - it's a fixed, publicly documented federal endpoint,
not a service whose name/location can move under a generic catalog folder.
And unlike the Valley Water archive, there's no local
download/extract/cache step either: every `read_window()`/`identify()` call
is a live per-request raster query, requesting/specifying EPSG:4326
throughout (`bboxSR`/`imageSR` for `read_window`; an embedded
`spatialReference` on the point geometry for `identify` - see its
docstring for why a bare `sr` param doesn't work) so the service
reprojects server-side - no client-side `rasterio.warp` step needed here.

Vertical datum: every elevation this module returns is a **NAVD88
orthometric height in meters** (height above the geoid, EPSG:5703), *not*
a height above the WGS84 ellipsoid. The service itself declares no vertical
CRS (its JSON has no ``vcsWkid``; only a per-raster ``VerticalDatum``
catalog field, which the service does not let clients read). It was checked
by value instead: the AOI centre (-121.89, 37.3385) reads 24.78 m, matching
downtown San José's published ~25 m above sea level, where an ellipsoidal
height would be ~-8 m (the geoid is ~32.6 m below the ellipsoid there).
Convert with `csnav.geometry.vertical` (`OrthometricGround`) before
comparing with any ellipsoidal height; `write_dem` records the datum in the
GeoTIFF's tags and `DemRaster` refuses a file without them.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import requests
from rasterio.io import MemoryFile
from rasterio.transform import Affine, from_bounds

from .arcgis.models import OUTPUT_WKID, Extent
from .arcgis.reproject import ReprojectedTile

logger = logging.getLogger(__name__)

DEFAULT_SERVICE_URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"

OUTPUT_CRS = f"EPSG:{OUTPUT_WKID}"

#: Vertical CRS of every 3DEP elevation: NAVD88 height (m). See the module docstring.
VERTICAL_CRS = "EPSG:5703"
#: GeoTIFF tags `write_dem` adds; `DemRaster` requires ``VERTICAL_CRS``.
DEM_TAGS = {"VERTICAL_CRS": VERTICAL_CRS, "VERTICAL_DATUM": "NAVD88 height", "UNITS": "m"}
#: Plausible NAVD88 heights (m); anything else (e.g. a float NoData fill) reads as no data.
VALID_ELEVATION_RANGE_M = (-500.0, 9000.0)


class LidarElevationError(RuntimeError):
    """Raised when the elevation service returns an error payload or bad data."""


@dataclass(frozen=True)
class ImageServerMetadata:
    service_url: str
    extent: Extent | None
    pixel_size_x: float | None
    pixel_size_y: float | None
    pixel_type: str | None


def _extent_from_json(raw: dict[str, Any] | None) -> Extent | None:
    if not raw:
        return None
    sr = raw.get("spatialReference", {})
    wkid = sr.get("latestWkid") or sr.get("wkid") or OUTPUT_WKID
    return Extent(xmin=raw["xmin"], ymin=raw["ymin"], xmax=raw["xmax"], ymax=raw["ymax"], wkid=wkid)


class LidarElevationClient:
    """Client for USGS 3DEP's national elevation ImageServer, always in EPSG:4326."""

    def __init__(
        self,
        service_url: str = DEFAULT_SERVICE_URL,
        session: requests.Session | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.service_url = service_url.rstrip("/")
        self.session = session or requests.Session()
        self.timeout = timeout
        self._metadata: ImageServerMetadata | None = None

    def get_metadata(self, refresh: bool = False) -> ImageServerMetadata:
        if self._metadata is not None and not refresh:
            return self._metadata

        resp = self.session.get(self.service_url, params={"f": "json"}, timeout=self.timeout)
        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError as exc:
            raise LidarElevationError(f"non-JSON response from {self.service_url}") from exc
        if isinstance(data, dict) and data.get("error"):
            raise LidarElevationError(f"ArcGIS error for {self.service_url}: {data['error']}")

        self._metadata = ImageServerMetadata(
            service_url=self.service_url,
            extent=_extent_from_json(data.get("extent") or data.get("fullExtent")),
            pixel_size_x=data.get("pixelSizeX"),
            pixel_size_y=data.get("pixelSizeY"),
            pixel_type=data.get("pixelType"),
        )
        return self._metadata

    def identify(self, lon: float, lat: float) -> float | None:
        """NAVD88 ground height (m, *not* ellipsoidal) at a point, or ``None`` where the service has no data.

        The point's spatial reference must be embedded *in* the ``geometry``
        JSON object, not passed as a separate ``sr`` query param - a bare
        ``sr`` alongside a plain ``"lon,lat"`` string is silently ignored by
        this operation (confirmed against the live service: the point comes
        back echoed under the service's native Web Mercator SR instead of
        the EPSG:4326 it was given, which reads as a real coordinate only by
        accident - most inputs land far outside any coverage and misreport
        as ``NoData`` instead of erroring loudly).
        """
        geometry = json.dumps({"x": lon, "y": lat, "spatialReference": {"wkid": OUTPUT_WKID}})
        params = {
            "f": "json",
            "geometry": geometry,
            "geometryType": "esriGeometryPoint",
            "returnGeometry": "false",
        }
        resp = self.session.get(f"{self.service_url}/identify", params=params, timeout=self.timeout)
        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError as exc:
            raise LidarElevationError(f"non-JSON response from {self.service_url}/identify") from exc
        if isinstance(data, dict) and data.get("error"):
            raise LidarElevationError(f"ArcGIS error identifying {self.service_url}: {data['error']}")

        value = data.get("value")
        if value is None or str(value).strip().lower() in {"", "nodata"}:
            return None
        try:
            return float(value)
        except ValueError as exc:
            raise LidarElevationError(f"non-numeric elevation value {value!r} from {self.service_url}") from exc

    def read_window(
        self,
        bbox: Extent,
        width: int = 512,
        height: int = 512,
        pixel_type: str = "F32",
    ) -> ReprojectedTile:
        """NAVD88 elevation raster (m) over ``bbox`` (EPSG:4326), at ``width``x``height`` pixels.

        Save it with `write_dem` so the file records its vertical datum.
        """
        if bbox.wkid != OUTPUT_WKID:
            raise ValueError(f"bbox must be EPSG:{OUTPUT_WKID}, got wkid={bbox.wkid}")

        params = {
            "f": "image",
            "bbox": f"{bbox.xmin},{bbox.ymin},{bbox.xmax},{bbox.ymax}",
            "bboxSR": OUTPUT_WKID,
            "imageSR": OUTPUT_WKID,
            "size": f"{width},{height}",
            "format": "tiff",
            "pixelType": pixel_type,
            "noDataInterpretation": "esriNoDataMatchAny",
            "interpolation": "RSP_BilinearInterpolation",
        }
        resp = self.session.get(f"{self.service_url}/exportImage", params=params, timeout=self.timeout)
        resp.raise_for_status()

        # The transform is built from the *requested* bbox/size rather than
        # trusted from whatever georeferencing the returned TIFF embeds - the
        # same "always supply our own transform" approach
        # `reproject_tile_to_4326` uses for imagery tiles.
        transform = from_bounds(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax, width, height)
        with MemoryFile(resp.content) as memfile, memfile.open() as src:
            data = src.read()

        return ReprojectedTile(data=data, transform=transform, crs=OUTPUT_CRS, width=width, height=height)


def write_dem(tile: ReprojectedTile, path: str | Path, source: str = DEFAULT_SERVICE_URL) -> None:
    """Write a `read_window` result to ``path`` as a GeoTIFF tagged with its vertical datum.

    Adds `DEM_TAGS` plus ``SOURCE=source`` to the file's metadata, so a reader
    can tell NAVD88 orthometric heights from ellipsoidal ones without
    guessing (the horizontal CRS alone, EPSG:4326, says nothing about it).
    """
    tile.to_geotiff(path)
    with rasterio.open(path, "r+") as dst:
        dst.update_tags(**DEM_TAGS, SOURCE=source)


class DemRaster:
    """A fetched 3DEP DEM GeoTIFF (from `write_dem`), held in memory for point lookups.

    Elevations are NAVD88 orthometric heights in meters; positions are lon/lat
    degrees in the raster's EPSG:4326 grid. Use with
    `csnav.geometry.vertical.OrthometricGround` to get ellipsoidal heights.
    Meant for an AOI-sized raster (the ``fetch_lidar`` output is 512x512).
    """

    def __init__(self, data: np.ndarray, transform: Affine, tags: dict[str, str] | None = None) -> None:
        self.data = np.asarray(data, dtype=float)
        if self.data.ndim != 2:
            raise ValueError(f"DEM data must be 2-D (rows, cols), got shape {self.data.shape}")
        self.transform = transform
        self.tags = dict(tags or {})
        lo, hi = VALID_ELEVATION_RANGE_M
        self.valid = np.isfinite(self.data) & (self.data >= lo) & (self.data <= hi)

    @classmethod
    def open(cls, path: str | Path) -> DemRaster:
        """Read band 1 of ``path``; raise `LidarElevationError` unless it is tagged NAVD88 and in EPSG:4326."""
        with rasterio.open(path) as src:
            tags = src.tags()
            if tags.get("VERTICAL_CRS") != VERTICAL_CRS:
                raise LidarElevationError(
                    f"{path} does not record its vertical datum (VERTICAL_CRS={tags.get('VERTICAL_CRS')!r}, "
                    f"expected {VERTICAL_CRS}); re-fetch it with `uv run dvc repro fetch_lidar`"
                )
            if src.crs is None or src.crs.to_epsg() != OUTPUT_WKID:
                raise LidarElevationError(f"{path} is in {src.crs}, expected {OUTPUT_CRS}")
            return cls(src.read(1), src.transform, tags)

    def orthometric_height_m(self, lon: float, lat: float) -> float | None:
        """NAVD88 height (m) at ``lon``/``lat`` (degrees), bilinear between pixel centres.

        ``None`` outside the raster or where a pixel with non-zero weight is no data.
        Within half a pixel of the edge the nearest edge row/column is used.
        """
        col, row = ~self.transform @ (lon, lat)
        rows, cols = self.data.shape
        if not (0.0 <= col <= cols and 0.0 <= row <= rows):
            return None
        fc = min(max(col - 0.5, 0.0), cols - 1.0)
        fr = min(max(row - 0.5, 0.0), rows - 1.0)
        c0, r0 = int(np.floor(fc)), int(np.floor(fr))
        c1, r1 = min(c0 + 1, cols - 1), min(r0 + 1, rows - 1)
        tc, tr = fc - c0, fr - r0
        rr, cc = np.array([r0, r0, r1, r1]), np.array([c0, c1, c0, c1])
        weights = np.array([(1 - tr) * (1 - tc), (1 - tr) * tc, tr * (1 - tc), tr * tc])
        used = weights > 0.0
        if not self.valid[rr[used], cc[used]].all():
            return None
        return float(np.sum(weights[used] * self.data[rr[used], cc[used]]))
