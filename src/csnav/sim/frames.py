"""Camera-frame rendering for simulation (Phase 3 plan §7.2).

Two renderers, both for one simulated state and attitude over flat ground at
``ground_height_m`` (meters above the WGS84 ellipsoid - for simulated tracks,
the stored `csnav.sim.track_io.StoredSlice.ground_height_m`, i.e. the 3DEP
DEM under the true state converted out of NAVD88; never a raw NAVD88 value):

* `render_label_frame` - the *ideal segmentation*: the exact panoptic label a
  perfect segmenter would return in the camera's pixel grid. It reuses the
  Phase 2 ground-truth shapes (`GroundTruthBuilder.build_shapes_enu`: chained
  roads buffered by their recorded width, derived intersection discs),
  clipped to the camera's ground footprint, and maps each polygon's vertices
  into pixels. Flat ground makes ground-to-pixel a homography, which maps
  straight edges to straight edges, so mapping vertices is exact. Its
  `SegmentInfo`s carry each instance's true identity.
* `render_imagery_frame` - the "actual" frame: DPW imagery tiles under the
  footprint, resampled onto the camera grid (nearest neighbour). Tiles are
  located by tile-scheme arithmetic and opened one at a time from a small
  LRU cache; nothing scans the imagery directory.

Frames: every metric step happens in a `LocalFrame` anchored at the
aircraft's ground point (origin height 0, so ENU ``up`` is ellipsoidal
height); pixels are ``(u, v)`` = (column, row) with integer pixel centres,
matching `csnav.geometry.camera`.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rasterio.features import rasterize as rio_rasterize
from rasterio.transform import Affine
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

from csnav.data.arcgis.models import LevelOfDetail, TileInfo
from csnav.data.arcgis.streets import StreetSegment, segment_geometry
from csnav.data.ground_truth.labels import PanopticClass, SegmentInfo
from csnav.data.ground_truth.rasterize import GroundTruthBuilder, LabelShape
from csnav.data.imagery import read_imagery_rgb
from csnav.geometry import shapes
from csnav.geometry.camera import Attitude, Camera
from csnav.geometry.local_frame import LocalFrame
from csnav.trajectory.coverage import tiles_for_footprint
from csnav.trajectory.waypoints import Waypoint

#: Rasterio pixel grid whose world coordinates are camera pixels with integer centres.
PIXEL_TRANSFORM = Affine.translation(-0.5, -0.5)

_WEB_MERCATOR_HALF = 20037508.342789244


def _resolution(level: int) -> float:
    """Web Mercator meters per pixel at ``level`` for 256-px tiles."""
    return 2 * _WEB_MERCATOR_HALF / 256 / 2**level


def standard_web_mercator_tile_info(max_level: int = 23) -> TileInfo:
    """The standard 256-px Web Mercator tile scheme (what ArcGIS cached services such as DPW use).

    Pass the real service's `TileInfo` instead where it differs.
    """
    lods = tuple(
        LevelOfDetail(level=lv, resolution=_resolution(lv), scale=_resolution(lv) / 0.00028)
        for lv in range(max_level + 1)
    )
    return TileInfo(rows=256, cols=256, image_format="png", origin_x=-_WEB_MERCATOR_HALF,
                    origin_y=_WEB_MERCATOR_HALF, wkid=3857, lods=lods)  # fmt: skip


@dataclass(frozen=True)
class CameraView:
    """Where one frame is taken from.

    ``frame`` is a `LocalFrame` at the aircraft's ground point; ``position_enu``
    is the camera in it (meters; ``up`` = ellipsoidal height). ``ground_up``
    is the flat ground's ellipsoidal height (meters). ``footprint_enu`` is the
    image's ground quadrilateral in that frame (TL, TR, BR, BL).
    """

    camera: Camera
    state: Waypoint
    attitude: Attitude
    frame: LocalFrame
    position_enu: tuple[float, float, float]
    ground_up: float
    footprint_enu: Polygon

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)`` of the image."""
        return int(self.camera.image_height_px), int(self.camera.image_width_px)

    def footprint_wgs84(self) -> Polygon:
        """The footprint as a WGS84 (lon, lat) polygon."""
        return shapes.to_wgs84(self.footprint_enu, self.frame)


def camera_view(camera: Camera, state: Waypoint, attitude: Attitude, ground_height_m: float) -> CameraView:
    """Build the `CameraView` for a WGS84 ``state`` (degrees, meters above the ellipsoid).

    ``ground_height_m`` is the flat ground plane's height in meters above the
    WGS84 ellipsoid (the same reference as ``state.height``), not NAVD88.

    Raises `csnav.geometry.camera.HorizonError` if a corner ray misses the
    ground, and ``ValueError`` if the camera has no pixel dimensions or the
    state is not above the ground.
    """
    if not camera.has_pixels:
        raise ValueError("camera needs image_width_px / image_height_px to render frames")
    frame = LocalFrame(origin_lat=state.lat, origin_lon=state.lon, origin_height=0.0)
    position = (0.0, 0.0, float(state.height))
    corners = camera.footprint_enu(position, attitude, ground_height_m)
    return CameraView(camera, state, attitude, frame, position, float(ground_height_m), Polygon(corners))


class StreetIndex:
    """Spatial index over a street list (WGS84), so each frame converts only nearby streets to ENU.

    Simulation-only truth generation: the runtime path never queries streets
    (it reads the pinned manifest, CLAUDE.md "What not to do").
    """

    def __init__(self, streets: Sequence[StreetSegment]) -> None:
        self._streets = list(streets)
        self._tree = STRtree([segment_geometry(s) for s in self._streets])

    def near(self, polygon_wgs84: Polygon, margin_deg: float = 0.001) -> list[StreetSegment]:
        """Streets whose geometry intersects ``polygon_wgs84``'s bounding box grown by ``margin_deg``."""
        xmin, ymin, xmax, ymax = polygon_wgs84.bounds
        hits = self._tree.query(box(xmin - margin_deg, ymin - margin_deg, xmax + margin_deg, ymax + margin_deg))
        return [self._streets[int(i)] for i in sorted(hits)]


@dataclass(frozen=True)
class CameraFrameLabel:
    """Ideal panoptic segmentation in camera pixels, with true identities.

    ``semantic``/``instance`` are ``uint32 (rows, cols)`` (`PanopticClass` ids;
    instance 0 = background). ``segments`` describe every instance id (true
    CSJ segment ids, recorded width in meters, name). ``shapes`` are the same
    instances' ground footprints in ``view.frame``'s ENU (meters).
    """

    view: CameraView
    semantic: np.ndarray
    instance: np.ndarray
    segments: tuple[SegmentInfo, ...]
    shapes: tuple[LabelShape, ...]

    def segment(self, instance_id: int) -> SegmentInfo:
        return next(s for s in self.segments if s.instance_id == instance_id)


def _to_pixels(polygon: Polygon, view: CameraView) -> Polygon | None:
    def ring(coords) -> list[tuple[float, float]]:
        arr = np.asarray(coords, dtype=float)
        u, v = view.camera.ground_to_pixel(arr[:, 0], arr[:, 1], view.position_enu, view.attitude, view.ground_up)
        return list(zip(u.tolist(), v.tolist()))

    exterior = ring(polygon.exterior.coords)
    if not np.all(np.isfinite(exterior)):
        return None
    holes = [ring(r.coords) for r in polygon.interiors]
    out = Polygon(exterior, [h for h in holes if np.all(np.isfinite(h))])
    return out if out.is_valid else out.buffer(0)


def render_label_frame(
    builder: GroundTruthBuilder,
    streets: Sequence[StreetSegment] | StreetIndex,
    view: CameraView,
) -> CameraFrameLabel:
    """Ideal segmentation of ``view`` from street geometry (see module docstring)."""
    near = streets.near(view.footprint_wgs84()) if isinstance(streets, StreetIndex) else list(streets)
    label_shapes = builder.build_shapes_enu(near, view.frame, view.footprint_enu)
    burn_sem: list[tuple[Polygon, int]] = []
    burn_ins: list[tuple[Polygon, int]] = []
    for shape in label_shapes:
        for poly in shapes.polygon_parts(shape.geometry_enu):
            px = _to_pixels(poly, view)
            if px is None or px.is_empty:
                continue
            burn_sem.append((px, shape.info.class_id))
            burn_ins.append((px, shape.info.instance_id))
    rows, cols = view.shape
    if burn_sem:
        semantic = rio_rasterize(burn_sem, out_shape=(rows, cols), transform=PIXEL_TRANSFORM,
                                 fill=int(PanopticClass.BACKGROUND), dtype=np.uint32)  # fmt: skip
        instance = rio_rasterize(burn_ins, out_shape=(rows, cols), transform=PIXEL_TRANSFORM, fill=0, dtype=np.uint32)
    else:
        semantic = np.zeros((rows, cols), dtype=np.uint32)
        instance = np.zeros((rows, cols), dtype=np.uint32)
    present = set(np.unique(instance).tolist()) - {0}
    kept = tuple(s for s in label_shapes if s.info.instance_id in present)
    return CameraFrameLabel(view, semantic, instance, tuple(s.info for s in kept), kept)


def nearest_pixels(transform: Affine, shape: tuple[int, int], lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(row, col)`` of the raster pixel under each WGS84 point (degrees); points outside get the edge pixel.

    ``transform`` maps pixel (col, row) corners to (lon, lat) degrees.
    """
    col, row = ~transform @ (np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return (np.clip(np.floor(row).astype(int), 0, shape[0] - 1), np.clip(np.floor(col).astype(int), 0, shape[1] - 1))


def ground_under_pixels(view: CameraView, rows_per_chunk: int = 256) -> Iterator[tuple[slice, np.ndarray, np.ndarray]]:
    """``(image rows, lon, lat)`` in chunks: the WGS84 point (degrees) each camera pixel shows on the flat ground.

    ``lon`` and ``lat`` are ``(rows in the chunk, cols)``. Chunks bound the memory for large sensors.
    """
    rows, cols = view.shape
    for r0 in range(0, rows, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, rows)
        v, u = np.meshgrid(np.arange(r0, r1, dtype=float), np.arange(cols, dtype=float), indexing="ij")
        east, north = view.camera.pixel_to_ground(u, v, view.position_enu, view.attitude, view.ground_up)
        ll = view.frame.to_wgs84(east.ravel(), north.ravel(), np.full(east.size, view.ground_up))
        yield slice(r0, r1), np.asarray(ll.lon).reshape(u.shape), np.asarray(ll.lat).reshape(u.shape)


class TileMosaic:
    """Reads imagery tiles ``{level}_{row}_{col}.tif`` (EPSG:4326 GeoTIFFs) from ``imagery_dir`` on demand.

    Tiles under a footprint are found from the tile scheme (``tile_info``,
    default `standard_web_mercator_tile_info`) - the directory is never
    listed - and held in an LRU cache of ``cache_tiles`` decoded tiles.
    """

    def __init__(
        self, imagery_dir: str | Path, level: int, tile_info: TileInfo | None = None, cache_tiles: int = 64
    ) -> None:
        self.imagery_dir = Path(imagery_dir)
        self.level = level
        self.tile_info = tile_info or standard_web_mercator_tile_info()
        self.cache_tiles = cache_tiles
        self._cache: OrderedDict[str, tuple[np.ndarray, Affine] | None] = OrderedDict()

    def tile(self, row: int, col: int) -> tuple[np.ndarray, Affine] | None:
        """One tile's ``(H, W, 3)`` RGB and its pixel -> WGS84 degrees transform; ``None`` without a file."""
        stem = f"{self.level}_{row}_{col}"
        if stem in self._cache:
            self._cache.move_to_end(stem)
            return self._cache[stem]
        path = self.imagery_dir / f"{stem}.tif"
        value = None
        if path.exists():
            import rasterio

            with rasterio.open(path) as src:
                transform = src.transform
            value = (read_imagery_rgb(path), transform)
        self._cache[stem] = value
        if len(self._cache) > self.cache_tiles:
            self._cache.popitem(last=False)
        return value

    def sample(self, lon: np.ndarray, lat: np.ndarray, footprint_wgs84: Polygon) -> tuple[np.ndarray, np.ndarray]:
        """``(rgb uint8 (N, 3), covered bool (N,))`` at WGS84 points (degrees), nearest neighbour."""
        lon = np.asarray(lon, dtype=float).ravel()
        lat = np.asarray(lat, dtype=float).ravel()
        rgb = np.zeros((lon.size, 3), dtype=np.uint8)
        covered = np.zeros(lon.size, dtype=bool)
        for ref in tiles_for_footprint(footprint_wgs84, self.tile_info, self.level):
            b = ref.bounds
            sel = ~covered & (lon >= b.xmin) & (lon < b.xmax) & (lat > b.ymin) & (lat <= b.ymax)
            if not sel.any():
                continue
            tile = self.tile(ref.row, ref.col)
            if tile is None:
                continue
            image, transform = tile
            r, c = nearest_pixels(transform, image.shape[:2], lon[sel], lat[sel])
            idx = np.flatnonzero(sel)
            rgb[idx] = image[r, c]
            covered[idx] = True
        return rgb, covered


def render_imagery_frame(mosaic: TileMosaic, view: CameraView, rows_per_chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """``(rgb uint8 (rows, cols, 3), covered bool (rows, cols))`` - imagery resampled to the camera grid.

    Each pixel's ray is intersected with the flat ground (ENU), converted to
    WGS84 and sampled from the tile under it. Processed ``rows_per_chunk``
    image rows at a time to bound memory for large sensors.
    """
    rows, cols = view.shape
    out = np.zeros((rows, cols, 3), dtype=np.uint8)
    covered = np.zeros((rows, cols), dtype=bool)
    footprint = view.footprint_wgs84()
    for at, lon, lat in ground_under_pixels(view, rows_per_chunk):
        rgb, cov = mosaic.sample(lon, lat, footprint)
        out[at] = rgb.reshape(*lon.shape, 3)
        covered[at] = cov.reshape(lon.shape)
    return out, covered
