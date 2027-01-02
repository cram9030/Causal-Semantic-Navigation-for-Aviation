"""The labeling tool's local server: a small JSON API over the label files, and one window's imagery at a time.

`LabelingApp` holds everything the page can ask for, without HTTP; `serve`
puts it behind the standard library's server on ``127.0.0.1``. The page sends
back only what a person decides (polygons, flags, notes, shifts); geometry,
fingerprints and shares are always computed here.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import asdict
from datetime import datetime, timezone
from functools import cached_property
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from csnav.data.imagery import read_tile
from csnav.geometry import shapes
from csnav.geometry.local_frame import LocalFrame
from csnav.occlusion_labels.config import STATES, WIDTH_CLASSES, Block, width_class
from csnav.occlusion_labels.project import LabelingProject
from csnav.occlusion_labels.rows import WindowRow, junction_circle, junction_ids, shift_handle
from csnav.occlusion_labels.sampler import INTERSECTIONS, GroupProgress, RepeatReport, not_counted_because, repeat_report, repeats_due
from csnav.occlusion_labels.storage import (
    MAP_ERRORS,
    MISMATCHES,
    MOVABLE,
    REAL_WIDTH_RANGE_M,
    RowLabel,
    RowState,
    WindowLabel,
)
from csnav.occlusion_labels.tiles import WindowTiles
from csnav.segmentation.windows import stitch_tiles

logger = logging.getLogger(__name__)

#: Stitched windows kept in memory (a JPEG of a few MB each): the open one and its neighbours in the queue.
IMAGES_KEPT = 4
MAX_REQUEST_BYTES = 16_000_000


class RequestError(Exception):
    """A request that cannot be served: an HTTP status and a message for the person labeling."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class LabelingApp:
    """The labeling tool's state. ``encode`` turns an RGB array into JPEG bytes."""

    def __init__(self, project: LabelingProject, encode: Callable[[Any], bytes]) -> None:
        self.project, self.config, self.store = project, project.config, project.store
        self._encode = encode
        self._sampler = project.sampler()
        self._lock = threading.RLock()  # label files, sampler and download status
        self._image_lock = threading.Lock()  # one window is stitched at a time
        self._images: OrderedDict[tuple[str, Block], bytes] = OrderedDict()
        self._changed: dict[tuple[str, Block], list[str]] = {}
        self._download: dict[str, Any] = {"running": False, "done": 0, "total": 0, "error": None}

    # ------------------------------------------------------------------ map view

    @cached_property
    def streets(self) -> dict[str, Any]:
        """Centerlines and junction circles of the labeling windows, WGS84 GeoJSON, each drawn once."""
        lines, circles = {}, {}
        for block in self.project.windows:
            found = self.project.rows(block)
            for row in found.rows:
                if row.object_id not in lines:
                    lines[row.object_id] = _feature(shapes.to_wgs84(row.centerline, found.frame), name=row.name or "unnamed")
            for name, junction in zip(junction_ids(found), found.junctions, strict=True):
                circles.setdefault(name, _feature(shapes.to_wgs84(junction_circle(junction).simplify(0.05), found.frame)))
        return {"centerlines": _collection(lines.values()), "junctions": _collection(circles.values())}

    def overview(self) -> dict[str, Any]:
        """Every window's status, the groups' progress, what to label next and what could be downloaded."""
        with self._lock:
            blocked = self.project.unavailable()
            progress = self._sampler.progress(blocked)
            needed = self._sampler.needed(progress, blocked, self.config.fetch_batch_windows)
            windows = []
            for vintage in self.project.vintages:
                for block, window in self.project.windows.items():
                    label = self.project.labeled(vintage, block)
                    status = label.status if label else "skipped" if block in blocked[vintage] else "to do"
                    windows.append({"vintage": vintage, "block": list(block), "status": status,
                                    "bounds": list(window.site.bounds), "classes": sorted(window.rows_per_class),
                                    "changed": self._changed.get((vintage, block), [])})  # fmt: skip
            repeats, report = self._repeats()
            due = [(v, b, True) for v, b in repeats]
            queue = due + [(v, w.site.block, False) for v, w in needed]
            return {
                "windows": windows,
                "next": [{"vintage": v, "block": list(b), "repeat": r} for v, b, r in queue[:2]],
                "groups": [self._group(g) for g in progress],
                "intersections": [self._group(self._sampler.group(v, INTERSECTIONS, blocked[v]))
                                  for v in self.project.vintages],
                "remaining": {v: self._sampler.remaining(v, progress, blocked[v]) for v in self.project.vintages},
                "skipped": {v: len(b) for v, b in blocked.items()},
                "repeats": {"due": len(due), "windows": report.windows, "rows": report.states.rows,
                            "same": report.states.same, "kappa": report.states.kappa,
                            "median_share_difference": report.median_share_difference},
                "to_download": self._to_download([(v, w.site.block) for v, w in needed]),
                "download": dict(self._download),
            }  # fmt: skip

    def _repeats(self) -> tuple[list[tuple[str, Block]], RepeatReport]:
        """Windows to label again now (those begun first), and how the finished second labelings compare."""
        done, begun, seen = {}, [], set()
        for vintage in self.project.vintages:
            for block in self.project.windows:
                first = self.project.labeled(vintage, block)
                if first is None or not first.done:
                    continue
                done[vintage, block] = first.finished_utc or ""
                second = self.project.labeled(vintage, block, repeat=True)
                if second is None:
                    continue
                seen.add((vintage, block))
                if not second.done:
                    begun.append((vintage, block))
        pairs = [pair for v in self.project.vintages for pair in self.project.repeat_pairs(v)]
        return begun + repeats_due(done, seen, self.config), repeat_report(pairs, self.config.min_visible_m)

    def _group(self, g: GroupProgress) -> dict[str, Any]:
        p, f = g.posterior, g.forecast
        return {"vintage": g.vintage, "width_class": g.width_class, "done": g.done, "windows": len(g.counts),
                "rows": p.rows_by_state(), "rates": p.rates_by_state(),
                "half_width": p.half_width, "unsure": g.unsure, "map_errors": g.map_errors,
                "too_many_unsure": g.unsure_share > self.config.precision.unsure_warn_share,
                "forecast": None if f is None else asdict(f)}  # fmt: skip

    # ------------------------------------------------------------------ downloads

    def _to_download(self, windows: list[tuple[str, Block]]) -> dict[str, Any]:
        """The windows among these with tiles never asked for, and their estimated size in MB."""
        todo = [(v, b, len(self.project.imagery[v].window(self.project.windows[b].site).unfetched)) for v, b in windows]
        tiles = sum(n for _, _, n in todo)
        return {"windows": [{"vintage": v, "block": list(b)} for v, b, n in todo if n], "tiles": tiles,
                "mb": tiles * self.config.tile_estimate_kb / 1000.0}  # fmt: skip

    def download(self, windows: list[tuple[str, Block]]) -> dict[str, Any]:
        """Start fetching these windows in the background, one batch at most; `download_status` reports on it."""
        if not 1 <= len(windows) <= self.config.fetch_batch_windows:
            raise RequestError(400, f"between 1 and {self.config.fetch_batch_windows} windows can be downloaded at a time")
        for vintage, block in windows:
            self._check(vintage, block)
        with self._lock:
            if self._download["running"]:
                raise RequestError(409, "a download is already running")
            self._download = {"running": True, "done": 0, "total": len(windows), "error": None}
        threading.Thread(target=self._fetch, args=(windows,), daemon=True).start()
        return self.download_status()

    def _fetch(self, windows: list[tuple[str, Block]]) -> None:
        error = None
        try:
            for vintage, block in windows:
                self.project.imagery[vintage].fetch(self.project.client(vintage), self.project.windows[block].site)
                with self._lock:
                    self._download["done"] += 1
        except Exception as exc:  # shown on the page; tiles already written are kept
            logger.exception("download failed")
            error = f"{type(exc).__name__}: {exc}"
        with self._lock:
            self.store.record_unavailable(self.project.unavailable())
            self._download.update(running=False, error=error)

    def download_status(self) -> dict[str, Any]:
        """Progress of the current or last download, counted in windows."""
        with self._lock:
            return dict(self._download)

    # ------------------------------------------------------------------ labeling view

    def _check(self, vintage: str, block: Block) -> None:
        if vintage not in self.project.imagery or block not in self.project.windows:
            raise RequestError(404, f"no labeling window {vintage} {block}")

    def _imagery(self, vintage: str, block: Block) -> WindowTiles:
        return self.project.imagery[vintage].window(self.project.windows[block].site)

    def window(self, vintage: str, block: Block, repeat: bool = False) -> dict[str, Any]:
        """One window as the page shows it. Opening a window writes nothing."""
        self._check(vintage, block)
        with self._lock:
            tiles = self._imagery(vintage, block)
            usable = tiles.usable(self.config.min_window_coverage)
            label = self.store.load(vintage, block, repeat)
            changed = self.project.changes(label) if label else []
            if label is None:
                self._check_repeat(vintage, block, repeat)
                label = self.project.fresh_label(vintage, block)
            elif not repeat:
                self._changed[vintage, block] = changed
            return self._describe(label, repeat) | {
                "imagery": "ready" if usable else "missing" if usable is False else "not downloaded",
                "download_mb": len(tiles.unfetched) * self.config.tile_estimate_kb / 1000.0, "changed": changed,
            }  # fmt: skip

    def _check_repeat(self, vintage: str, block: Block, repeat: bool) -> None:
        first = self.project.labeled(vintage, block)
        if repeat and (first is None or not first.done):
            raise RequestError(409, "only a finished window can be labeled a second time")

    def save(self, body: dict[str, Any]) -> dict[str, Any]:
        """Store what the page holds for a window and return it measured.

        ``version`` must be the one the page last received, so a window open in
        two tabs cannot be overwritten unseen. ``refresh`` takes over today's
        streets and imagery and reopens the window, keeping the polygons.
        """
        vintage, block, repeat = body["vintage"], tuple(body["block"]), bool(body.get("repeat", False))
        self._check(vintage, block)
        with self._lock:
            if body["version"] != self.store.version(vintage, block, repeat):
                raise RequestError(409, "this window was changed somewhere else: reload it before going on")
            label = self.store.load(vintage, block, repeat)
            first_save = label is None
            if first_save or body.get("refresh"):
                if not self._imagery(vintage, block).usable(self.config.min_window_coverage):
                    raise RequestError(409, "this window's imagery is not on disk, so it cannot be labeled yet")
                if first_save:
                    self._check_repeat(vintage, block, repeat)
                label = self.project.fresh_label(vintage, block)
            try:
                _apply(label, body["edit"])
                if body.get("refresh"):
                    label.status = "started"
                if label.status == "done":
                    label.finished_utc = label.finished_utc or datetime.now(timezone.utc).isoformat(timespec="seconds")
                else:
                    label.finished_utc = None
                label.validate()
                described = self._describe(label, repeat)  # before writing: what cannot be measured is not saved
            except (KeyError, TypeError, ValueError) as exc:
                raise RequestError(400, f"could not save this window: {exc}") from exc
            self.store.save(label, repeat)
            if not repeat and (body.get("refresh") or first_save):
                self._changed.pop((vintage, block), None)
            return described | {"version": self.store.version(vintage, block, repeat)}

    def _describe(self, label: WindowLabel, repeat: bool) -> dict[str, Any]:
        found = label.geometry()
        rows, junctions = label.states(self.config.state_cutoffs)
        by_id = {r.object_id: r for r in found.rows}
        labels = {r.object_id: r for r in label.rows}
        there = {j.junction_id: j for j in label.junctions}
        xmin, ymin, xmax, ymax = label.bounds
        size = found.frame.to_enu(ymax, xmax)  # the frame is anchored at the window's centre
        return {
            "vintage": label.vintage, "block": list(label.block), "bounds": list(label.bounds), "repeat": repeat,
            "version": self.store.version(label.vintage, label.block, repeat), "status": label.status,
            "meters_per_degree": [2 * size.east / (xmax - xmin), 2 * size.north / (ymax - ymin)],
            "polygons": label.polygons,
            "rows": [self._row(state, labels[state.key], by_id[state.key], found.frame) for state in rows],
            "junctions": [self._measured(state, found.frame) | {
                "note": there[state.key].note, "counted": not_counted_because(state, self.config) is None} for state in junctions],
        }  # fmt: skip

    @staticmethod
    def _measured(state: RowState, frame: LocalFrame) -> dict[str, Any]:
        return {"id": state.key, "share": state.share, "state": state.state, "unsure": state.unsure,
                "map_error": state.map_error,
                "outline": mapping(shapes.to_wgs84(state.outline, frame))}  # fmt: skip

    def _row(self, state: RowState, label: RowLabel, row: WindowRow, frame: LocalFrame) -> dict[str, Any]:
        handle = None
        if state.visible_m > 0.0:
            at, left = shift_handle(row, label.shift_m)
            point = frame.to_wgs84(*at)
            handle = {"lon": point.lon, "lat": point.lat, "left": list(left)}
        name = width_class(row.recorded_width_m, self.config.width_class_edges_m)
        why = not_counted_because(state, self.config)
        return self._measured(state, frame) | {
            "name": label.name, "width_m": label.width_m, "width_class": name, "visible_m": state.visible_m,
            "centerline": mapping(shapes.to_wgs84(row.centerline, frame)), "handle": handle, "note": label.note,
            "mismatch": label.mismatch, "shift_m": label.shift_m,
            "real_width_m": label.real_width_m, "counted": why is None, "not_counted_because": why,
        }  # fmt: skip

    def image(self, vintage: str, block: Block) -> bytes:
        """A window's own imagery at native resolution, as JPEG."""
        self._check(vintage, block)
        key = (vintage, block)
        with self._image_lock:
            if key not in self._images:
                tiles = self._imagery(vintage, block)
                if not tiles.usable(self.config.min_window_coverage):
                    raise RequestError(404, "this window's imagery is not on disk")
                _, image, _ = stitch_tiles(self.project.windows[block].site.bounds, [read_tile(p) for p in tiles.paths])
                self._images[key] = self._encode(image)
                while len(self._images) > IMAGES_KEPT:
                    self._images.popitem(last=False)
            self._images.move_to_end(key)
            return self._images[key]

    def check_saved_labels(self) -> None:
        """Compare every saved label with the streets and imagery on disk; `overview` shows what it finds."""
        with self._lock:
            self.store.record_unavailable(self.project.unavailable())
        for vintage in self.project.vintages:
            for block in self.store.blocks(vintage):
                with self._lock:
                    label = self.store.load(vintage, block)
                    self._changed[vintage, block] = self.project.changes(label) if label else []


def _apply(label: WindowLabel, edit: dict[str, Any]) -> None:
    """Copy a person's decisions onto a label. Rows the label does not have are ignored (streets may have changed)."""
    label.polygons = [[[float(lon), float(lat)] for lon, lat in ring] for ring in edit["polygons"]]
    label.status = edit["status"]
    for row in label.rows:
        if row.object_id in edit["rows"]:
            new = edit["rows"][row.object_id]
            if new["mismatch"] not in MISMATCHES:
                raise ValueError(f"unknown mismatch {new['mismatch']!r}")
            row.mismatch, row.shift_m = new["mismatch"], float(new["shift_m"])
            width = new["real_width_m"]
            row.real_width_m = None if width is None else float(width)
            row.unsure, row.note = bool(new["unsure"]), str(new["note"])
    for junction in label.junctions:
        if junction.junction_id in edit["junctions"]:
            new = edit["junctions"][junction.junction_id]
            junction.map_error = bool(new["map_error"])
            junction.unsure, junction.note = bool(new["unsure"]), str(new["note"])


def _feature(geometry: BaseGeometry, **properties: Any) -> dict[str, Any]:
    return {"type": "Feature", "geometry": mapping(geometry), "properties": properties}


def _collection(features: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return {"type": "FeatureCollection", "features": list(features)}


def page_options(app: LabelingApp) -> dict[str, Any]:
    """The settings the page needs to word things."""
    precision = app.config.precision
    return {"vintages": list(app.project.vintages), "width_classes": list(WIDTH_CLASSES), "states": list(STATES),
            "mismatches": list(MISMATCHES), "map_errors": list(MAP_ERRORS),
            "movable": list(MOVABLE), "real_width_range_m": list(REAL_WIDTH_RANGE_M),
            "target_half_width": precision.target_half_width, "ci": precision.ci,
            "width_class_edges_m": list(app.config.width_class_edges_m),
            "unsure_warn_share": precision.unsure_warn_share}  # fmt: skip


def make_server(app: LabelingApp, page: str, host: str, port: int) -> ThreadingHTTPServer:
    """An HTTP server for ``app`` with ``page`` at ``/``; call ``serve_forever`` on it."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_request(self, *args: Any) -> None:
            """Say nothing about ordinary requests; errors are logged where they are caught."""

        def _send(self, status: int, body: bytes, kind: str, cache: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def _answer(self, make: Callable[[], Any]) -> None:
            try:
                result, status = make(), 200
            except RequestError as exc:
                result, status = {"error": str(exc)}, exc.status
            except (KeyError, TypeError, ValueError) as exc:
                result, status = {"error": f"bad request: {type(exc).__name__}: {exc}"}, 400
            except Exception as exc:
                result, status = {"error": f"{type(exc).__name__}: {exc}"}, 500
                logger.exception("request %s failed", self.path)
            if isinstance(result, bytes):
                self._send(status, result, "image/jpeg", "private, max-age=3600")
            else:
                self._send(status, json.dumps(result).encode(), "application/json")

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/":
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            routes: dict[str, Callable[[], Any]] = {
                "/api/overview": app.overview, "/api/streets": lambda: app.streets, "/api/download": app.download_status,
                "/api/window": lambda: app.window(*_window_of(query), repeat=query.get("repeat") == "1"),
                "/api/image": lambda: app.image(*_window_of(query)),
            }  # fmt: skip
            if url.path not in routes:
                return self._send(404, b"not found", "text/plain")
            self._answer(routes[url.path])

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            # A page from another site can only send JSON after a preflight request, which this server refuses.
            if self.headers.get_content_type() != "application/json" or length > MAX_REQUEST_BYTES:
                self.close_connection = True
                return self._send(415, b"expected a JSON body", "text/plain")
            body = self.rfile.read(length)
            routes: dict[str, Callable[[], Any]] = {
                "/api/window": lambda: app.save(json.loads(body)),
                "/api/download": lambda: app.download([(w["vintage"], tuple(w["block"])) for w in json.loads(body)["windows"]]),
            }
            if self.path not in routes:
                return self._send(404, b"not found", "text/plain")
            self._answer(routes[self.path])

    return ThreadingHTTPServer((host, port), Handler)


def _window_of(query: dict[str, str]) -> tuple[str, Block]:
    match = re.fullmatch(r"(\d+),(\d+)", query["block"])
    if match is None:
        raise RequestError(400, f"block must be 'row,col', got {query['block']!r}")
    return query["vintage"], (int(match[1]), int(match[2]))
