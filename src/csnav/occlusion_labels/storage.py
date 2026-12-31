"""One JSON file per labeled window and vintage: the polygons, the fields, and the geometry they were drawn against.

Files are replaced atomically, so a crash leaves the last saved version. Each
carries the centerline and width of every row and every junction circle it
shows, so covered shares can be recomputed without the street snapshot.
Coordinates are WGS84 degrees; areas and lengths are computed in the window's
local ENU meters.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid

from csnav.data.street_topology import Junction
from csnav.geometry import shapes
from csnav.geometry.local_frame import LocalFrame
from csnav.occlusion_labels.config import Block, state_of
from csnav.occlusion_labels.rows import (
    WindowRow,
    WindowRows,
    covered_share,
    junction_circle,
    junction_ids,
    row_outline,
    window_region,
)
from csnav.segmentation.windows import Bounds, WindowSite

SCHEMA_VERSION = 1
STATUSES = ("started", "done")
#: How a CSJ row compares with the road in the image.
MISMATCHES = ("ok", "shifted", "wrong width", "wrong shape", "not there")
#: Rows whose outline is not the real road's, so a share measured on it means nothing: left out of the rates.
#: A `shifted` row stays in, measured on its corrected outline; so does a `wrong width` one given its real width.
MAP_ERRORS = ("wrong width", "wrong shape", "not there")
#: Mismatches corrected by moving the outline sideways (a road with a wrong width is often off-centre too).
MOVABLE = ("shifted", "wrong width")
#: Real widths outside this range (meters) are taken for typing errors.
REAL_WIDTH_RANGE_M = (1.0, 100.0)

Coords = list[list[float]]


@dataclass
class RowLabel:
    """One CSJ row's fields. Lengths in meters; ``centerline`` parts in WGS84 ``[lon, lat]`` degrees.

    ``shift_m`` applies to `MOVABLE` rows: see `rows.row_outline` for its sign.
    ``real_width_m`` is the width seen in the image, for ``wrong width`` rows; the
    width class stays that of the recorded width, which is what the causal model knows.
    ``in_earlier_window``: the row is counted in a neighbouring window instead.
    """

    object_id: str
    name: str | None
    recorded_width_m: float | None
    width_m: float
    centerline: list[Coords]
    in_earlier_window: bool = False
    mismatch: str = "ok"
    shift_m: float = 0.0
    real_width_m: float | None = None
    unsure: bool = False
    note: str = ""

    @property
    def map_error(self) -> bool:
        """Whether the outline is still not the real road's, which leaves the row out of the rates."""
        return self.mismatch in MAP_ERRORS and self.real_width_m is None


@dataclass
class JunctionLabel:
    """One junction's fields; ``center`` WGS84 ``[lon, lat]`` degrees, ``radius_m`` meters.

    ``map_error``: its circle is not where the real junction is, so it is left out of the rates.
    """

    junction_id: str
    center: list[float]
    radius_m: float
    segment_ids: list[str]
    in_earlier_window: bool = False
    map_error: bool = False
    unsure: bool = False
    note: str = ""


@dataclass(frozen=True)
class RowState:
    """A row or junction with its covered share (0-1) and state.

    ``visible_m`` is ``nan`` for a junction; ``outline`` is what the share was measured on, ENU meters.
    """

    key: str
    share: float
    state: str
    unsure: bool
    map_error: bool
    in_earlier_window: bool
    recorded_width_m: float | None
    visible_m: float
    outline: BaseGeometry = field(repr=False, compare=False)


@dataclass(frozen=True)
class LabeledWindow:
    """What the statistics need from one label: whether it is finished, when, and its states."""

    status: str
    finished_utc: str | None
    rows: tuple[RowState, ...]
    junctions: tuple[RowState, ...]

    @property
    def done(self) -> bool:
        """Whether the window was marked finished; only then does it count."""
        return self.status == "done"


@dataclass
class WindowLabel:
    """Everything drawn and recorded for one window in one vintage.

    ``polygons`` are WGS84 rings; ``finished_utc`` the ISO time it was marked done.
    """

    vintage: str
    block: Block
    bounds: Bounds
    rows: list[RowLabel]
    junctions: list[JunctionLabel]
    imagery_fingerprint: str
    streets_fingerprint: str
    polygons: list[Coords] = field(default_factory=list)
    status: str = "started"
    finished_utc: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    @property
    def done(self) -> bool:
        """Whether the window was marked finished; only then does it count."""
        return self.status == "done"

    def validate(self) -> None:
        """Raise ``ValueError`` on a field the tool could not have meant."""
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        for row in self.rows:
            if row.mismatch not in MISMATCHES:
                raise ValueError(f"mismatch must be one of {MISMATCHES}, got {row.mismatch!r}")
            if row.shift_m and row.mismatch not in MOVABLE:
                raise ValueError(f"row {row.object_id} has a shift but is not marked {' or '.join(MOVABLE)}")
            if row.real_width_m is not None:
                low, high = REAL_WIDTH_RANGE_M
                if row.mismatch != "wrong width":
                    raise ValueError(f"row {row.object_id} has a real width but is not marked wrong width")
                if not low <= row.real_width_m <= high:
                    raise ValueError(f"a road's real width must be {low:g} to {high:g} m, got {row.real_width_m:g}")
        if any(len(ring) < 3 for ring in self.polygons):
            raise ValueError("a polygon needs at least 3 points")

    def to_dict(self) -> dict[str, Any]:
        """The label as JSON-ready values, with the schema version."""
        return {"schema_version": SCHEMA_VERSION, **asdict(self), "block": list(self.block), "bounds": list(self.bounds)}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> WindowLabel:
        """Read `to_dict`'s output back; an unknown schema version raises ``ValueError``."""
        raw = dict(raw)
        version = raw.pop("schema_version", None)
        if version != SCHEMA_VERSION:
            raise ValueError(f"unknown occlusion label schema {version!r}, expected {SCHEMA_VERSION}")
        raw.update(block=tuple(raw["block"]), bounds=tuple(raw["bounds"]),
                   rows=[RowLabel(**r) for r in raw["rows"]],
                   junctions=[JunctionLabel(**j) for j in raw["junctions"]])  # fmt: skip
        return cls(**raw)

    def geometry(self) -> WindowRows:
        """The window's rows and junctions in local ENU meters, rebuilt from this file alone."""
        frame, window = window_region(self.bounds)
        junctions = []
        for j in self.junctions:
            at = frame.to_enu(j.center[1], j.center[0])
            junctions.append(Junction(at.east, at.north, tuple(j.segment_ids), j.radius_m, ()))
        circles = unary_union([junction_circle(j) for j in junctions])
        rows = []
        for r in self.rows:
            line = r.centerline[0] if len(r.centerline) == 1 else None
            line = shapes.to_enu(LineString(line) if line else MultiLineString(r.centerline), frame)
            rows.append(WindowRow(r.object_id, r.name, r.recorded_width_m, r.width_m, line,
                                  line.intersection(window).difference(circles)))  # fmt: skip
        return WindowRows(frame, window, tuple(rows), tuple(junctions))

    def covering(self, frame: LocalFrame) -> BaseGeometry:
        """Union of the polygons, ENU meters. A ring that crosses itself is repaired, not dropped."""
        return unary_union([make_valid(shapes.to_enu(Polygon(ring), frame)) for ring in self.polygons])

    def states(self, cutoffs: tuple[float, float]) -> tuple[list[RowState], list[RowState]]:
        """Rows and whole junctions with their covered share and state. Rows with no area in view are left out."""
        found = self.geometry()
        covering = self.covering(found.frame)
        rows = []
        for label, row in zip(self.rows, found.rows, strict=True):
            outline = row_outline(found, row, label.shift_m, label.real_width_m)
            if outline.area <= 0.0:
                continue
            share = covered_share(outline, covering)
            rows.append(_state(label.object_id, label, share, cutoffs, label.recorded_width_m, row.visible_m, outline))
        junctions = []
        for label, junction in zip(self.junctions, found.junctions, strict=True):
            if found.is_whole(junction):
                circle = junction_circle(junction)
                share = covered_share(circle, covering)
                junctions.append(_state(label.junction_id, label, share, cutoffs, None, float("nan"), circle))
        return rows, junctions


def _state(key: str, label: RowLabel | JunctionLabel, share: float, cutoffs: tuple[float, float],
           recorded_width_m: float | None, visible_m: float, outline: BaseGeometry) -> RowState:  # fmt: skip
    return RowState(key=key, share=share, state=state_of(share, cutoffs), unsure=label.unsure, map_error=label.map_error,
                    in_earlier_window=label.in_earlier_window, recorded_width_m=recorded_width_m,
                    visible_m=visible_m, outline=outline)  # fmt: skip


def streets_fingerprint(found: WindowRows) -> str:
    """Hash of the rows and junctions a window shows: changes when CSJ changes something *here*, not elsewhere."""
    content = [[r.object_id, r.recorded_width_m, r.width_m, _parts(shapes.to_wgs84(r.centerline, found.frame))]
               for r in found.rows]  # fmt: skip
    content.append([[list(j.segment_ids), round(j.radius_m, 3)] for j in found.junctions])
    return hashlib.sha256(json.dumps(content).encode()).hexdigest()


def _parts(geometry: BaseGeometry) -> list[Coords]:
    # 1e-8 degrees is about 1 mm.
    return [[[round(x, 8), round(y, 8)] for x, y in part] for part in shapes.line_parts(geometry)]


def new_label(vintage: str, site: WindowSite, found: WindowRows, repeated: Sequence[str],
              imagery_fingerprint: str) -> WindowLabel:  # fmt: skip
    """An untouched label for a window: every field at its default, status ``started``.

    ``repeated`` are the row and junction ids counted in an earlier window (`rows.repeated_items`).
    """
    rows = [RowLabel(r.object_id, r.name, r.recorded_width_m, r.width_m,
                     _parts(shapes.to_wgs84(r.centerline, found.frame)), r.object_id in repeated)
            for r in found.rows]  # fmt: skip
    junctions = []
    for name, j in zip(junction_ids(found), found.junctions, strict=True):
        at = found.frame.to_wgs84(j.east, j.north)
        junctions.append(JunctionLabel(name, [round(at.lon, 8), round(at.lat, 8)], j.radius_m, list(j.segment_ids),
                                       name in repeated))  # fmt: skip
    return WindowLabel(vintage, site.block, site.bounds, rows, junctions, imagery_fingerprint, streets_fingerprint(found))


def _replace(path: Path, content: Any) -> None:
    """Write JSON beside ``path``, flush it to disk, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with part.open("w", encoding="utf-8") as fh:
        json.dump(content, fh, indent=1)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    part.replace(path)


class LabelStore:
    """The label files under one directory: ``<root>/<vintage>/block_<row>_<col>.json``.

    Second labelings, made to check consistency, go to ``<root>/repeats/``
    under the same names and are never read as samples.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._measured: dict[tuple, tuple[tuple[int, int], LabeledWindow]] = {}

    def path(self, vintage: str, block: Block, repeat: bool = False) -> Path:
        """Where a window's label is, or would be."""
        base = self.root / "repeats" if repeat else self.root
        return base / vintage / f"block_{block[0]}_{block[1]}.json"

    def load(self, vintage: str, block: Block, repeat: bool = False) -> WindowLabel | None:
        """A saved label, or ``None`` when there is none."""
        path = self.path(vintage, block, repeat)
        return WindowLabel.from_dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None

    def version(self, vintage: str, block: Block, repeat: bool = False) -> str:
        """Hash of the saved file, ``""`` when there is none: tells whether someone else has saved since."""
        path = self.path(vintage, block, repeat)
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""

    def labeled(self, vintage: str, block: Block, cutoffs: tuple[float, float],
                repeat: bool = False) -> LabeledWindow | None:  # fmt: skip
        """A label's states, measured once per saved version of its file; ``None`` when there is no label."""
        path, key = self.path(vintage, block, repeat), (vintage, block, cutoffs, repeat)
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        stamp = (stat.st_mtime_ns, stat.st_ino)
        if key not in self._measured or self._measured[key][0] != stamp:
            label = self.load(vintage, block, repeat)
            rows, junctions = label.states(cutoffs)
            self._measured[key] = (stamp, LabeledWindow(label.status, label.finished_utc, tuple(rows), tuple(junctions)))
        return self._measured[key][1]

    def is_empty(self) -> bool:
        """Whether no window has been labeled yet, in any vintage."""
        return next(self.root.glob("*/block_*.json"), None) is None

    def blocks(self, vintage: str, repeat: bool = False) -> list[Block]:
        """The blocks with a label in a vintage, by file name."""
        directory = self.path(vintage, (0, 0), repeat).parent
        return [tuple(int(v) for v in p.stem.split("_")[1:]) for p in sorted(directory.glob("block_*.json"))]  # type: ignore[misc]

    def save(self, label: WindowLabel, repeat: bool = False) -> Path:
        """Write a new file beside the old one, flush it to disk, then rename it into place."""
        label.validate()
        path = self.path(label.vintage, label.block, repeat)
        _replace(path, label.to_dict())
        return path

    def unavailable(self) -> dict[str, set[Block]]:
        """Per vintage, the blocks recorded as having no usable imagery."""
        path = self.root / "unavailable.json"
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return {vintage: {tuple(b) for b in blocks} for vintage, blocks in raw.items()}

    def record_unavailable(self, blocks: Mapping[str, Collection[Block]]) -> None:
        """Add blocks to that record. It is kept with the labels because which windows were skipped decides the sample."""
        known = self.unavailable()
        merged = {v: known.get(v, set()) | set(blocks.get(v, ())) for v in {*known, *blocks}}
        merged = {v: b for v, b in sorted(merged.items()) if b}
        if merged != known:
            _replace(self.root / "unavailable.json", {v: sorted(map(list, b)) for v, b in merged.items()})

    def iter(self, vintage: str, repeat: bool = False) -> Iterator[WindowLabel]:
        """A vintage's labels, one at a time, by file name."""
        for block in self.blocks(vintage, repeat):
            yield self.load(vintage, block, repeat)
