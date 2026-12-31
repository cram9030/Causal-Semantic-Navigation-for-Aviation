"""V1, V8 and V11: how large the errors are, and the causal diagram of any slice behind them.

One self-contained page. The top half shows the error distribution over every
solved slice; each dot is a slice, and clicking it opens that slice below:
the camera frame with its detections, where the slice sits in the chain, how
its CSJ rows are connected through streets and intersections, the slice's causal diagram
with every node's value and probability tables, what the partial detections
changed, and the competing sets of IDs. Runs with different noise sets can be
compared.
``static/slice_inspector.js`` draws it.

The solver's values come from `csnav.causal_model.trace` and hold no truth;
this module adds the truth, always labelled as such.
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from csnav.causal_model.config import NOISE_VALUES, Mechanisms
from csnav.causal_model.localization import StateBelief
from csnav.causal_model.slice_dag_spec import PLATES, SLICE_DAG, SliceDAGSpec
from csnav.causal_model.tables import mechanism_tables, within_table
from csnav.scene_graph.slice_builder import SliceEvidence
from csnav.scene_graph.slice_pose import SlicePose
from csnav.sim.slice_scoring import SliceScore, as_row

_STATIC = Path(__file__).with_name("static")
#: Noise sets are told apart by color; more than this many cannot be, for every reader.
MAX_NOISE_SETS = 3

#: Column, row of every node. Columns run from the world (left) to the answer (right).
LAYOUT: dict[str, tuple[float, float]] = {
    "noise_x": (0, 0), "xprev": (0, 1), "attitude": (0, 2), "prev": (0, 3),
    "x": (1, 0.5), "FoV": (2, 1), "pred": (1, 3), "hat_FoV": (2, 3), "noise_L": (3, 0), "Image": (3, 1), "Label": (4, 1),
    "street": (0, 4.7), "street_state": (1, 4.7), "street_hat_prev": (1, 5.7), "street_hat": (2, 5.7),
    "occ_prev": (0, 7.2), "noise_O": (0, 8.2), "segment": (0, 10.2), "occ": (1, 7.2), "occ_hat_prev": (1, 8.2), "occ_hat": (2, 8.2),
    "presence": (4, 7.5),
    "loc": (2, 9.3), "FoC": (2, 10.3), "bearing": (2, 11.3), "noise_loc": (3, 8.9), "noise_FoC": (3, 9.9), "noise_bearing": (3, 10.9),
    "loc_hat": (4, 9.3), "FoC_hat": (4, 10.3), "bearing_hat": (4, 11.3),
    "inter": (0, 14.3), "occ_j": (1, 13.1), "occ_j_hat": (2, 13.1), "presence_j": (4, 13.1),
    "center": (2, 14.3), "legs": (2, 15.3), "radius": (2, 16.3), "noise_center": (3, 13.9), "noise_legs": (3, 14.9), "noise_radius": (3, 15.9),
    "center_hat": (4, 14.3), "legs_hat": (4, 15.3), "radius_hat": (4, 16.3),
    "upd": (5, 8.8),
}  # fmt: skip


def diagram(spec: SliceDAGSpec = SLICE_DAG) -> dict[str, Any]:
    """The causal diagram as the page draws it: nodes with a position, edges, and what each plate is called."""
    nodes = [
        {"id": n.id, "symbol": n.symbol, "label": n.label, "kind": n.kind, "plate": n.plate, "mechanism": n.mechanism,
         "x": LAYOUT[n.id][0], "y": LAYOUT[n.id][1]}
        for n in spec.nodes.values()
    ]  # fmt: skip
    return {"nodes": nodes, "edges": [list(e) for e in spec.edges], "plates": {k: v for k, v in PLATES.items() if v}}


def _jpeg(rgb: np.ndarray, width_px: int) -> str:
    img = Image.fromarray(rgb)
    if img.width > width_px:
        img = img.resize((width_px, round(img.height * width_px / img.width)), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def frame_rgb(image: np.ndarray | None, semantic: np.ndarray, road: int, junction: int) -> np.ndarray:
    """The camera image (grey without one) with the segmentation tinted in, ``uint8 (rows, cols, 3)``."""
    base = image.astype(float) if image is not None else np.full((*semantic.shape, 3), 90.0)
    for cls, tint in ((road, (255, 230, 0)), (junction, (220, 0, 220))):
        mask = semantic == cls
        base[mask] = 0.7 * base[mask] + 0.3 * np.asarray(tint, dtype=float)
    return base.clip(0, 255).astype(np.uint8)


def _project(pose: SlicePose, parts: Sequence[np.ndarray], delta: np.ndarray) -> list[list[list[float]]]:
    """Ground polylines (slice ENU, meters) as pixels seen from the predicted state moved by ``delta``
    (east m, north m, relative height)."""
    position = (float(delta[0]), float(delta[1]), pose.ground_height_m + (1.0 + float(delta[2])) * pose.agl_m)
    cols, rows = pose.camera.image_width_px, pose.camera.image_height_px
    out = []
    for part in parts:
        steps = np.diff(part, axis=0)
        dense = [part[:1]] + [a + np.linspace(0, 1, max(int(np.hypot(*d) / 5.0), 1) + 1)[1:, None] * d
                              for a, d in zip(part[:-1], steps)]  # fmt: skip
        xy = np.vstack(dense)
        u, v = pose.camera.ground_to_pixel(xy[:, 0], xy[:, 1], position, pose.attitude, pose.ground_height_m)
        keep = np.isfinite(u) & np.isfinite(v) & (u > -40) & (u < cols + 40) & (v > -40) & (v < rows + 40)
        points = np.column_stack([u, v])[keep]
        if len(points) >= 2:
            out.append([[round(float(a), 1), round(float(b), 1)] for a, b in points])
    return out


@dataclass(frozen=True)
class RunView:
    """One slice as one run solved it. A run is a noise set and a solver, ``"<noise set>/<solver mode>"``.

    ``trace`` is `trace_slice`'s output; ``scores`` holds ``prediction`` and
    ``updated``; ``truth_enu`` the true position in this run's slice frame
    (m); ``true_rows`` detection -> meters of each CSJ row truly under it;
    ``right`` detection -> whether the CSJ rows given are right.
    """

    evidence: SliceEvidence
    trace: Mapping[str, Any]
    belief: StateBelief
    scores: Mapping[str, SliceScore]
    truth_enu: np.ndarray
    true_rows: Mapping[int, Mapping[str, float]]
    right: Mapping[int, bool]

    def to_dict(self) -> dict[str, Any]:
        """The run as the page reads it."""
        pose, at = self.evidence.pose, self.truth_enu
        moved = np.array([at[0], at[1], (at[2] - pose.ground_height_m) / pose.agl_m - 1.0])
        views = {"prediction": np.zeros(3), "truth": moved, "updated": self.belief.mean}
        lines = {
            k.segment_id: {name: _project(pose, k.parts_enu, delta) for name, delta in views.items()}
            for k in self.evidence.candidates.roads if k.segment_id in self.trace["rows"]
        }  # fmt: skip
        scores = {name: {k: v if not isinstance(v, float) else round(v, 4) if math.isfinite(v) else None
                         for k, v in as_row(s).items()} for name, s in self.scores.items()}  # fmt: skip
        truth = {
            "x": {"east_m": round(float(at[0]), 3), "north_m": round(float(at[1]), 3),
                  "height_change_m": round(float(at[2] - pose.position_enu[2]), 3)},
            "rows": {str(d): {k: round(m, 1) for k, m in rows.items() if m >= 1.0} for d, rows in self.true_rows.items()},
            "right": {str(d): bool(ok) for d, ok in self.right.items()},
        }  # fmt: skip
        before, after = self.evidence.prediction.sigma_lat_m, self.trace["nodes"]["upd"]
        spread = [within_table("P(true position within a distance of the prediction)", (before, before))]
        tables = {
            "pred": spread, "noise_x": spread,
            "upd": [within_table("P(true position within a distance of the answer), if the IDs are right",
                                 (after["sigma_east_m"], after["sigma_north_m"]))],
        }  # fmt: skip
        return {"trace": self.trace, "lines": lines, "scores": scores, "truth": truth, "tables": tables}


class SliceInspector:
    """Collects solved slices and writes the page. Hold only as many as one page can show (the caller bounds it).

    ``noise_sets`` are the sets behind the runs, shown side by side. ``chained``
    says whether each slice started from the previous one's answer.
    """

    def __init__(
        self, title: str, noise_sets: Mapping[str, Mechanisms], notes: Sequence[str] = (), image_px: int = 640,
        chained: bool = True,
    ) -> None:  # fmt: skip
        if len(noise_sets) > MAX_NOISE_SETS:
            raise ValueError(f"the page compares at most {MAX_NOISE_SETS} noise sets, got {len(noise_sets)}")
        self.title, self.notes, self.image_px, self.chained = title, tuple(notes), image_px, chained
        self.noise = {name: {k: getattr(m, k) for k in NOISE_VALUES} for name, m in noise_sets.items()}
        self.tables = {name: mechanism_tables(m) for name, m in noise_sets.items()}
        self.slices: list[dict[str, Any]] = []

    def add(self, track: int, index: int, image: np.ndarray, runs: Mapping[str, RunView], road_outside_mask: Mapping[str, float],
            facts: str = "") -> None:  # fmt: skip
        """One slice, solved by every run. ``image`` is `frame_rgb`; ``road_outside_mask``: the share of
        each CSJ row's mapped road surface that the masks do not show. ``facts`` is a line about the masks."""
        pixels = next(iter(runs.values())).evidence.observation.pixels  # the same frame in every run
        detections = [
            {"id": r.instance_id, "kind": "road", "px": np.round(np.asarray(r.polyline_px, dtype=float).reshape(-1, 2), 1).tolist()}
            for r in pixels.roads
        ] + [
            {"id": q.instance_id, "kind": "junction", "px": [np.round(q.centroid_px, 1).tolist()], "r": round(float(q.radius_px), 1)}
            for q in pixels.intersections
        ]  # fmt: skip
        self.slices.append({
            "track": int(track), "index": int(index), "image": _jpeg(image, self.image_px),
            "size": [int(image.shape[1]), int(image.shape[0])], "detections": detections,
            "runs": {name: run.to_dict() for name, run in runs.items()},
            "outside": {k: round(float(v), 3) for k, v in road_outside_mask.items()}, "facts": facts,
        })  # fmt: skip

    def build(self) -> str:
        """The page as HTML."""
        if not self.slices:
            raise ValueError("no slices to show")
        data = {"dag": diagram(), "runs": list(self.slices[0]["runs"]), "noise": self.noise, "tables": self.tables, "chained": self.chained, "slices": self.slices}
        payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
        page = (_STATIC / "slice_inspector.html").read_text(encoding="utf-8")
        parts = {
            "TITLE": html.escape(self.title),  # placeholders are filled in this order; DATA last
            "NOTES": "".join(f"<p>{html.escape(n)}</p>" for n in self.notes),
            "STYLE": (_STATIC / "slice_inspector.css").read_text(encoding="utf-8"),
            "SCRIPT": (_STATIC / "slice_inspector.js").read_text(encoding="utf-8"),
            "DATA": payload,
        }
        for key, value in parts.items():
            page = page.replace(f"{{{{{key}}}}}", value)
        return page

    def save(self, path: str | Path) -> Path:
        """Write the page."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.build(), encoding="utf-8")
        return path
