"""Finished occlusion labels as a layer the V5 feature map picks up, and the colors both occlusion views use.

The layer is a script file beside ``feature_map.html``, not part of it: labels
change often, and rebuilding that map means rerunning the calibration. The map
loads the file when it is there (``static/occlusion_layer.js``).
"""

from __future__ import annotations

import html
from collections.abc import Iterable
from typing import Any

from shapely.geometry import box, mapping

from csnav.geometry import shapes
from csnav.occlusion_labels.config import OcclusionLabelConfig, width_class
from csnav.occlusion_labels.storage import WindowLabel
from csnav.viz.style import LANDMARK_COLOR
from csnav.viz.window_selector import _js_string as js_literal

# These colors live here, not in `csnav.viz.style`: segmentation training depends on that file, and an
# edit there makes DVC want to train again.
#: Outline of a CSJ road, the road being looked at, a drawn polygon.
OCCLUSION_ROAD_COLOR = LANDMARK_COLOR
OCCLUSION_SELECTED_COLOR = "#00E5FF"
OCCLUSION_POLYGON_COLOR = "#E040FB"

#: How much of a road is covered. Always shown with the word, never as color alone.
OCCLUSION_STATE_COLORS = {"clear": "#009E73", "partial": "#E69F00", "hidden": "#D55E00"}

#: A labeling window's status. Always shown with a symbol or the word as well.
WINDOW_STATUS_COLORS = {"to do": "#FFFFFF", "started": "#E69F00", "done": "#009E73", "skipped": "#999999"}

#: A row or junction left out of the rates.
LEFT_OUT_COLOR = "#999999"

#: The file the feature map looks for in its own directory.
LAYER_FILE = "occlusion_layer.js"


def _feature(geometry: Any, info: list[str], **style: Any) -> dict[str, Any]:
    return {"type": "Feature", "geometry": mapping(geometry),
            "properties": {"info": "<br>".join(html.escape(line) for line in info), **style}}  # fmt: skip


def _window_features(label: WindowLabel, config: OcclusionLabelConfig) -> dict[str, list[dict[str, Any]]]:
    """One window's polygons and its row and junction outlines colored by state, WGS84."""
    where = f"{label.vintage} window {label.block[0]}-{label.block[1]}"
    frame = label.geometry().frame
    polygons = [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[*ring, ring[0]]]},
                 "properties": {"info": html.escape(f"{where}: covers the road"), "color": OCCLUSION_POLYGON_COLOR}}
                for ring in label.polygons]  # fmt: skip
    outlines = [_feature(box(*label.bounds), [where], color="#FFFFFF", fill=False)]
    names = {r.object_id: r.name or "unnamed road" for r in label.rows}
    notes = {r.object_id: r for r in label.rows} | {j.junction_id: j for j in label.junctions}
    rows, junctions = label.states(config.state_cutoffs)
    for state in (*rows, *junctions):
        source = notes[state.key]
        kind = (f"road {state.key}, {width_class(state.recorded_width_m, config.width_class_edges_m) or 'no recorded width'}"
                if state.key in names else f"intersection {state.key}")  # fmt: skip
        why = ("map error" if state.map_error else "unsure" if state.unsure
               else "counted in the neighbouring window" if state.in_earlier_window
               else "too little of it in view" if state.visible_m < config.min_visible_m else None)  # fmt: skip
        info = [names.get(state.key, "intersection"), kind, f"{state.share:.0%} covered: {state.state}"]
        info += [f"not counted: {why}"] if why else []
        info += [f"map outline: {source.mismatch}"] if getattr(source, "mismatch", "ok") != "ok" else []
        info += [f"note: {source.note}"] if source.note else []
        color = LEFT_OUT_COLOR if state.map_error or state.unsure else OCCLUSION_STATE_COLORS[state.state]
        outlines.append(_feature(shapes.to_wgs84(state.outline, frame), info, color=color, fill=True))
    return {"outlines": outlines, "polygons": polygons}


def occlusion_layer_script(labels: Iterable[WindowLabel], config: OcclusionLabelConfig) -> str:
    """The layer file: finished windows only, by vintage. An unfinished one would read as clear."""
    vintages: dict[str, dict[str, Any]] = {}
    for label in labels:
        if label.status != "done":
            continue
        layers = vintages.setdefault(label.vintage, {"windows": 0, "outlines": [], "polygons": []})
        layers["windows"] += 1
        for name, features in _window_features(label, config).items():
            layers[name] += features
    data = {"vintages": vintages, "colors": OCCLUSION_STATE_COLORS, "left_out": LEFT_OUT_COLOR}
    return f"csnavOcclusionLayer({js_literal(data)});\n"
