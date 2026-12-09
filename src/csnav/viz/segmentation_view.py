"""Spot-check views for Phase 2 segmentation: split map, dataset preview, prediction gallery, report.

Every entry point consumes a *bounded* selection or a streaming iterator -
never a whole per-tile dataset (CLAUDE.md). Maps draw one ``folium.GeoJson``
layer per kind of geometry, and the split/error maps aggregate to spatial
*blocks*, so their size scales with area, not tile count.

Colours: the categorical slots below (blue / orange / aqua) are the
validated first three of the data-viz reference palette - they pass the
all-pairs colour-vision-deficiency checks, so they are safe on a map or an
image overlay where any two can touch. Two of them are below 3:1 contrast on
white, which is why every view also carries a legend and/or text labels.
Road/intersection label colours match `csnav.viz.style` and the ground-truth
gallery. Heatmaps use one sequential blue ramp.
"""

from __future__ import annotations

import csv
import html
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from csnav.data.ground_truth.labels import PanopticClass

# --- palette ------------------------------------------------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#9c9c9c"
TEXT = "#191919"
SEQUENTIAL_BLUE = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")

SPLIT_COLORS = {"train": BLUE, "val": ORANGE, "test": AQUA, "buffer": NEUTRAL}
ERROR_COLORS = {"missed": BLUE, "false_positive": ORANGE, "class_swap": AQUA}

ROAD_RGB = (240, 200, 8)  # csnav.viz.style.LANDMARK_COLOR
INTERSECTION_RGB = (255, 255, 255)  # csnav.viz.style.INTERSECTION_COLOR


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# --------------------------------------------------------------------------------------
# Image panels (used by TensorBoard canaries, the dataset preview and the gallery)
# --------------------------------------------------------------------------------------


def overlay_semantic(image: np.ndarray, semantic: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """uint8 ``(H, W, 3)`` image with road/intersection pixels tinted in the label colours."""
    out = image.astype(np.float32).copy()
    for cls, rgb in ((PanopticClass.ROAD, ROAD_RGB), (PanopticClass.INTERSECTION, INTERSECTION_RGB)):
        mask = semantic == int(cls)
        out[mask] = out[mask] * (1 - alpha) + np.asarray(rgb, dtype=np.float32) * alpha
    return out.clip(0, 255).astype(np.uint8)


def error_map(image: np.ndarray, gt_semantic: np.ndarray, pred_semantic: np.ndarray) -> np.ndarray:
    """Pixel error overlay on a dimmed image: missed (blue), false positive (orange), class swap (aqua)."""
    out = (image.astype(np.float32) * 0.45).copy()
    gt_fg = gt_semantic != int(PanopticClass.BACKGROUND)
    pr_fg = pred_semantic != int(PanopticClass.BACKGROUND)
    regions = {
        "missed": gt_fg & ~pr_fg,
        "false_positive": pr_fg & ~gt_fg,
        "class_swap": gt_fg & pr_fg & (gt_semantic != pred_semantic),
    }
    for name, mask in regions.items():
        out[mask] = np.asarray(_rgb(ERROR_COLORS[name]), dtype=np.float32)
    correct = gt_fg & pr_fg & (gt_semantic == pred_semantic)
    out[correct] = out[correct] * 0.5 + 0.5 * np.asarray([235, 235, 235], dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def render_comparison(
    image: np.ndarray, gt_semantic: np.ndarray, pred_semantic: np.ndarray | None = None, title: str = ""
) -> np.ndarray:
    """Side-by-side uint8 panel strip: imagery | ground truth | prediction | errors (last two if given)."""
    panels = [("imagery", image), ("ground truth", overlay_semantic(image, gt_semantic))]
    if pred_semantic is not None:
        panels.append(("prediction", overlay_semantic(image, pred_semantic)))
        panels.append(("errors", error_map(image, gt_semantic, pred_semantic)))
    h, w = image.shape[:2]
    header = 18
    gap = 4
    canvas = Image.new("RGB", (len(panels) * w + (len(panels) - 1) * gap, h + header + (14 if title else 0)), "white")
    draw = ImageDraw.Draw(canvas)
    y0 = header + (14 if title else 0)
    if title:
        draw.text((2, 1), title, fill=TEXT)
    for i, (name, arr) in enumerate(panels):
        x = i * (w + gap)
        draw.text((x + 2, y0 - header + 3), name, fill=TEXT)
        canvas.paste(Image.fromarray(arr), (x, y0))
    return np.asarray(canvas)


def legend_strip(width: int = 520) -> np.ndarray:
    """A small legend image for the error/label colours (identity is never colour-alone)."""
    canvas = Image.new("RGB", (width, 20), "white")
    draw = ImageDraw.Draw(canvas)
    x = 4
    for name, color in (
        ("road", "#F0C808"),
        ("intersection", "#FFFFFF"),
        ("missed", ERROR_COLORS["missed"]),
        ("false positive", ERROR_COLORS["false_positive"]),
        ("class swap", ERROR_COLORS["class_swap"]),
    ):
        draw.rectangle((x, 5, x + 10, 15), fill=color, outline="#666666")
        draw.text((x + 14, 4), name, fill=TEXT)
        x += 14 + 7 * len(name) + 14
    return np.asarray(canvas)


# --------------------------------------------------------------------------------------
# Dataset preview (catch augmentation / label misalignment before spending GPU time)
# --------------------------------------------------------------------------------------


def denormalize(pixel_values) -> np.ndarray:
    """``(3, S, S)`` normalised tensor/array -> uint8 ``(S, S, 3)`` image."""
    from csnav.segmentation.dataset import IMAGENET_MEAN, IMAGENET_STD

    arr = np.asarray(pixel_values, dtype=np.float32).transpose(1, 2, 0)
    return ((arr * IMAGENET_STD + IMAGENET_MEAN) * 255).clip(0, 255).astype(np.uint8)


def semantic_from_targets(mask_labels, class_labels) -> np.ndarray:
    """Rebuild a semantic map from Mask2Former targets (exactly what the loss sees)."""
    masks = np.asarray(mask_labels) > 0.5
    classes = np.asarray(class_labels)
    out = np.zeros(masks.shape[1:], dtype=np.uint8)
    for mask, cls in zip(masks, classes):
        out[mask] = int(cls)
    return out


def write_dataset_preview(dataset, indices: Iterable[int], path: str | Path, columns: int = 4) -> Path:
    """PNG grid of (augmented) training samples with their target masks overlaid, as the network sees them."""
    tiles = []
    for idx in indices:
        item = dataset[idx]
        image = denormalize(item["pixel_values"])
        semantic = semantic_from_targets(item["mask_labels"], item["class_labels"])
        tiles.append(render_comparison(image, semantic, title=item["key"]))
    if not tiles:
        raise ValueError("no samples to preview")
    th, tw = tiles[0].shape[:2]
    rows = (len(tiles) + columns - 1) // columns
    legend = legend_strip()
    grid = Image.new("RGB", (max(columns * (tw + 8), legend.shape[1]), rows * (th + 8) + legend.shape[0] + 4), "white")
    grid.paste(Image.fromarray(legend), (0, 0))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, columns)
        grid.paste(Image.fromarray(tile), (c * (tw + 8), legend.shape[0] + 4 + r * (th + 8)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
    return path


# --------------------------------------------------------------------------------------
# Maps (folium, block-aggregated)
# --------------------------------------------------------------------------------------


def _folium():
    import folium

    return folium


def _block_polygon(block: tuple[int, int], block_tiles: int, level: int) -> list[list[float]]:
    from csnav.segmentation.splits import cell_bounds

    r0, c0 = block[0] * block_tiles, block[1] * block_tiles
    lon0, _, _, lat0 = cell_bounds(r0, c0, level)
    _, lat1, lon1, _ = cell_bounds(r0 + block_tiles - 1, c0 + block_tiles - 1, level)
    return [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]


def _bounds_polygon(bounds) -> list[list[float]]:
    xmin, ymin, xmax, ymax = bounds
    return [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]]


def _base_map(lons: Iterable[float], lats: Iterable[float]):
    """A `csnav.viz.map_view.base_map` (Esri World Imagery, optional OSM and San Jose DPW layers) fitted to
    the WGS84 extent of ``lons``/``lats`` (degrees).

    Uses the project's shared basemaps rather than a third-party style: CARTO's basemaps now require an API
    key and render an "API KEY REQUIRED" placeholder, which made the maps unreadable. Imagery underneath also
    lets a reviewer see *what* fell into each split (roads, intersections), not just where the blocks are.
    """
    from csnav.viz.map_view import base_map

    lons, lats = list(lons), list(lats)
    xmin, xmax, ymin, ymax = min(lons), max(lons), min(lats), max(lats)
    fmap = base_map(((ymin + ymax) / 2, (xmin + xmax) / 2), zoom=16, include_imagery=True)
    fmap.fit_bounds([[ymin, xmin], [ymax, xmax]])
    return fmap


def _legend_html(title: str, items: Mapping[str, str]) -> str:
    rows = "".join(
        f'<div><span style="display:inline-block;width:12px;height:12px;background:{c};'
        f'border:1px solid #666;margin-right:6px"></span>{html.escape(n)}</div>'
        for n, c in items.items()
    )
    return (
        '<div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:white;padding:8px 10px;'
        f'border:1px solid #999;font:12px sans-serif;color:{TEXT}"><b>{html.escape(title)}</b>{rows}</div>'
    )


def split_map(records: Iterable, block_tiles: int, canonical_level: int, vintage: str | None = None, max_tiles: int = 5000):
    """Folium map of the spatial split: blocks coloured train/val/test, plus buffer/straddling tiles.

    ``records`` is a streaming iterable of `TileRecord`s; only one vintage is
    drawn (``vintage``, default: the first seen) since every vintage shares the
    same geometry. Buffer tiles (up to ``max_tiles`` of them) are dissolved into one
    band. Drawn over Esri World Imagery, with the San Jose DPW cache as an optional layer.
    """
    folium = _folium()
    from shapely.geometry import box, mapping
    from shapely.ops import unary_union

    blocks: dict[tuple[int, int], dict[str, Any]] = {}
    buffer_boxes: list = []
    n_buffer = 0
    for r in records:
        if vintage is None:
            vintage = r.vintage
        if r.vintage != vintage:
            continue
        if r.spatial == "buffer":
            n_buffer += 1
            if len(buffer_boxes) < max_tiles:
                buffer_boxes.append(box(*r.bounds))
            continue
        entry = blocks.setdefault(r.block, {"split": r.spatial, "tiles": 0, "intersections": 0})
        entry["tiles"] += 1
        entry["intersections"] += r.intersection_instances
    if not blocks and not buffer_boxes:
        raise ValueError("no records to map")

    block_features = [
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [_block_polygon(b, block_tiles, canonical_level)]},
            "properties": {"block": f"{b[0]}_{b[1]}", **v},
        }
        for b, v in blocks.items()
    ]
    lons = [pt[0] for f in block_features for pt in f["geometry"]["coordinates"][0]]
    lats = [pt[1] for f in block_features for pt in f["geometry"]["coordinates"][0]]
    for b in buffer_boxes:
        lons += [b.bounds[0], b.bounds[2]]
        lats += [b.bounds[1], b.bounds[3]]
    fmap = _base_map(lons, lats)

    for split in ("train", "val", "test"):
        features = [f for f in block_features if f["properties"]["split"] == split]
        if not features:
            continue
        folium.GeoJson(
            {"type": "FeatureCollection", "features": features},
            name=f"{split} blocks ({len(features)})",
            style_function=lambda f: {
                "color": SPLIT_COLORS[f["properties"]["split"]],
                "weight": 2,
                "fillColor": SPLIT_COLORS[f["properties"]["split"]],
                "fillOpacity": 0.3,
            },
            highlight_function=lambda f: {"weight": 4, "fillOpacity": 0.1},
            tooltip=folium.GeoJsonTooltip(fields=["block", "split", "tiles", "intersections"]),
        ).add_to(fmap)
    if buffer_boxes:
        # One dissolved shape instead of one polygon per buffer tile: a clean band around val/test blocks.
        dissolved = unary_union(buffer_boxes)
        folium.GeoJson(
            {"type": "Feature", "geometry": mapping(dissolved), "properties": {"split": "buffer", "tiles": n_buffer}},
            name=f"buffer tiles ({n_buffer})",
            style_function=lambda f: {"color": NEUTRAL, "weight": 1, "fillColor": NEUTRAL, "fillOpacity": 0.55},
            tooltip=folium.GeoJsonTooltip(fields=["split", "tiles"]),
        ).add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    fmap.get_root().html.add_child(folium.Element(_legend_html(f"spatial split ({vintage})", SPLIT_COLORS)))
    return fmap


def block_iou_map(per_tile_csv: str | Path, stratum: str, block_tiles: int, canonical_level: int):
    """Folium map of mean per-tile foreground IoU by spatial block for one stratum (streams the CSV)."""
    folium = _folium()
    sums: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    with Path(per_tile_csv).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if stratum not in row["strata"].split(";"):
                continue
            value = float(row["thing_iou"])
            if np.isnan(value):
                continue
            sums[row["block"]][0] += value
            sums[row["block"]][1] += 1
    if not sums:
        raise ValueError(f"no tiles with a defined IoU in stratum {stratum!r}")
    features = []
    lats, lons = [], []
    for key, (total, count) in sums.items():
        br, bc = (int(v) for v in key.split("_"))
        poly = _block_polygon((br, bc), block_tiles, canonical_level)
        lons += [pt[0] for pt in poly]
        lats += [pt[1] for pt in poly]
        mean = total / count
        step = SEQUENTIAL_BLUE[min(int(mean * len(SEQUENTIAL_BLUE)), len(SEQUENTIAL_BLUE) - 1)]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [poly]},
                "properties": {"block": key, "mean_iou": round(mean, 3), "tiles": int(count), "fill": step},
            }
        )
    fmap = _base_map(lons, lats)
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        name=f"mean IoU - {stratum}",
        style_function=lambda f: {"color": f["properties"]["fill"], "weight": 2, "fillColor": f["properties"]["fill"], "fillOpacity": 0.6},
        highlight_function=lambda f: {"weight": 4, "fillOpacity": 0.15},
        tooltip=folium.GeoJsonTooltip(fields=["block", "mean_iou", "tiles"]),
    ).add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    legend = {f"IoU {i / len(SEQUENTIAL_BLUE):.2f}-{(i + 1) / len(SEQUENTIAL_BLUE):.2f}": c for i, c in enumerate(SEQUENTIAL_BLUE)}
    fmap.get_root().html.add_child(folium.Element(_legend_html(f"mean foreground IoU ({stratum})", legend)))
    return fmap


# --------------------------------------------------------------------------------------
# Prediction gallery (bounded selection)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GalleryEntry:
    key: str
    image: str
    meta: dict[str, Any]


def select_tiles(
    per_tile_csv: str | Path,
    stratum: str | None = None,
    worst: int = 0,
    intersections: int = 0,
    sample: int = 0,
    seed: int = 0,
) -> list[dict[str, str]]:
    """Choose a bounded set of per-tile CSV rows to render: lowest-IoU, most intersections, and a random sample.

    Streams the CSV keeping only bounded heaps, so memory is O(worst + intersections + sample).
    """
    import heapq

    from csnav.segmentation.splits import stable_fraction

    worst_heap: list[tuple[float, str, dict]] = []
    inter_heap: list[tuple[int, str, dict]] = []
    sample_heap: list[tuple[float, str, dict]] = []
    with Path(per_tile_csv).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if stratum is not None and stratum not in row["strata"].split(";"):
                continue
            iou = float(row["thing_iou"])
            if worst and not np.isnan(iou):
                item = (-iou, row["key"], row)
                (heapq.heappush if len(worst_heap) < worst else heapq.heappushpop)(worst_heap, item)
            if intersections:
                item2 = (int(row["gt_intersections"]), row["key"], row)
                (heapq.heappush if len(inter_heap) < intersections else heapq.heappushpop)(inter_heap, item2)
            if sample:
                item3 = (-stable_fraction(row["key"], seed), row["key"], row)
                (heapq.heappush if len(sample_heap) < sample else heapq.heappushpop)(sample_heap, item3)
    chosen: dict[str, dict] = {}
    for reason, heap, reverse in (("worst", worst_heap, True), ("intersections", inter_heap, True), ("sample", sample_heap, True)):
        for _, key, row in sorted(heap, reverse=reverse):
            if key not in chosen:
                chosen[key] = {**row, "reason": reason}
    return list(chosen.values())


_GALLERY_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{font:13px sans-serif;color:#191919;margin:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px}}
figure{{margin:0;border:1px solid #ddd;padding:6px}} img{{width:100%;image-rendering:pixelated}}
figcaption{{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}}
table{{border-collapse:collapse}} td{{padding:0 8px 0 0}} .flag{{white-space:nowrap}}
</style></head><body>
<h1>{title}</h1>
<p>Panels: imagery | ground truth | prediction | errors. {legend}
Flags persist in this browser; <button id="export">export flagged keys</button></p>
<div class="grid" id="grid"></div>
<script>
const TILES = {tiles};
const STORE = "csnav-seg-gallery:" + {store_key};
const flags = new Set(JSON.parse(localStorage.getItem(STORE) || "[]"));
const grid = document.getElementById("grid");
for (const t of TILES) {{
  const fig = document.createElement("figure");
  const rows = Object.entries(t.meta).map(([k,v]) => `<tr><td>${{k}}</td><td>${{v}}</td></tr>`).join("");
  fig.innerHTML = `<img loading="lazy" src="${{t.image}}" alt="${{t.key}}"><figcaption><b>${{t.key}}</b>
    <label class="flag"><input type="checkbox"> flag</label></figcaption><table>${{rows}}</table>`;
  const box = fig.querySelector("input");
  box.checked = flags.has(t.key);
  box.onchange = () => {{ box.checked ? flags.add(t.key) : flags.delete(t.key);
    localStorage.setItem(STORE, JSON.stringify([...flags])); }};
  grid.appendChild(fig);
}}
document.getElementById("export").onclick = () => {{
  const blob = new Blob([[...flags].join("\\n")], {{type: "text/plain"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "flagged_tiles.txt"; a.click();
}};
</script></body></html>
"""


def write_prediction_gallery(entries: Iterable[GalleryEntry], output_dir: str | Path, title: str) -> Path:
    """Write ``index.html`` for already-rendered comparison PNGs (paths relative to ``output_dir``)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tiles = [{"key": e.key, "image": e.image, "meta": e.meta} for e in entries]
    legend = (
        f'<span style="color:{ERROR_COLORS["missed"]}">&#9632;</span> missed &nbsp; '
        f'<span style="color:{ERROR_COLORS["false_positive"]}">&#9632;</span> false positive &nbsp; '
        f'<span style="color:{ERROR_COLORS["class_swap"]}">&#9632;</span> class swap &nbsp; '
        "(road yellow, intersection white on the label panels)."
    )
    page = _GALLERY_HTML.format(
        title=html.escape(title),
        legend=legend,
        tiles=json.dumps(tiles).replace("</", "<\\/"),
        store_key=json.dumps(title),
    )
    path = output_dir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# Report (Plotly)
# --------------------------------------------------------------------------------------


def _fig_html(fig, first: bool) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=first)


def _layout(fig, title: str, height: int = 340):
    fig.update_layout(
        title=title,
        height=height,
        template="simple_white",
        font={"color": TEXT, "size": 12},
        margin={"l": 60, "r": 20, "t": 50, "b": 50},
        legend={"orientation": "h", "y": -0.2},
    )
    return fig


def training_curve_figures(train_log_csv: str | Path) -> list:
    """Two single-axis line charts from ``train_log.csv``: training loss, and validation PQ/mIoU."""
    import plotly.graph_objects as go

    with Path(train_log_csv).open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))  # one row per epoch - bounded
    epochs = [int(r["epoch"]) for r in rows]
    loss = go.Figure(go.Scatter(x=epochs, y=[float(r["train_loss"]) for r in rows], mode="lines+markers",
                                name="train loss", line={"color": BLUE, "width": 2}, marker={"size": 8}))
    _layout(loss, "Training loss per epoch")
    loss.update_xaxes(title="epoch", dtick=max(1, len(epochs) // 10))
    loss.update_yaxes(title="mean Mask2Former loss")
    quality = go.Figure()
    for key, color, name in (("val_pq_things", BLUE, "val PQ (road + intersection)"), ("val_miou", ORANGE, "val mIoU")):
        quality.add_trace(go.Scatter(x=epochs, y=[float(r[key]) for r in rows], mode="lines+markers", name=name,
                                     line={"color": color, "width": 2}, marker={"size": 8}))
    _layout(quality, "Validation quality per epoch")
    quality.update_xaxes(title="epoch", dtick=max(1, len(epochs) // 10))
    quality.update_yaxes(title="score (0-1)", range=[0, 1])
    return [loss, quality]


def outcome_heatmap(counts, title: str):
    """Row-normalised instance-outcome heatmap: true road/intersection -> predicted road / intersection / missed."""
    import plotly.graph_objects as go

    from csnav.segmentation.confusion_matrix import MISSED

    rows = [1, 2]
    names = ["road", "intersection"]
    cols = [1, 2, MISSED]
    raw = np.asarray([[counts.outcome[r, c] for c in cols] for r in rows], dtype=float)
    totals = raw.sum(axis=1, keepdims=True)
    norm = np.divide(raw, totals, out=np.zeros_like(raw), where=totals > 0)
    text = [[f"{norm[i, j]:.2f}<br>n={int(raw[i, j])}" for j in range(3)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=norm, x=["pred road", "pred intersection", "missed"], y=[f"true {n}" for n in names],
        text=text, texttemplate="%{text}", zmin=0, zmax=1,
        colorscale=[[i / (len(SEQUENTIAL_BLUE) - 1), c] for i, c in enumerate(SEQUENTIAL_BLUE)],
        hovertemplate="%{y} -> %{x}: %{z:.3f}<extra></extra>", xgap=2, ygap=2,
    ))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, height=280)


def pixel_heatmap(counts, title: str):
    """Row-normalised 3x3 pixel confusion heatmap."""
    import plotly.graph_objects as go

    from csnav.segmentation.metrics import CLASS_NAMES

    raw = counts.pixel.astype(float)
    totals = raw.sum(axis=1, keepdims=True)
    norm = np.divide(raw, totals, out=np.zeros_like(raw), where=totals > 0)
    fig = go.Figure(go.Heatmap(
        z=norm, x=[f"pred {n}" for n in CLASS_NAMES], y=[f"true {n}" for n in CLASS_NAMES],
        text=[[f"{v:.3f}" for v in row] for row in norm], texttemplate="%{text}", zmin=0, zmax=1,
        colorscale=[[i / (len(SEQUENTIAL_BLUE) - 1), c] for i, c in enumerate(SEQUENTIAL_BLUE)],
        hovertemplate="%{y} -> %{x}: %{z:.4f}<extra></extra>", xgap=2, ygap=2,
    ))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, height=300)


def score_figures(counts, class_index: int, class_name: str) -> list:
    """Score histograms for correct matches vs false positives, and the reliability curve (precision per score bin)."""
    import plotly.graph_objects as go

    from csnav.segmentation.confusion_matrix import SCORE_BINS

    centres = (np.arange(SCORE_BINS) + 0.5) / SCORE_BINS
    tp = counts.score_tp_hist[class_index].astype(float)
    fp = counts.score_fp_hist[class_index].astype(float)
    if tp.sum() + fp.sum() == 0:
        return []
    hist = go.Figure()
    hist.add_trace(go.Bar(x=centres, y=tp, name="correct matches", marker_color=BLUE))
    hist.add_trace(go.Bar(x=centres, y=fp, name="false positives / swaps", marker_color=ORANGE))
    _layout(hist, f"Confidence of predicted {class_name} instances")
    hist.update_layout(barmode="group", bargap=0.15, bargroupgap=0.05)
    hist.update_xaxes(title="predicted score")
    hist.update_yaxes(title="instances")
    total = tp + fp
    precision = np.divide(tp, total, out=np.full_like(tp, np.nan), where=total > 0)
    rel = go.Figure()
    rel.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect calibration",
                             line={"color": NEUTRAL, "width": 2, "dash": "dot"}))
    rel.add_trace(go.Scatter(x=centres, y=precision, mode="lines+markers", name=f"{class_name} precision",
                             line={"color": BLUE, "width": 2}, marker={"size": 8},
                             customdata=total, hovertemplate="score %{x:.2f}: precision %{y:.2f} (n=%{customdata})<extra></extra>"))
    _layout(rel, f"Reliability: {class_name}")
    rel.update_xaxes(title="predicted score", range=[0, 1])
    rel.update_yaxes(title="empirical precision", range=[0, 1])
    return [hist, rel]


def _ci(interval, digits: int) -> str:
    if not interval or any(v is None for v in interval):
        return "n/a"
    return f"[{interval[0]:.{digits}f}, {interval[1]:.{digits}f}]"


def _table_html(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="t"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float) and v.is_integer() and abs(v) >= 1:
        return str(int(v))
    if isinstance(v, float):
        return "n/a" if np.isnan(v) else f"{v:.3f}"
    return str(v)


def build_report(
    path: str | Path,
    params_summary: Mapping[str, Any],
    split_stats: Mapping[str, Any] | None = None,
    train_log_csv: str | Path | None = None,
    eval_metrics: Mapping[str, Any] | None = None,
    confusion: Mapping[str, Any] | None = None,
    priors=None,
) -> Path:
    """One self-contained HTML page summarising a run. Each argument is optional; missing sections are skipped.

    ``confusion`` maps a stratum label to a `Counts` total.
    """
    sections: list[str] = []
    first = [True]

    def fig(f) -> str:
        out = _fig_html(f, first[0])
        first[0] = False
        return out

    sections.append("<h2>Run parameters</h2>" + _table_html(["key", "value"], [[k, json.dumps(v)] for k, v in params_summary.items()]))

    if split_stats:
        rows = [[s, v["tiles"], v["intersection_instances"], _fmt(v["default_width_fraction"]),
                 _fmt(v["pixel_fraction"]["road"]), _fmt(v["pixel_fraction"]["intersection"])]
                for s, v in split_stats.get("by_stratum", {}).items()]
        gate = "passed" if split_stats.get("gates_passed") else "FAILED: " + "; ".join(split_stats.get("gate_failures", []))
        sections.append(f"<h2>Split</h2><p>Gates {html.escape(gate)}</p>" + _table_html(
            ["stratum", "tiles", "intersections", "default-width frac", "road px frac", "intersection px frac"], rows))

    if train_log_csv and Path(train_log_csv).exists():
        sections.append("<h2>Training</h2>" + "".join(fig(f) for f in training_curve_figures(train_log_csv)))

    if eval_metrics:
        quality = ["tiles", "pq/things", "pq/road", "pq/intersection", "sq/road", "rq/road", "miou"]
        instance = ["p_detect/road", "p_detect/intersection", "p_correct_class/road", "p_correct_class/intersection",
                    "fp_per_km2/road", "fp_per_km2/intersection"]
        for variant, strata in eval_metrics.items():
            label = "every pixel scored" if variant == "strict" else "label-edge band ignored"
            parts = [f"<h2>Evaluation - {html.escape(variant)} ({label})</h2>"]
            for keys, caption in ((quality, "Segmentation quality"), (instance, "Instance outcomes (observed)")):
                rows = [[s] + [_fmt(m.get(k)) for k in keys] for s, m in strata.items()]
                parts.append(f"<h3>{caption}</h3>" + _table_html(["stratum"] + keys, rows))
            sections.append("".join(parts))

    if confusion:
        parts = ["<p>Row-normalised: each row sums to 1 over what happened to the true class; n = instance or pixel count.</p>"]
        for label, counts in confusion.items():
            parts.append('<div class="pair"><div>' + fig(outcome_heatmap(counts, f"Instance outcomes - {label}"))
                         + "</div><div>" + fig(pixel_heatmap(counts, f"Pixel confusion - {label}")) + "</div></div>")
        sections.append("<h2>Confusion</h2>" + "".join(parts))
        pooled_label, pooled = next(iter(confusion.items()))
        calib = []
        for c, name in ((1, "road"), (2, "intersection")):
            figures = score_figures(pooled, c, f"{name} ({pooled_label})")
            if figures:
                calib.append('<div class="pair">' + "".join(f"<div>{fig(f)}</div>" for f in figures) + "</div>")
            else:
                calib.append(f"<p>No predicted {name} instances in {html.escape(pooled_label)} - nothing to calibrate.</p>")
        sections.append("<h2>Calibration</h2>" + "".join(calib))

    if priors is not None:
        rows = []
        for stratum, classes in priors.strata.items():
            for name, p in classes.items():
                ci = priors.ci.get(stratum, {}).get(name, {})
                n_true = p.detected + p.missed
                obs_detect = p.detected / n_true if n_true else None
                obs_class = p.detected_as.get(name, 0) / p.detected if p.detected else None
                obs_fp = p.false_positives / p.area_km2 if p.area_km2 else None
                rows.append([stratum, name, n_true, _fmt(obs_detect), _ci(ci.get("p_detect"), 3), _fmt(p.p_detect_mean),
                             _fmt(obs_class), _ci(ci.get("p_correct_class"), 3), _fmt(p.class_probs_mean.get(name)),
                             _fmt(obs_fp), _ci(ci.get("fp_rate_per_km2"), 1), _fmt(p.fp_rate_mean)])
        sections.append(
            f"<h2>Noise priors (scale stratum {html.escape(priors.scale_stratum)}, default {html.escape(priors.default_stratum)})</h2>"
            + "".join(f"<p><i>{html.escape(c)}</i></p>" for c in priors.caveats)
            + "<p>Observed rate, its spatial block-bootstrap interval, and the posterior mean the SCM samples from "
            "(uniform Beta/Dirichlet, Jeffreys Gamma prior - the posterior mean differs from the observed rate when data are scarce).</p>"
            + _table_html(["stratum", "class", "n true", "p_detect obs", "CI", "posterior", "p correct class obs", "CI",
                           "posterior", "FP/km² obs", "CI", "posterior"], rows)
        )

    page = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Segmentation report</title><style>"
        f"body{{font:13px sans-serif;color:{TEXT};margin:20px;max-width:1200px}}"
        ".t{border-collapse:collapse;margin:8px 0;font-size:12px} .t td,.t th{border-bottom:1px solid #ddd;padding:3px 8px;text-align:left}"
        ".pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}"
        "</style></head><body><h1>Phase 2 segmentation report</h1>" + "".join(sections) + "</body></html>"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
