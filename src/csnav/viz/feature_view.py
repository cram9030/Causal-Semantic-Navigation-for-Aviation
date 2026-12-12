"""Feature-extraction views: V5 QA gallery and V6 width calibration.

Plan reference: ``docs/phase3_feature_extraction_plan.md`` §8.

* **V5** - one PNG panel per frame showing what Stage A extracted: the mask
  (over imagery when given), each road's centerline polyline, width ticks
  drawn at the measured width across the road, and each intersection's
  centroid and leg directions, plus a per-road caption of measured vs.
  recorded width. Rendered for a *bounded* set of frames: the caller chooses
  how many (CLAUDE.md's large-N rule), and nothing here iterates a whole
  label set.
* **V6** - Plotly figures over a `WidthCalibrationSummary`: measured vs.
  recorded width (the summary's bounded reservoir, not every record), the
  per-group relative-error bias/RMSE for each width statistic, and the
  error distribution.

All panel coordinates are image-frame pixels ``(u, v)``; widths are shown in
pixels on the image and in meters in captions.
"""

from __future__ import annotations

import html
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from csnav.data.ground_truth.labels import PanopticClass
from csnav.segmentation.feature_calibration import (
    WIDTH_STATISTICS,
    WidthCalibrationSummary,
    WidthRecord,
)
from csnav.segmentation.features import FrameObservation
from csnav.viz.segmentation_view import (
    BLUE,
    INTERSECTION_RGB,
    NEUTRAL,
    ORANGE,
    ROAD_RGB,
    TEXT,
    GalleryEntry,
    _fig_html,
    _layout,
    overlay_semantic,
)

CENTERLINE_RGB = (37, 125, 224)  # BLUE
WIDTH_TICK_RGB = (244, 114, 48)  # ORANGE
LEG_RGB = (0, 184, 148)  # AQUA

#: Width ticks drawn per road (evenly spaced over its width samples).
TICKS_PER_ROAD = 6


def _base_image(semantic: np.ndarray, image: np.ndarray | None) -> np.ndarray:
    if image is not None:
        return overlay_semantic(image, semantic, alpha=0.45)
    out = np.full(semantic.shape + (3,), 40, dtype=np.uint8)
    out[semantic == int(PanopticClass.ROAD)] = np.asarray(ROAD_RGB) // 2
    out[semantic == int(PanopticClass.INTERSECTION)] = np.asarray(INTERSECTION_RGB) // 2
    return out


def render_feature_panel(
    semantic: np.ndarray,
    frame: FrameObservation,
    image: np.ndarray | None = None,
    title: str = "",
    max_side: int = 640,
) -> np.ndarray:
    """uint8 ``(H, W, 3)`` panel drawing Stage A's output over the mask (and imagery, if given).

    Centerlines are blue polylines with an id tag; orange ticks span the
    measured median width across the road at evenly spaced sample points;
    intersections get a centroid ring and aqua leg rays. The panel is scaled
    so its longest side is at most ``max_side`` pixels.
    """
    base = Image.fromarray(_base_image(semantic, image))
    scale = min(1.0, max_side / max(base.size))
    if scale < 1.0:
        base = base.resize((max(1, int(base.width * scale)), max(1, int(base.height * scale))), Image.NEAREST)
    draw = ImageDraw.Draw(base)

    def s(p) -> tuple[float, float]:
        return float(p[0]) * scale, float(p[1]) * scale

    for road in frame.roads:
        if len(road.polyline_px) > 1:
            draw.line([s(p) for p in road.polyline_px], fill=CENTERLINE_RGB, width=2)
        d = np.asarray(road.direction_px, dtype=float)
        n = np.array([-d[1], d[0]])
        pts = road.width_sample_points_px
        if len(pts) and np.isfinite(road.width_px_median):
            for i in np.linspace(0, len(pts) - 1, min(TICKS_PER_ROAD, len(pts))).astype(int):
                half = 0.5 * float(road.width_samples_px[i])
                a, b = pts[i] - half * n, pts[i] + half * n
                draw.line([s(a), s(b)], fill=WIDTH_TICK_RGB, width=2)
        if len(road.polyline_px):
            tag = road.polyline_px[len(road.polyline_px) // 2]
            draw.text(s(tag), f"r{road.instance_id}", fill=(255, 255, 255))
    for inter in frame.intersections:
        cx, cy = s(inter.centroid_px)
        r = max(3.0, inter.radius_px * scale)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=LEG_RGB, width=2)
        for du, dv in inter.leg_directions_px:
            draw.line([(cx, cy), (cx + 1.6 * r * du, cy + 1.6 * r * dv)], fill=LEG_RGB, width=2)
        draw.text((cx + 3, cy + 3), f"i{inter.instance_id}:{inter.legs}", fill=(255, 255, 255))

    if not title:
        return np.asarray(base)
    canvas = Image.new("RGB", (base.width, base.height + 16), "white")
    ImageDraw.Draw(canvas).text((2, 2), title, fill=TEXT)
    canvas.paste(base, (0, 16))
    return np.asarray(canvas)


def render_comparison_panels(panels: Sequence[tuple[str, np.ndarray]], gap: int = 4) -> np.ndarray:
    """Side-by-side strip of already-rendered panels, each headed by its name."""
    header = 16
    height = max(p.shape[0] for _, p in panels) + header
    width = sum(p.shape[1] for _, p in panels) + gap * (len(panels) - 1)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    x = 0
    for name, arr in panels:
        draw.text((x + 2, 2), name, fill=TEXT)
        canvas.paste(Image.fromarray(arr), (x, header))
        x += arr.shape[1] + gap
    return np.asarray(canvas)


def record_captions(records: Iterable[WidthRecord]) -> dict[str, str]:
    """Caption rows for a gallery entry: ``r<id>`` -> "measured / recorded m (name)"."""
    out: dict[str, str] = {}
    for rec in records:
        flag = " [default width]" if rec.default_width_used else ""
        out[f"{rec.source} r{rec.instance_id}"] = (
            f"{rec.measured('median'):.2f} / {rec.recorded_width_m:.2f} m "
            f"({rec.relative_error('median'):+.1%}) {html.escape(rec.name)}{flag}"
        )
    return out


_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{font:13px sans-serif;color:#191919;margin:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:14px}}
figure{{margin:0;border:1px solid #ddd;padding:6px}} img{{width:100%;image-rendering:pixelated}}
table{{border-collapse:collapse}} td{{padding:0 8px 0 0;vertical-align:top}}
</style></head><body>
<h1>{title}</h1>
<p>{legend}</p>
<div class="grid" id="grid"></div>
<script>
const TILES = {tiles};
const grid = document.getElementById("grid");
for (const t of TILES) {{
  const fig = document.createElement("figure");
  const rows = Object.entries(t.meta).map(([k,v]) => `<tr><td>${{k}}</td><td>${{v}}</td></tr>`).join("");
  fig.innerHTML = `<img loading="lazy" src="${{t.image}}" alt="${{t.key}}"><figcaption><b>${{t.key}}</b></figcaption><table>${{rows}}</table>`;
  grid.appendChild(fig);
}}
</script></body></html>
"""


def write_feature_gallery(entries: Iterable[GalleryEntry], output_dir: str | Path, title: str) -> Path:
    """Write ``index.html`` (V5) for already-rendered panel PNGs (paths relative to ``output_dir``)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tiles = [{"key": e.key, "image": e.image, "meta": e.meta} for e in entries]
    legend = (
        f'<span style="color:{BLUE}">&#9632;</span> centerline &nbsp; '
        f'<span style="color:{ORANGE}">&#9632;</span> measured width (median sample ticks) &nbsp; '
        '<span style="color:#00b894">&#9632;</span> intersection centroid / legs (label i&lt;id&gt;:&lt;legs&gt;). '
        "Captions: measured / recorded width (m) and relative error."
    )
    page = _PAGE.format(title=html.escape(title), legend=legend, tiles=json.dumps(tiles).replace("</", "<\\/"))
    path = output_dir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- V6


def width_scatter_figure(records: Sequence[WidthRecord], statistic: str = "median"):
    """Measured vs. recorded width (m), one marker per record, colour by source, with ``y = x``."""
    import plotly.graph_objects as go

    fig = go.Figure()
    top = 1.0
    for source, color, symbol in (("gt", NEUTRAL, "circle"), ("pred", BLUE, "diamond")):
        sel = [r for r in records if r.source == source]
        if not sel:
            continue
        x = [r.recorded_width_m for r in sel]
        y = [r.measured(statistic) for r in sel]
        top = max(top, max(x), max(y))
        fig.add_trace(
            go.Scatter(
                x=x, y=y, mode="markers", name=f"{source} ({len(sel)})",
                marker={"color": color, "symbol": symbol, "size": 6, "opacity": 0.7},
                text=[f"{r.key} r{r.instance_id} {r.name} - {r.vintage}" for r in sel],
                hovertemplate="%{text}<br>recorded %{x:.2f} m<br>measured %{y:.2f} m<extra></extra>",
            )
        )  # fmt: skip
    fig.add_trace(go.Scatter(x=[0, top * 1.05], y=[0, top * 1.05], mode="lines", name="y = x",
                             line={"color": TEXT, "dash": "dot", "width": 1}))  # fmt: skip
    _layout(fig, f"V6 - measured ({statistic}) vs. recorded width (sampled records)", height=420)
    fig.update_xaxes(title="recorded width (m)")
    fig.update_yaxes(title=f"measured width, {statistic} (m)", scaleanchor="x")
    return fig


def width_error_bars_figure(summary: WidthCalibrationSummary):
    """Relative-error bias with RMSE as the error bar, per (source, vintage), for each width statistic."""
    import plotly.graph_objects as go

    rows = summary.to_dict()["groups"]
    fig = go.Figure()
    for stat, color in zip(WIDTH_STATISTICS, (BLUE, ORANGE)):
        agg: dict[str, list[float]] = {}
        for g in rows:
            if g["statistic"] != stat or not g["n"]:
                continue
            label = f'{g["source"]} / {g["vintage"]}' + ("" if g["vintage"] == "all" else f' / {g["gsd_band_m"]} m')
            agg[label] = [g["bias"], g["rmse"], g["n"]]
        labels = sorted(agg)
        fig.add_trace(
            go.Bar(
                x=labels, y=[agg[k][0] for k in labels], name=stat, marker_color=color,
                error_y={"type": "data", "array": [agg[k][1] for k in labels], "visible": True},
                customdata=[agg[k][2] for k in labels],
                hovertemplate="%{x}<br>bias %{y:.2%}<br>n %{customdata}<extra>" + stat + "</extra>",
            )
        )  # fmt: skip
    _layout(fig, "V6 - relative width error by group (bar = bias, whisker = RMSE)", height=420)
    fig.update_yaxes(title="measured / recorded - 1", tickformat=".0%")
    return fig


def width_error_histogram_figure(records: Sequence[WidthRecord]):
    """Distribution of relative width error for both statistics (sampled records)."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for stat, color in zip(WIDTH_STATISTICS, (BLUE, ORANGE)):
        vals = [r.relative_error(stat) for r in records]
        vals = [v for v in vals if np.isfinite(v)]
        fig.add_trace(go.Histogram(x=vals, name=stat, marker_color=color, opacity=0.6, nbinsx=60))
    fig.update_layout(barmode="overlay")
    _layout(fig, "V6 - relative width error distribution (sampled records)", height=340)
    fig.update_xaxes(title="measured / recorded - 1", tickformat=".0%")
    return fig


def write_calibration_report(summary: WidthCalibrationSummary, path: str | Path, title: str = "Width calibration") -> Path:
    """One self-contained HTML page (V6): summary table plus the three figures."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = summary.to_dict()
    figs = [
        width_scatter_figure(summary.reservoir, "median"),
        width_scatter_figure(summary.reservoir, "p75"),
        width_error_bars_figure(summary),
        width_error_histogram_figure(summary.reservoir),
    ]
    rows = "".join(
        f"<tr><td>{g['source']}</td><td>{g['vintage']}</td><td>{g['gsd_band_m']}</td><td>{g['statistic']}</td>"
        f"<td>{g['n']}</td><td>{_pct(g['bias'])}</td><td>{_pct(g['rmse'])}</td></tr>"
        for g in info["groups"]
    )
    excluded = ", ".join(f"{k}: {v}" for k, v in sorted(info["excluded"].items())) or "none"
    body = "".join(_fig_html(f, first=(i == 0)) for i, f in enumerate(figs))
    page = (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
        "<style>body{font:13px sans-serif;color:#191919;margin:16px} td,th{padding:2px 10px;text-align:left}"
        "table{border-collapse:collapse} tr:nth-child(even){background:#f5f5f5}</style></head><body>"
        f"<h1>{html.escape(title)}</h1>"
        f"<p>Accepted records: {info['accepted']}; excluded: {excluded}. "
        f"Recommended width statistic (lowest RMSE, predictions first): <b>{info['recommended_statistic']}</b>.</p>"
        "<table><tr><th>source</th><th>vintage</th><th>GSD band (m/px)</th><th>statistic</th><th>n</th>"
        f"<th>bias</th><th>RMSE</th></tr>{rows}</table>{body}</body></html>"
    )
    path.write_text(page, encoding="utf-8")
    return path


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v:+.2%}"


def save_panel(panel: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel).save(path)
    return path


__all__ = [
    "record_captions",
    "render_comparison_panels",
    "render_feature_panel",
    "save_panel",
    "width_error_bars_figure",
    "width_error_histogram_figure",
    "width_scatter_figure",
    "write_calibration_report",
    "write_feature_gallery",
]
