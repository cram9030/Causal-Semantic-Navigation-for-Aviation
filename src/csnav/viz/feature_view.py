"""Feature-extraction view V6: width calibration figures and report.

Plan reference: ``docs/phase3_feature_extraction_plan.md`` §8. V5 (the
geographic review map of Stage A's output) is `csnav.viz.feature_map`.

**V6** - Plotly figures over a `WidthCalibrationSummary`: measured vs.
recorded width (the summary's bounded reservoir, not every record), the
per-group relative-error bias/RMSE for each width statistic, and the error
distribution. Widths are in meters.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from csnav.segmentation.feature_calibration import (
    WIDTH_STATISTICS,
    WidthCalibrationSummary,
    WidthRecord,
)
from csnav.viz.segmentation_view import (
    BLUE,
    NEUTRAL,
    ORANGE,
    TEXT,
    _fig_html,
    _layout,
)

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


__all__ = [
    "width_error_bars_figure",
    "width_error_histogram_figure",
    "width_scatter_figure",
    "write_calibration_report",
]
