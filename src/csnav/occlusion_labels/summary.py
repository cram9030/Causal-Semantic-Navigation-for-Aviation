"""What the finished labels say, as numbers: rates per group and pooled, the precision reached, and label agreement.

For reading and for setting the causal model's occlusion prior by hand; nothing
at runtime loads it. Rates are of the road surface at native imagery
resolution, so they carry the same scale tag as the segmentation priors.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from csnav.occlusion_labels.config import STATES, WIDTH_CLASSES, OcclusionLabelConfig
from csnav.occlusion_labels.project import LabelingProject
from csnav.occlusion_labels.sampler import INTERSECTIONS, GroupProgress, Sampler, repeat_report

SCALE = "native_6cm"


def _settings(config: OcclusionLabelConfig) -> dict[str, Any]:
    p = config.precision
    return {"scale": SCALE, "state_cutoffs": list(config.state_cutoffs), "ci": p.ci, "target_half_width": p.target_half_width,
            "width_class_edges_m": None if config.width_class_edges_m is None else list(config.width_class_edges_m)}  # fmt: skip


def empty_summary(config: OcclusionLabelConfig) -> dict[str, Any]:
    """The summary before any window is labeled."""
    return _settings(config) | {"windows": {}, "groups": {}, "pooled": {}}


def _rates(sampler: Sampler, counts: Sequence[tuple[int, ...]], unsure: int, map_errors: int) -> dict[str, Any]:
    """Posterior and plain shares of one set of per-window counts; rates are ``None`` without a counted row."""
    post = sampler.model.posterior(counts)
    total = sum(post.rows)
    return {
        "windows": post.windows, "rows": dict(zip(STATES, post.rows, strict=True)),
        "unsure": unsure, "map_errors": map_errors,
        "half_width": post.half_width if total else None, "within_window_correlation": post.rho if total else None,
        "rates": {s: {"mean": post.mean[i], "low": post.low[i], "high": post.high[i]} for i, s in enumerate(STATES)}
        if total else None,
        "plain_shares": {s: n / total for s, n in zip(STATES, post.rows, strict=True)} if total else None,
    }  # fmt: skip


def _pooled(sampler: Sampler, groups: Sequence[GroupProgress]) -> dict[str, Any]:
    """Several vintages together. They show the same places, so one place is one cluster whatever the vintage."""
    places: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for group in groups:
        for block, counts in zip(group.blocks, group.counts, strict=True):
            places[block].update(dict(zip(STATES, counts, strict=True)))
    counts = [tuple(c[s] for s in STATES) for c in places.values()]
    return _rates(sampler, counts, sum(g.unsure for g in groups), sum(g.map_errors for g in groups)) | {
        "vintages": [g.vintage for g in groups if sum(g.posterior.rows)]}  # fmt: skip


def summarize(project: LabelingProject) -> dict[str, Any]:
    """Everything the finished windows support, by vintage and pooled. Each group uses its own unbroken sample."""
    config, store, sampler = project.config, project.store, project.sampler()
    blocked = project.unavailable()
    out = _settings(config) | {
        "streets_sha256": hashlib.sha256(Path(project.streets_path).read_bytes()).hexdigest(),
        "windows": {}, "groups": {}, "pooled": {}, "agreement": {},
    }  # fmt: skip
    every: dict[str, list[GroupProgress]] = {name: [] for name in (*WIDTH_CLASSES, INTERSECTIONS)}
    pairs = {}
    for vintage in project.vintages:
        labels = {b: store.labeled(vintage, b, config.state_cutoffs) for b in store.blocks(vintage) if b in project.windows}
        done = {b for b, label in labels.items() if label.done}
        groups = {name: sampler.group(vintage, name, blocked[vintage]) for name in every}
        used = {b for g in groups.values() for b in g.blocks}
        out["windows"][vintage] = {
            "done": len(done), "started": len(labels) - len(done), "no_imagery": len(blocked[vintage]),
            "done_but_not_used": len(done - used),
            "streets_changed_since": sum(project.fresh_streets_fingerprint(b) != store.load(vintage, b).streets_fingerprint
                                         for b in done),
        }  # fmt: skip
        out["groups"][vintage] = {}
        for name, group in groups.items():
            every[name].append(group)
            out["groups"][vintage][name] = _rates(sampler, group.counts, group.unsure, group.map_errors) | (
                {} if name == INTERSECTIONS else {"target_reached": group.done})  # fmt: skip
        pairs[vintage] = []
        for block in store.blocks(vintage, repeat=True):
            second = store.labeled(vintage, block, config.state_cutoffs, repeat=True)
            if block in done and second.done:
                pairs[vintage].append((labels[block], second))
    out["pooled"] = {name: _pooled(sampler, groups) for name, groups in every.items()}
    pairs["pooled"] = [pair for v in project.vintages for pair in pairs[v]]
    out["agreement"] = {name: asdict(repeat_report(p, config.min_visible_m)) for name, p in pairs.items()}
    return out
