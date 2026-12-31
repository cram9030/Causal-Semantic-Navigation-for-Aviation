"""Which window to label next, and which labeled windows count toward each group.

A group is a hold-out vintage and a width class. Its sample is the unbroken run,
in the hash order of `csnav.segmentation.windows`, of windows that contain it,
cut at the first point where the stopping rule holds. Nothing here looks at an
image or a model output: only the hash order and the widths CSJ records.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import median

import numpy as np

from csnav.data.street_topology import StreetRules
from csnav.occlusion_labels.config import STATES, WIDTH_CLASSES, Block, OcclusionLabelConfig, width_class
from csnav.occlusion_labels.rows import StreetIndex, junction_ids, repeated_items, window_rows
from csnav.occlusion_labels.statistics import Agreement, Forecast, RateModel, RatePosterior, agreement, forecast, stopping_point
from csnav.occlusion_labels.storage import LabeledWindow, RowState
from csnav.segmentation.config import SplitConfig
from csnav.segmentation.splits import stable_fraction
from csnav.segmentation.windows import WindowSite, earlier_neighbours, windows_in_aoi

#: The group name of a vintage's junctions, which have no width class and hold nothing up.
INTERSECTIONS = "intersections"


@dataclass(frozen=True)
class PlannedWindow:
    """A window in sampling order.

    Its site, its counted rows per width class, its counted junctions, and the
    ids of the rows and junctions that count in an earlier window instead.
    """

    site: WindowSite
    rows_per_class: Counter
    repeated: tuple[str, ...]
    junctions: int = 0


@dataclass(frozen=True)
class GroupProgress:
    """One group's standing. ``counts`` is one ``(clear, partial, hidden)`` triple per window of its sample.

    ``width_class`` is `INTERSECTIONS` for a vintage's junctions. ``unsure`` and
    ``map_errors`` rows are left out of ``counts``. ``forecast`` is ``None`` for a
    finished group and for junctions. ``blocks`` are the windows ``counts`` came from.
    """

    vintage: str
    width_class: str
    counts: tuple[tuple[int, int, int], ...]
    posterior: RatePosterior
    done: bool
    unsure: int
    map_errors: int
    forecast: Forecast | None
    blocks: tuple[Block, ...] = ()

    @property
    def unsure_share(self) -> float:
        """Unsure rows over all rows that exist (0-1)."""
        total = sum(self.posterior.rows) + self.unsure
        return self.unsure / total if total else 0.0


def plan_windows(config: OcclusionLabelConfig, split: SplitConfig, index: StreetIndex,
                 rules: StreetRules) -> list[PlannedWindow]:  # fmt: skip
    """Every window of the labeling AOI in sampling order, with the groups it can serve."""
    if config.width_class_edges_m is None:
        raise ValueError("occlusion_labels.width_class_edges_m is not set: choose the cut-offs from "
                         "scripts/count_occlusion_groups.py's output before labeling")  # fmt: skip
    sites = windows_in_aoi(config.aoi, split, config.window_margin_cells, config.seed)
    earlier = earlier_neighbours(sites)
    planned = []
    for site in sites:
        found = window_rows(index.near(site.bounds), site.bounds, rules)
        repeated = repeated_items(found, earlier[site.block])
        classes = Counter(width_class(r.recorded_width_m, config.width_class_edges_m) for r in found.rows
                          if r.visible_m >= config.min_visible_m and r.object_id not in repeated)  # fmt: skip
        classes.pop(None, None)
        junctions = sum(found.is_whole(j) and i not in repeated
                        for i, j in zip(junction_ids(found), found.junctions, strict=True))  # fmt: skip
        planned.append(PlannedWindow(site, classes, repeated, junctions))
    return planned


def not_counted_because(state: RowState, config: OcclusionLabelConfig) -> str | None:
    """Why a row or junction belongs to no group's sample, in words; ``None`` when it does.

    Unsure ones and map errors do belong: they are left out of the rates, but counted.
    """
    if state.in_earlier_window:
        return "counted in the neighbouring window"
    if math.isnan(state.visible_m):  # a junction: it has no width class and is always in view as a whole
        return None
    if state.visible_m < config.min_visible_m:
        return "too little of it in view"
    if width_class(state.recorded_width_m, config.width_class_edges_m) is None:
        return "no recorded width"
    return None


def countable(rows: Sequence[RowState], config: OcclusionLabelConfig, name: str) -> list[RowState]:
    """The rows of width class ``name`` that belong to the sample, unsure ones and map errors included."""
    return [r for r in rows if not_counted_because(r, config) is None
            and width_class(r.recorded_width_m, config.width_class_edges_m) == name]  # fmt: skip


class Sampler:
    """Progress of every group and the windows still needed, from the labels on disk.

    ``load(vintage, block)`` returns a label's states or ``None``;
    ``unavailable[vintage]`` are the blocks without usable imagery, which are
    passed over. Vintages are worked through one after the other, so the
    same place is not seen in both years back to back.
    """

    def __init__(self, config: OcclusionLabelConfig, windows: Sequence[PlannedWindow], vintages: Sequence[str],
                 load: Callable[[str, Block], LabeledWindow | None]) -> None:  # fmt: skip
        self.config, self.windows, self.vintages = config, list(windows), tuple(vintages)
        self.model = RateModel(config.precision)
        self._load = load
        self._stops: dict[tuple, int | None] = {}
        self._forecasts: dict[tuple, Forecast] = {}

    def _done(self, vintage: str, block: Block) -> LabeledWindow | None:
        label = self._load(vintage, block)
        return label if label is not None and label.done else None

    def group(self, vintage: str, name: str, unavailable: Collection[Block] = ()) -> GroupProgress:
        """Replay one group's queue up to its first unfinished window or its stopping point."""
        junctions = name == INTERSECTIONS
        queue = [w for w in self.windows if (w.junctions if junctions else w.rows_per_class[name])
                 and w.site.block not in unavailable]  # fmt: skip
        counts, unsure, missing = [], [], []
        for window in queue:
            label = self._done(vintage, window.site.block)
            if label is None:
                break
            rows = ([j for j in label.junctions if not_counted_because(j, self.config) is None] if junctions
                    else countable(label.rows, self.config, name))  # fmt: skip
            tally = Counter(r.state for r in rows if not r.unsure and not r.map_error)
            counts.append(tuple(tally[s] for s in STATES))
            unsure.append(sum(r.unsure and not r.map_error for r in rows))
            missing.append(sum(r.map_error for r in rows))
        key = tuple(counts)
        if key not in self._stops:
            self._stops[key] = stopping_point(self.model, counts)
        stop, ahead = self._stops[key], None
        if stop is None and not junctions:
            # Rows found unsure or wrong on the map so far say how many of the coming ones will be of use.
            usable = sum(map(sum, counts))
            share = (usable + 1) / (usable + sum(unsure) + sum(missing) + 1)
            coming = [w.rows_per_class[name] for w in queue[len(counts):]]
            upcoming = tuple(np.random.default_rng(self.config.seed).binomial(coming, share).tolist())
            if (key, upcoming) not in self._forecasts:
                self._forecasts[key, upcoming] = forecast(self.model, counts, upcoming)
            ahead = self._forecasts[key, upcoming]
        used = counts[:stop]
        return GroupProgress(vintage=vintage, width_class=name, counts=tuple(used), posterior=self.model.posterior(used),
                             done=stop is not None, unsure=sum(unsure[:stop]), map_errors=sum(missing[:stop]),
                             forecast=ahead, blocks=tuple(w.site.block for w in queue[: len(used)]))  # fmt: skip

    def progress(self, unavailable: dict[str, Collection[Block]] | None = None) -> list[GroupProgress]:
        """All groups, by vintage and width class."""
        blocked = unavailable or {}
        return [self.group(v, name, blocked.get(v, ())) for v in self.vintages for name in WIDTH_CLASSES]

    def needed(self, progress: Sequence[GroupProgress], unavailable: dict[str, Collection[Block]] | None = None,
               limit: int | None = None) -> list[tuple[str, PlannedWindow]]:  # fmt: skip
        """Windows the unfinished groups still need, in the order to label them; the first is the next one."""
        out: list[tuple[str, PlannedWindow]] = []
        for vintage in self.vintages:
            blocked = (unavailable or {}).get(vintage, ())
            open_classes = [g.width_class for g in progress if g.vintage == vintage and not g.done]
            for window in self.windows:
                if limit is not None and len(out) >= limit:
                    return out
                if window.site.block in blocked or not any(window.rows_per_class[c] for c in open_classes):
                    continue
                if self._done(vintage, window.site.block) is None:
                    out.append((vintage, window))
        return out

    def remaining(self, vintage: str, progress: Sequence[GroupProgress],
                  unavailable: Collection[Block] = ()) -> tuple[int, int | None]:  # fmt: skip
        """How many more windows a vintage needs until all its groups are done: the forecasts' low and high.

        A window that serves several groups is counted once, so this is less than
        their sum. The high end is ``None`` when a group may run out of windows first.
        """
        low: set[Block] = set()
        high: set[Block] = set()
        bounded = True
        for group in progress:
            if group.vintage != vintage or group.done or group.forecast is None:
                continue
            queue = [w.site.block for w in self.windows if w.rows_per_class[group.width_class]
                     and w.site.block not in unavailable][len(group.counts):]  # fmt: skip
            f = group.forecast
            low.update(queue[: f.available if f.low is None else f.low])
            high.update(queue[: f.available if f.high is None else f.high])
            bounded = bounded and f.high is not None
        least, most = (sum(self._done(vintage, b) is None for b in blocks) for blocks in (low, high))
        return least, most if bounded else None


@dataclass(frozen=True)
class RepeatReport:
    """How well second labelings match the first: row states, and the median difference in covered share (0-1)."""

    windows: int
    states: Agreement
    median_share_difference: float | None


def repeats_due(done: Mapping[tuple[str, Block], str], repeated: Collection[tuple[str, Block]],
                config: OcclusionLabelConfig) -> list[tuple[str, Block]]:  # fmt: skip
    """Finished windows to label a second time now, by a stable hash.

    ``done`` maps each finished window to its finishing time (ISO UTC);
    ``repeated`` are those already labeled twice. A window comes back only
    after ``repeat_after_windows`` others were finished, so it is not remembered.
    """
    target = round(config.repeat_share * len(done))
    times = sorted(done.values())
    ripe = [k for k, t in done.items() if k not in repeated
            and len(times) - bisect_right(times, t) >= config.repeat_after_windows]  # fmt: skip
    ripe.sort(key=lambda k: stable_fraction(f"repeat:{k[0]}:{k[1][0]}:{k[1][1]}", config.seed))
    return ripe[: max(0, target - len(repeated))]


def repeat_report(pairs: Iterable[tuple[LabeledWindow, LabeledWindow]], min_visible_m: float) -> RepeatReport:
    """Compare finished first and second labelings, over the rows sure and present in both."""
    windows, first, second, difference = 0, [], [], []
    for one, two in pairs:
        windows += 1
        other = {r.key: r for r in two.rows}
        for row in one.rows:
            again = other.get(row.key)
            if again is None or row.visible_m < min_visible_m or any(r.unsure or r.map_error for r in (row, again)):
                continue
            first.append(row.state)
            second.append(again.state)
            difference.append(abs(row.share - again.share))
    return RepeatReport(windows, agreement(first, second), median(difference) if difference else None)
