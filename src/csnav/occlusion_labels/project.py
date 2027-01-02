"""Everything the labeling tools share, loaded once from ``params.yaml``: settings, windows, imagery and labels."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import yaml

from csnav.data.arcgis.client import ArcGISTileClient
from csnav.data.arcgis.streets import StreetSegment, segments_from_geojson
from csnav.data.street_topology import StreetRules
from csnav.occlusion_labels.config import Block, OcclusionLabelConfig
from csnav.occlusion_labels.rows import StreetIndex, WindowRows, window_rows
from csnav.occlusion_labels.sampler import PlannedWindow, Sampler, plan_windows
from csnav.occlusion_labels.storage import LabeledWindow, LabelStore, WindowLabel, new_label, streets_fingerprint
from csnav.occlusion_labels.tiles import LabelImagery, vintage_client
from csnav.segmentation.config import SplitConfig, load_params
from csnav.segmentation.windows import CalibrationWindow


class NotReadyError(ValueError):
    """Something has to be fetched or decided before labeling can start; the message says what."""


@dataclass
class LabelingProject:
    """One project's labeling setup.

    ``imagery`` is keyed by hold-out vintage; ``base_url`` the ArcGIS services
    root; ``streets_path`` the pinned street snapshot ``segments`` came from.
    """

    config: OcclusionLabelConfig
    split: SplitConfig
    rules: StreetRules
    segments: list[StreetSegment]
    imagery: dict[str, LabelImagery]
    store: LabelStore
    base_url: str
    streets_path: Path

    @classmethod
    def load(cls, params_path: str | Path) -> LabelingProject:
        """From ``params.yaml``; paths in it are relative to its directory. Raises `NotReadyError`."""
        params_path = Path(params_path)
        raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
        root = params_path.resolve().parent
        seg = load_params(params_path)
        config = OcclusionLabelConfig.from_params(raw["occlusion_labels"])
        streets = root / config.streets
        if not streets.exists():
            raise NotReadyError(f"{streets} not found: run scripts/count_occlusion_groups.py --fetch-streets first")
        if config.width_class_edges_m is None:
            raise NotReadyError("set occlusion_labels.width_class_edges_m in params.yaml first: the width classes "
                                "are fixed before labeling, from scripts/count_occlusion_groups.py's output")  # fmt: skip
        imagery = {}
        for vintage in seg.plan.holdout:
            service = seg.vintages[vintage].imagery_dir.name  # folders are named after the tile service everywhere
            imagery[vintage] = LabelImagery(root / config.geotiff_dir / service, root / config.imagery_dir / service,
                                            seg.split.canonical_level)  # fmt: skip
        return cls(
            config=config,
            split=seg.split,
            rules=StreetRules.from_params(raw["ground_truth"]),
            segments=segments_from_geojson(json.loads(streets.read_text(encoding="utf-8"))),
            imagery=imagery,
            store=LabelStore(root / config.labels_dir),
            base_url=raw["imagery"]["base_url"],
            streets_path=streets,
        )

    @property
    def vintages(self) -> tuple[str, ...]:
        """The hold-out vintages, in labeling order."""
        return tuple(self.imagery)

    @cached_property
    def index(self) -> StreetIndex:
        """The street rows, spatially indexed."""
        return StreetIndex(self.segments)

    @cached_property
    def windows(self) -> dict[Block, PlannedWindow]:
        """Every window of the labeling AOI by block, in sampling order."""
        return {w.site.block: w for w in plan_windows(self.config, self.split, self.index, self.rules)}

    def sampler(self) -> Sampler:
        """A sampler over the labels on disk."""
        return Sampler(self.config, list(self.windows.values()), self.vintages, self.labeled)

    def labeled(self, vintage: str, block: Block, repeat: bool = False) -> LabeledWindow | None:
        """A saved label's states at the project's cut-offs, or ``None`` when there is no label."""
        return self.store.labeled(vintage, block, self.config.state_cutoffs, repeat)

    def repeat_pairs(self, vintage: str) -> list[tuple[LabeledWindow, LabeledWindow]]:
        """First and second labeling of every window finished both times. At most `repeat_share` of the windows."""
        pairs = []
        for block in self.store.blocks(vintage, repeat=True):
            first, second = self.labeled(vintage, block), self.labeled(vintage, block, repeat=True)
            if block in self.windows and first is not None and first.done and second is not None and second.done:
                pairs.append((first, second))
        return pairs

    def finished(self, need_imagery: bool = True) -> Iterator[tuple[CalibrationWindow, WindowLabel]]:
        """Every finished window whose streets and imagery are as they were when it was labeled, one at a time.

        With ``need_imagery``, raises `NotReadyError` when a window's tiles are not on this machine: going on
        without it would change the sample without anyone noticing.
        """
        for vintage, imagery in self.imagery.items():
            for block in self.store.blocks(vintage):
                label, planned = self.store.load(vintage, block), self.windows.get(block)
                if planned is None or label is None or not label.done:
                    continue
                site = planned.site
                if need_imagery and imagery.window(site).unfetched:
                    raise NotReadyError(f"the imagery of labeled window {vintage}/block_{block[0]}_{block[1]} is not on this "
                                        "machine: run scripts/fetch_occlusion_imagery.py")  # fmt: skip
                if self.changes(label):
                    continue
                yield CalibrationWindow(vintage, block, site.cells, site.bounds, site.rank), label

    def unavailable(self) -> dict[str, set[Block]]:
        """Per vintage, the blocks known to lack usable imagery: recorded with the labels, or found on this machine."""
        sites = [w.site for w in self.windows.values()]
        known = self.store.unavailable()
        return {v: i.unavailable(sites, self.config.min_window_coverage) | (known.get(v, set()) & self.windows.keys())
                for v, i in self.imagery.items()}  # fmt: skip

    def client(self, vintage: str) -> ArcGISTileClient:
        """The tile service of a vintage."""
        return vintage_client(self.base_url, self.imagery[vintage].existing_dir)

    def rows(self, block: Block) -> WindowRows:
        """A window's rows and junctions from the pinned street snapshot (ENU meters)."""
        bounds = self.windows[block].site.bounds
        return window_rows(self.index.near(bounds), bounds, self.rules)

    def fresh_label(self, vintage: str, block: Block) -> WindowLabel:
        """An untouched label for a window whose imagery is on disk; nothing is written."""
        window = self.windows[block]
        return new_label(vintage, window.site, self.rows(block), window.repeated,
                         self.imagery[vintage].fingerprint(window.site))  # fmt: skip

    def changes(self, label: WindowLabel) -> list[str]:
        """What has changed under a saved label since it was drawn, in words; empty when nothing has.

        Imagery is compared only when the whole window is on disk.
        """
        out = []
        window = self.windows.get(label.block)
        if window is None:
            return ["this window is no longer part of the labeling area"]
        if self.fresh_streets_fingerprint(label.block) != label.streets_fingerprint:
            out.append("the street rows here have changed since this window was labeled")
        tiles = self.imagery[label.vintage].window(window.site)
        if tiles.paths and not tiles.unfetched and self.imagery[label.vintage].fingerprint(window.site) != label.imagery_fingerprint:
            out.append("the imagery here has changed since this window was labeled")
        return out

    def fresh_streets_fingerprint(self, block: Block) -> str:
        """The fingerprint a label made now would get for its street rows."""
        return streets_fingerprint(self.rows(block))
