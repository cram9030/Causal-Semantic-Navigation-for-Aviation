"""Everything the offline slice scripts need besides the tracks, and the settings they share, from ``params.yaml``.

`solve_slices` and `visualize_slices` build it here, so both look at the same
flights, streets, camera and masks.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

from csnav.data.arcgis.streets import segments_from_geojson
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.data.street_topology import StreetRules
from csnav.scene_graph.slice_builder import SliceBuilder
from csnav.segmentation.features import FeatureConfig
from csnav.segmentation.noise_priors import NoisePriors
from csnav.sim.flight_masks import FrameMasks, SliceSelection
from csnav.sim.frames import StreetIndex, TileMosaic, camera_view
from csnav.sim.segmenters import (
    NoisyOracleSource,
    OracleSource,
    SavedMasks,
    SegmentationSource,
)
from csnav.sim.setup import dem_ground, sim_scenario
from csnav.sim.track_io import StoredSlice
from csnav.trajectory.config import Scenario
from csnav.trajectory.manifest import ManifestBundle

logger = logging.getLogger(__name__)

#: Segmentation sources drawn from the street map, not predicted by the network.
SYNTHETIC = ("oracle", "noisy_oracle")
#: Gives each slice the source of its masks.
MaskSource = Callable[[StoredSlice], SegmentationSource]
_S = TypeVar("_S", bound="SliceSettings")


@dataclass(frozen=True)
class SliceSettings:
    """What the slice scripts' ``params.yaml`` blocks have in common.

    ``segmenter`` is ``mask2former`` (saved masks) or one of `SYNTHETIC`, with
    ``seed`` for ``noisy_oracle``. ``imagery_dir`` is the tiles shown behind the
    masks (``None``: masks only), ``image_px`` the width of stored frames in pixels.
    """

    tracks: tuple[int, ...]
    every_n_slices: int
    max_slices: int
    segmenter: str
    seed: int
    imagery_dir: str | None
    image_px: int

    def __post_init__(self) -> None:
        if self.segmenter not in ("mask2former", *SYNTHETIC):
            raise ValueError(f"unknown segmenter {self.segmenter!r} (mask2former, {', '.join(SYNTHETIC)})")

    @classmethod
    def from_params(cls: type[_S], raw: Mapping[str, Any], block: str) -> _S:
        """From ``causal_model.<block>``. Every key must be there, and no other: a default here would hide a setting that ``params.yaml`` defines."""
        values, names = raw["causal_model"][block], {f.name for f in fields(cls)}
        if unknown := sorted(set(values) - names):
            raise ValueError(f"unknown causal_model.{block} keys: {unknown}")
        if missing := sorted(names - set(values)):
            raise ValueError(f"missing causal_model.{block} keys: {missing}")
        return cls(**{**values, "tracks": tuple(values["tracks"])})

    @property
    def selection(self) -> SliceSelection:
        """Which slices of the tracks file are used."""
        return SliceSelection(self.tracks, self.every_n_slices, self.max_slices)


@dataclass(frozen=True)
class SliceInputs:
    """The simulated world around the tracks: scenario, pinned manifests, streets, labels and the runtime's own builder."""

    raw: Mapping[str, Any]
    root: Path
    scenario: Scenario
    manifests: ManifestBundle
    builder: SliceBuilder
    streets: StreetIndex
    labels: GroundTruthBuilder

    @classmethod
    def from_params(cls, raw: Mapping[str, Any], root: Path, manifests: Path | None = None) -> SliceInputs:
        """``root`` is the folder ``params.yaml`` is in; ``manifests`` replaces the bundle in ``sim_dir``."""
        cm, rules, scenario = raw["causal_model"], StreetRules.from_params(raw["ground_truth"]), sim_scenario(raw, root)
        streets = json.loads((root / raw["streets"]["output"]).read_text(encoding="utf-8"))
        return cls(
            raw, root, scenario,
            ManifestBundle.load(manifests or root / cm["output"]["sim_dir"] / "manifests.json"),
            SliceBuilder(scenario.conops, dem_ground(raw, root / raw["lidar"]["output"]), FeatureConfig.from_dict(cm.get("features")), rules),
            StreetIndex(segments_from_geojson(streets)),
            GroundTruthBuilder(**rules.builder_kwargs()),
        )  # fmt: skip

    @property
    def tracks_path(self) -> Path:
        """The simulated tracks."""
        return self.root / self.raw["causal_model"]["output"]["sim_dir"] / "tracks.parquet"

    def mosaic(self, settings: SliceSettings) -> TileMosaic | None:
        """The imagery behind the masks, ``None`` (with a warning if it was asked for) when there is none."""
        if not settings.imagery_dir:
            return None
        directory, level = self.root / settings.imagery_dir, self.scenario.conops.tile_level
        if directory.is_dir() and level is not None:
            return TileMosaic(directory, level)
        logger.warning("no imagery at %s (or no conops.tile_level): frames show the mask only", directory)
        return None

    def mask_source(self, settings: SliceSettings) -> MaskSource:
        """What gives each slice its masks: the network's saved ones, or a synthetic source."""
        cm, seg = self.raw["causal_model"], self.raw.get("segmentation", {})
        if settings.segmenter == "mask2former":
            directory = self.root / cm["output"]["flight_masks_dir"]
            iou, inside = float(seg["eval"]["iou_thresh"]), cm["calibration"]["piece_min_inside"]

            def saved(stored: StoredSlice) -> SavedMasks:
                view = camera_view(self.builder.camera, stored.truth.state, stored.truth.attitude, stored.ground_height_m)
                return SavedMasks(FrameMasks.load(FrameMasks.path(directory, stored), view), iou, inside)

            return saved
        source: SegmentationSource = OracleSource()
        if settings.segmenter == "noisy_oracle":
            source = NoisyOracleSource.from_noise_priors(NoisePriors.load(self.root / seg["output"]["priors"]), seed=settings.seed)
        return lambda stored: source
