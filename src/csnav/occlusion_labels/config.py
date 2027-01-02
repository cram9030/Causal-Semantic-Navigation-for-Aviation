"""Typed view of ``params.yaml``'s ``occlusion_labels:`` block. Every key is required: nothing falls back silently."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from csnav.segmentation.windows import Bounds

#: A split block ``(row, col)``: what identifies a labeling window.
Block = tuple[int, int]
#: Occlusion states, in the order every count and rate uses.
STATES = ("clear", "partial", "hidden")
#: Width classes, narrowest first.
WIDTH_CLASSES = ("narrow", "medium", "wide")


def width_class(width_m: float | None, edges_m: tuple[float, float]) -> str | None:
    """The class of a recorded curb-to-curb width (meters): below the first edge, below the second, or above.

    ``None`` when CSJ records no width: such a row belongs to no group.
    """
    if width_m is None or width_m <= 0.0:
        return None
    return WIDTH_CLASSES[sum(width_m >= edge for edge in edges_m)]


def state_of(covered_share: float, cutoffs: tuple[float, float]) -> str:
    """The state of a covered share (0-1): below the first cut-off, from the second up, or between."""
    return STATES[sum(covered_share >= c for c in cutoffs)]


@dataclass(frozen=True)
class PrecisionConfig:
    """When a group's sample is big enough. Rates and shares are fractions (0-1)."""

    target_half_width: float
    ci: float
    min_windows: int
    min_rows_per_state: int | None
    prior_alpha: float
    rho_prior: tuple[float, float]
    unsure_warn_share: float

    def __post_init__(self) -> None:
        if not 0.0 < self.target_half_width < 0.5 or not 0.0 < self.ci < 1.0:
            raise ValueError("target_half_width must be in (0, 0.5) and ci in (0, 1)")
        if self.min_windows < 1 or self.prior_alpha <= 0.0 or min(self.rho_prior) <= 0.0:
            raise ValueError("min_windows must be >= 1, prior_alpha and rho_prior > 0")

    @classmethod
    def from_dict(cls, block: Mapping[str, Any]) -> PrecisionConfig:
        """From the block's ``precision:`` part; a missing key raises ``KeyError``."""
        rows = block["min_rows_per_state"]
        return cls(
            target_half_width=float(block["target_half_width"]),
            ci=float(block["ci"]),
            min_windows=int(block["min_windows"]),
            min_rows_per_state=None if rows is None else int(rows),
            prior_alpha=float(block["prior_alpha"]),
            rho_prior=tuple(float(v) for v in block["rho_prior"]),  # type: ignore[arg-type]
            unsure_warn_share=float(block["unsure_warn_share"]),
        )


@dataclass(frozen=True)
class OcclusionLabelConfig:
    """Sampling settings.

    ``aoi`` is WGS84 degrees ``(min_lon, min_lat, max_lon, max_lat)``;
    ``window_margin_cells`` canonical cells; ``min_visible_m`` and
    ``width_class_edges_m`` meters (``None`` until the cut-offs are chosen).
    ``geotiff_dir`` holds the archived WGS84 GeoTIFFs (one folder per service)
    and is only read; ``imagery_dir`` takes the tiles fetched for labeling. A
    label's fingerprint covers those files' bytes, so neither may point at
    tiles stored another way.
    """

    aoi: Bounds
    streets: Path
    window_margin_cells: int
    seed: int
    min_visible_m: float
    width_class_edges_m: tuple[float, float] | None
    state_cutoffs: tuple[float, float]
    labels_dir: Path
    geotiff_dir: Path
    imagery_dir: Path
    min_window_coverage: float
    tile_estimate_kb: float
    fetch_batch_windows: int
    repeat_share: float
    repeat_after_windows: int
    precision: PrecisionConfig

    def __post_init__(self) -> None:
        if not (self.aoi[0] < self.aoi[2] and self.aoi[1] < self.aoi[3]):
            raise ValueError(f"occlusion_labels.aoi is empty: {self.aoi}")
        if not self.min_visible_m > 0.0:
            raise ValueError("min_visible_m must be > 0 meters")
        low, high = self.state_cutoffs
        if not 0.0 < low < high <= 1.0:
            raise ValueError(f"state_cutoffs must be two increasing shares in (0, 1], got {self.state_cutoffs}")
        edges = self.width_class_edges_m
        if edges is not None and not (len(edges) == 2 and 0.0 < edges[0] < edges[1]):
            raise ValueError(f"width_class_edges_m must be two increasing widths in meters, got {edges}")

    @classmethod
    def from_params(cls, block: Mapping[str, Any]) -> OcclusionLabelConfig:
        """From ``params.yaml``'s ``occlusion_labels:`` block; a missing key raises ``KeyError``."""
        aoi, edges = block["aoi"], block["width_class_edges_m"]
        return cls(
            aoi=tuple(float(aoi[k]) for k in ("min_lon", "min_lat", "max_lon", "max_lat")),  # type: ignore[arg-type]
            streets=Path(block["streets"]),
            window_margin_cells=int(block["window_margin_cells"]),
            seed=int(block["seed"]),
            min_visible_m=float(block["min_visible_m"]),
            width_class_edges_m=None if edges is None else tuple(float(e) for e in edges),  # type: ignore[arg-type]
            state_cutoffs=tuple(float(c) for c in block["state_cutoffs"]),  # type: ignore[arg-type]
            labels_dir=Path(block["labels_dir"]),
            geotiff_dir=Path(block["geotiff_dir"]),
            imagery_dir=Path(block["imagery_dir"]),
            min_window_coverage=float(block["min_window_coverage"]),
            tile_estimate_kb=float(block["tile_estimate_kb"]),
            fetch_batch_windows=int(block["fetch_batch_windows"]),
            repeat_share=float(block["repeat_share"]),
            repeat_after_windows=int(block["repeat_after_windows"]),
            precision=PrecisionConfig.from_dict(block["precision"]),
        )
