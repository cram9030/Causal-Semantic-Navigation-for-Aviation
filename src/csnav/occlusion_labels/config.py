"""Typed view of ``params.yaml``'s ``occlusion_labels:`` block. Every key is required: nothing falls back silently."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from csnav.segmentation.windows import Bounds

#: Width classes, narrowest first.
WIDTH_CLASSES = ("narrow", "medium", "wide")


def width_class(width_m: float | None, edges_m: tuple[float, float]) -> str | None:
    """The class of a recorded curb-to-curb width (meters): below the first edge, below the second, or above.

    ``None`` when CSJ records no width: such a row belongs to no group.
    """
    if width_m is None or width_m <= 0.0:
        return None
    return WIDTH_CLASSES[sum(width_m >= edge for edge in edges_m)]


@dataclass(frozen=True)
class OcclusionLabelConfig:
    """Sampling settings.

    ``aoi`` is WGS84 degrees ``(min_lon, min_lat, max_lon, max_lat)``;
    ``window_margin_cells`` canonical cells; ``min_visible_m`` and
    ``width_class_edges_m`` meters (``None`` until the cut-offs are chosen).
    """

    aoi: Bounds
    streets: Path
    window_margin_cells: int
    seed: int
    min_visible_m: float
    width_class_edges_m: tuple[float, float] | None

    def __post_init__(self) -> None:
        if not (self.aoi[0] < self.aoi[2] and self.aoi[1] < self.aoi[3]):
            raise ValueError(f"occlusion_labels.aoi is empty: {self.aoi}")
        if not self.min_visible_m > 0.0:
            raise ValueError("min_visible_m must be > 0 meters")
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
        )
