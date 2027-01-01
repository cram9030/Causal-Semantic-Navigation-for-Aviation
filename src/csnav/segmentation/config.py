"""Typed view of the segmentation configuration in ``params.yaml``.

Per CLAUDE.md, every swept or experiment-defining value (split seed, block
size, hold-out vintages, learning rate, ...) lives in ``params.yaml`` and is
read from there - never hardcoded in a script. The ``segmentation:`` block is
the experiment definition; ``ground_truth.vintages`` (already used by the
ground-truth stages) is the catalogue of labelled imagery vintages it draws
from. A vintage names the entry of ``ground_truth.label_sets`` it is labelled
by: one label set serves every vintage with the same streets and level.

Units are given per field. "Tiles" are canonical level-21 web-mercator tile
cells (~15 m on a side at San Jose's latitude; see `csnav.segmentation.splits`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class VintageSpec:
    """One labelled imagery vintage: where its labels and imagery live, and its capture year.

    ``labels_dir`` belongs to ``label_set`` and is shared by every vintage naming it.
    """

    key: str
    year: int
    label_set: str
    labels_dir: Path
    imagery_dir: Path
    streets_source: str


@dataclass(frozen=True)
class SplitConfig:
    """Spatial block-split parameters.

    ``block_tiles``: block edge length in canonical level-21 tile cells.
    ``buffer_tiles``: train tiles within this many cells (Chebyshev distance)
    of a val/test cell are dropped. ``fractions``: (train, val, test), summing
    to 1. ``canonical_level``: the web-mercator zoom level blocks are defined
    at, independent of the level any vintage's imagery was fetched at.
    ``min_intersections``: split-stats gate - minimum intersection instances
    each evaluation stratum (val, test, every hold-out vintage's strict
    subset) must contain.
    """

    block_tiles: int = 8
    buffer_tiles: int = 1
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)
    seed: int = 0
    canonical_level: int = 21
    min_intersections: int = 10

    def __post_init__(self) -> None:
        if self.block_tiles < 1:
            raise ValueError("block_tiles must be >= 1")
        if self.buffer_tiles < 0:
            raise ValueError("buffer_tiles must be >= 0")
        if len(self.fractions) != 3 or any(f < 0 for f in self.fractions):
            raise ValueError("fractions must be three non-negative numbers (train, val, test)")
        if abs(sum(self.fractions) - 1.0) > 1e-6:
            raise ValueError(f"fractions must sum to 1, got {sum(self.fractions)}")


@dataclass(frozen=True)
class VintagePlan:
    """Which vintages are trained on and which are held out whole.

    A vintage in neither list is excluded entirely (e.g. 2011, whose coarser
    level-19 imagery is a different scale regime - an explicit toggle, see
    ``docs/phase2_segmentation.md``).
    """

    train: tuple[str, ...]
    holdout: tuple[str, ...]

    def __post_init__(self) -> None:
        overlap = set(self.train) & set(self.holdout)
        if overlap:
            raise ValueError(f"vintages cannot be both train and hold-out: {sorted(overlap)}")
        if not self.train:
            raise ValueError("at least one training vintage is required")

    def role_of(self, vintage: str) -> str:
        """``"train"``, ``"holdout"`` or ``"excluded"`` for a vintage key."""
        if vintage in self.train:
            return "train"
        if vintage in self.holdout:
            return "holdout"
        return "excluded"


@dataclass(frozen=True)
class ModelConfig:
    """Mask2Former initialisation. ``revision`` pins the Hugging Face weights commit."""

    hf_id: str = "facebook/mask2former-swin-tiny-coco-panoptic"
    revision: str = "main"
    input_size: int = 512  # pixels; native 256 px tiles are resized to this for the network


@dataclass(frozen=True)
class TrainConfig:
    """Fine-tuning hyperparameters. Learning rates are per-step AdamW rates; epochs are passes over the
    (vintage-balanced) training sampler."""

    epochs: int = 30
    batch_size: int = 8
    lr: float = 1e-4
    backbone_lr_mult: float = 0.1
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    patience: int = 8  # epochs without val PQ improvement before stopping
    num_workers: int = 4
    seed: int = 0
    val_max_tiles: int = 2000  # deterministic cap on the in-loop val set (bounded per-epoch cost)
    canary_tiles: int = 8
    canary_every: int = 2  # epochs between canary overlays in TensorBoard
    vintage_balanced: bool = True
    #: Optional per-vintage sampling multipliers on top of balancing (e.g. ``{v2001: 0.5}`` to down-weight a
    #: vintage whose imagery is far older than the streets labelling it). Missing vintages default to 1.0.
    vintage_weights: dict[str, float] = field(default_factory=dict)
    augment: bool = True

    def fingerprint_fields(self) -> dict[str, Any]:
        """Everything that defines a run, minus what may change mid-run without invalidating it
        (``epochs`` - extend a run - and ``patience``, ``num_workers``, canary/val logging cadence)."""
        skip = {"epochs", "patience", "num_workers", "canary_every"}
        return {k: v for k, v in asdict(self).items() if k not in skip}


@dataclass(frozen=True)
class EvalConfig:
    """Inference/matching thresholds. ``iou_thresh`` is the instance match IoU (>= 0.5 keeps matches unique).
    ``edge_ignore_px`` > 0 additionally reports an edge-tolerant variant that ignores a band of that many
    native pixels around every road/intersection boundary (label-noise ablation)."""

    score_thresh: float = 0.5
    mask_thresh: float = 0.5
    overlap_thresh: float = 0.8
    iou_thresh: float = 0.5
    edge_ignore_px: int = 3
    batch_size: int = 8


@dataclass(frozen=True)
class BootstrapConfig:
    """Spatial block bootstrap for confidence intervals on the noise priors."""

    n: int = 1000
    seed: int = 0
    ci: float = 0.9


@dataclass(frozen=True)
class SegmentationParams:
    """Everything the segmentation stages read from ``params.yaml``."""

    vintages: dict[str, VintageSpec]
    plan: VintagePlan
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)
    gsd_m: float = 0.06  # nominal native ground sample distance (m/px), recorded in the priors
    stratum: str = "native_6cm"
    #: Evaluation-stratum family the noise priors are fitted on: ``holdout_strict`` (hold-out vintage x
    #: spatial-test blocks - neither place nor capture seen; the default) or ``holdout`` (all hold-out tiles).
    priors_from: str = "holdout_strict"

    def used_vintages(self) -> list[VintageSpec]:
        """Train then hold-out vintage specs, in configured order."""
        return [self.vintages[key] for key in (*self.plan.train, *self.plan.holdout)]


def _dataclass_from(cls: type, raw: dict[str, Any] | None):
    raw = dict(raw or {})
    known = cls.__dataclass_fields__  # type: ignore[attr-defined]
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys in params: {sorted(unknown)}")
    if "fractions" in raw:
        raw["fractions"] = tuple(float(f) for f in raw["fractions"])
    return cls(**raw)


def parse_params(raw: dict[str, Any], root: str | Path = ".") -> SegmentationParams:
    """Build `SegmentationParams` from an already-parsed ``params.yaml`` mapping.

    ``root`` resolves the relative paths in ``params.yaml`` (the repo root when
    run under DVC).
    """
    root = Path(root)
    gt = raw["ground_truth"]
    seg = raw["segmentation"]
    output_dir = root / gt["output_dir"]

    label_sets = {str(k): v for k, v in gt["label_sets"].items()}
    vintages: dict[str, VintageSpec] = {}
    for key, item in gt["vintages"].items():
        key = str(key)
        if "year" not in item:
            raise ValueError(f"ground_truth.vintages.{key} needs a `year:` for the segmentation stages")
        label_set = str(item["label_set"])
        if label_set not in label_sets:
            raise ValueError(f"ground_truth.vintages.{key} names label set {label_set!r}, which is not in ground_truth.label_sets")
        vintages[key] = VintageSpec(
            key=key,
            year=int(item["year"]),
            label_set=label_set,
            labels_dir=output_dir / label_set,
            imagery_dir=root / item["imagery_dir"],
            streets_source=str(label_sets[label_set]["streets_geojson"]),
        )

    plan = VintagePlan(
        train=tuple(str(v) for v in seg["train_vintages"]),
        holdout=tuple(str(v) for v in seg.get("holdout_vintages", ())),
    )
    missing = [v for v in (*plan.train, *plan.holdout) if v not in vintages]
    if missing:
        raise ValueError(f"segmentation vintages not declared in ground_truth.vintages: {missing}")

    return SegmentationParams(
        vintages=vintages,
        plan=plan,
        split=_dataclass_from(SplitConfig, seg.get("split")),
        model=_dataclass_from(ModelConfig, seg.get("model")),
        train=_dataclass_from(TrainConfig, seg.get("train")),
        eval=_dataclass_from(EvalConfig, seg.get("eval")),
        bootstrap=_dataclass_from(BootstrapConfig, seg.get("bootstrap")),
        gsd_m=float(seg.get("gsd_m", 0.06)),
        stratum=str(seg.get("stratum", "native_6cm")),
        priors_from=str(seg.get("priors_from", "holdout_strict")),
    )


def load_params(path: str | Path = "params.yaml", root: str | Path | None = None) -> SegmentationParams:
    """Read ``params.yaml`` (default: the repo-root one DVC uses) into `SegmentationParams`."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return parse_params(raw, root if root is not None else path.parent)
