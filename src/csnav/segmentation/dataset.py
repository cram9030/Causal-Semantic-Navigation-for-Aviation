"""Lazy per-tile training/evaluation data over the split manifest.

Memory (CLAUDE.md "never materialize the full per-tile dataset"): a
`TileDataset` holds only ``(vintage, stem)`` keys; each ``__getitem__`` reads
one tile's imagery and label from disk and lets them go. Evaluation uses
`iter_eval_samples`, a single-pass generator.

Label conversion happens on the fly, straight from a `PanopticLabel`'s
semantic + instance bands to Mask2Former's ``mask_labels``/``class_labels``
(one binary mask per segment, with background as a single "stuff" segment of
class 0). There is no intermediate COCO-panoptic PNG export.

Pixel frame: arrays are the tile's native raster grid (EPSG:4326, as written
by ``scripts/build_ground_truth.py``); ``input_size`` is the square network
input in pixels. Augmentations are rotations by multiples of 90 degrees,
flips (nadir imagery has no preferred orientation) and photometric jitter -
nothing that resamples geometry, so labels stay exact.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from csnav.data.ground_truth.labels import PanopticClass, PanopticLabel
from csnav.segmentation.config import VintageSpec
from csnav.segmentation.splits import TileRecord
from csnav.viz.ground_truth_gallery import read_imagery_rgb

#: ImageNet normalisation - what the Swin backbone was pretrained with.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

NUM_CLASSES = len(PanopticClass)


def tile_paths(record: TileRecord, vintages: Mapping[str, VintageSpec]) -> tuple[Path, Path]:
    """``(imagery_path, label_raster_path)`` for a manifest record."""
    spec = vintages[record.vintage]
    return spec.imagery_dir / f"{record.stem}.tif", spec.labels_dir / f"{record.stem}.tif"


def load_tile(record: TileRecord, vintages: Mapping[str, VintageSpec]) -> tuple[np.ndarray, PanopticLabel]:
    """One tile's ``(imagery RGB uint8 (H, W, 3), PanopticLabel)``, checked for pixel alignment."""
    imagery_path, label_path = tile_paths(record, vintages)
    image = read_imagery_rgb(imagery_path)
    label = PanopticLabel.load(label_path)
    if image.shape[:2] != label.semantic.shape:
        raise ValueError(
            f"{record.key}: imagery {image.shape[:2]} and label {label.semantic.shape} are not pixel-aligned"
        )
    return image, label


def label_to_targets(semantic: np.ndarray, instance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mask2Former targets from native label bands.

    Returns ``(masks, classes)``: ``masks`` is bool ``(N, H, W)`` - one mask for
    the background "stuff" segment (if any background pixel exists), then one
    per non-zero instance id in ascending order; ``classes`` is int64 ``(N,)``.
    An instance's class is the semantic class of its pixels (labels guarantee
    this is unique; the majority is taken defensively).
    """
    masks: list[np.ndarray] = []
    classes: list[int] = []
    background = semantic == int(PanopticClass.BACKGROUND)
    if background.any():
        masks.append(background)
        classes.append(int(PanopticClass.BACKGROUND))
    for inst_id in np.unique(instance):
        if inst_id == 0:
            continue
        mask = instance == inst_id
        values = semantic[mask]
        cls = int(np.bincount(values.astype(np.int64), minlength=NUM_CLASSES).argmax())
        if cls == int(PanopticClass.BACKGROUND):
            continue
        masks.append(mask)
        classes.append(cls)
    h, w = semantic.shape
    if not masks:
        return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.int64)
    return np.stack(masks), np.asarray(classes, dtype=np.int64)


def augment(
    image: np.ndarray, semantic: np.ndarray, instance: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply one random geometric (rot90 x flip) and photometric augmentation, identically to image and labels."""
    k = int(rng.integers(4))
    flip = bool(rng.integers(2))

    def geo(a: np.ndarray) -> np.ndarray:
        a = np.rot90(a, k, axes=(0, 1))
        return np.flip(a, axis=1) if flip else a

    image, semantic, instance = geo(image), geo(semantic), geo(instance)
    contrast = rng.uniform(0.8, 1.2)
    brightness = rng.uniform(-20.0, 20.0)
    channel_gain = rng.uniform(0.95, 1.05, size=3)
    img = image.astype(np.float32)
    mean = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean) * contrast + mean + brightness
    img = img * channel_gain
    image = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image), np.ascontiguousarray(semantic), np.ascontiguousarray(instance)


def to_pixel_values(images: np.ndarray | Sequence[np.ndarray], input_size: int) -> torch.Tensor:
    """Normalised ``(B, 3, input_size, input_size)`` float tensor from uint8 ``(H, W, 3)`` image(s)."""
    if isinstance(images, np.ndarray) and images.ndim == 3:
        images = [images]
    arr = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in images])
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    if tensor.shape[-1] != input_size or tensor.shape[-2] != input_size:
        tensor = F.interpolate(tensor, size=(input_size, input_size), mode="bilinear", align_corners=False)
    return tensor


def _resize_masks(masks: np.ndarray, size: int) -> torch.Tensor:
    t = torch.from_numpy(masks.astype(np.float32))
    if t.shape[0] == 0:
        return torch.zeros((0, size, size), dtype=torch.float32)
    if t.shape[-1] != size or t.shape[-2] != size:
        t = F.interpolate(t[None], size=(size, size), mode="nearest")[0]
    return t


class TileDataset(Dataset):
    """Map-style dataset over manifest records; loads one tile per ``__getitem__``.

    Holds only manifest `TileRecord`s (a few hundred bytes each) - never pixel data.
    """

    def __init__(
        self,
        records: Iterable[TileRecord],
        vintages: Mapping[str, VintageSpec],
        input_size: int,
        augment: bool = False,
    ) -> None:
        self.vintages = dict(vintages)
        self.input_size = input_size
        self.augment = augment
        self._records: list[TileRecord] = list(records)

    def __len__(self) -> int:
        return len(self._records)

    def record(self, index: int) -> TileRecord:
        return self._records[index]

    def balanced_weights(self, multipliers: Mapping[str, float] | None = None) -> torch.Tensor:
        """Per-sample weights making every vintage equally likely per draw (``WeightedRandomSampler``),
        optionally scaled per vintage by ``multipliers`` (default 1.0)."""
        counts = Counter(r.vintage for r in self._records)
        multipliers = multipliers or {}
        return torch.tensor(
            [multipliers.get(r.vintage, 1.0) / counts[r.vintage] for r in self._records], dtype=torch.double
        )

    def __getitem__(self, index: int) -> dict:
        record = self._records[index]
        image, label = load_tile(record, self.vintages)
        semantic, instance = label.semantic, label.instance
        if self.augment:
            # Draw from torch's RNG: per-worker, re-seeded every epoch by the DataLoader.
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            image, semantic, instance = augment(image, semantic, instance, rng)
        masks, classes = label_to_targets(semantic, instance)
        return {
            "pixel_values": to_pixel_values(image, self.input_size)[0],
            "mask_labels": _resize_masks(masks, self.input_size),
            "class_labels": torch.from_numpy(classes),
            "key": record.key,
        }


def collate(batch: Sequence[dict]) -> dict:
    """Stack pixel values; keep per-image variable-length mask/class lists (Mask2Former's input format)."""
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "mask_labels": [b["mask_labels"] for b in batch],
        "class_labels": [b["class_labels"] for b in batch],
        "keys": [b["key"] for b in batch],
    }


@dataclass(frozen=True)
class EvalSample:
    """One tile for evaluation: native-resolution imagery and label."""

    record: TileRecord
    image: np.ndarray
    label: PanopticLabel


def iter_eval_samples(records: Iterable[TileRecord], vintages: Mapping[str, VintageSpec]) -> Iterator[EvalSample]:
    """Single-pass generator of `EvalSample`s - one tile resident at a time."""
    for record in records:
        image, label = load_tile(record, vintages)
        yield EvalSample(record=record, image=image, label=label)
