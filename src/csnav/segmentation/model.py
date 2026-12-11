"""`Mask2FormerModel` and `PanopticResult` (integration plan §7 UML).

Wraps Hugging Face ``Mask2FormerForUniversalSegmentation``
(https://huggingface.co/docs/transformers/model_doc/mask2former; method:
https://arxiv.org/abs/2112.01527). Fine-tuning starts from a COCO-panoptic
checkpoint pinned by id + revision in ``params.yaml``; the classification head
is re-initialised for this project's three classes.

Preprocessing is this package's own (`csnav.segmentation.dataset.to_pixel_values`),
identical for training and inference. Only post-processing is delegated to
``Mask2FormerImageProcessor.post_process_panoptic_segmentation``, which needs
no downloaded files. Predictions come back at the tile's *native* resolution,
so scoring is always against the native label, never an upsampled one.

Checkpoints store the model config alongside its weights, so a checkpoint
reloads with no network access (the pretrained download only happens once,
at the start of training).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from csnav.data.ground_truth.labels import PanopticClass
from csnav.segmentation.dataset import to_pixel_values

ID2LABEL = {int(c): c.name.lower() for c in PanopticClass}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


@dataclass(frozen=True)
class PanopticInstance:
    """One predicted thing instance: id in the instance band, class, confidence in [0, 1], area in native pixels."""

    instance_id: int
    class_id: int
    score: float
    area_px: int


@dataclass(frozen=True)
class PanopticResult:
    """A tile's panoptic prediction on its native pixel grid.

    ``semantic`` (uint8) and ``instance`` (int32) mirror `PanopticLabel`'s
    bands: background is class 0 / instance 0; every non-zero instance id has
    exactly one `PanopticInstance`. ``confidence_map`` holds each pixel's
    segment score (0 where background).
    """

    semantic: np.ndarray
    instance: np.ndarray
    instances: tuple[PanopticInstance, ...]
    confidence_map: np.ndarray

    @property
    def scores(self) -> dict[int, float]:
        return {i.instance_id: i.score for i in self.instances}


def tiny_config(input_size: int = 64):
    """A tiny random-init Mask2Former config (~0.35 M params) for offline tests and CPU smoke runs."""
    from transformers import Mask2FormerConfig, SwinConfig

    backbone = SwinConfig(
        embed_dim=16,
        depths=[1, 1, 1, 1],
        num_heads=[1, 1, 1, 1],
        window_size=4,
        image_size=input_size,
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )
    return Mask2FormerConfig(
        backbone_config=backbone,
        hidden_dim=32,
        mask_feature_size=32,
        feature_size=32,
        num_queries=8,
        encoder_layers=1,
        decoder_layers=2,
        encoder_feedforward_dim=64,
        dim_feedforward=64,
        num_attention_heads=2,
        train_num_points=256,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        use_pretrained_backbone=False,
    )


class Mask2FormerModel:
    """Thin wrapper: construction, checkpoint I/O, and native-resolution panoptic inference."""

    def __init__(self, network: torch.nn.Module, input_size: int, device: str | torch.device | None = None) -> None:
        self.network = network
        self.input_size = input_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.network.to(self.device)
        self._processor = None

    # ---- construction -------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, hf_id: str, revision: str, input_size: int, device=None) -> "Mask2FormerModel":
        """Load a pretrained checkpoint (network access) with a fresh 3-class head."""
        from transformers import Mask2FormerForUniversalSegmentation

        network = Mask2FormerForUniversalSegmentation.from_pretrained(
            hf_id, revision=revision, id2label=ID2LABEL, label2id=LABEL2ID, ignore_mismatched_sizes=True
        )
        return cls(network, input_size, device)

    @classmethod
    def from_config(cls, config, input_size: int, device=None) -> "Mask2FormerModel":
        """Random-init model from a ``Mask2FormerConfig`` (e.g. `tiny_config`)."""
        from transformers import Mask2FormerForUniversalSegmentation

        return cls(Mask2FormerForUniversalSegmentation(config), input_size, device)

    # ---- checkpoints --------------------------------------------------------------

    def state(self, **extra: Any) -> dict[str, Any]:
        return {
            "config": self.network.config.to_dict(),
            "input_size": self.input_size,
            "model_state": self.network.state_dict(),
            **extra,
        }

    def save(self, path: str | Path, **extra: Any) -> None:
        """Write weights + config (+ any ``extra`` such as optimizer state, epoch) atomically."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(self.state(**extra), tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path, device=None) -> tuple["Mask2FormerModel", dict[str, Any]]:
        """Rebuild from a checkpoint with no network access. Returns ``(model, checkpoint_dict)``."""
        from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        config = Mask2FormerConfig.from_dict(ckpt["config"])
        config.use_pretrained_backbone = False
        network = Mask2FormerForUniversalSegmentation(config)
        network.load_state_dict(ckpt["model_state"])
        return cls(network, int(ckpt["input_size"]), device), ckpt

    # ---- training / inference -----------------------------------------------------

    def loss(self, pixel_values: torch.Tensor, mask_labels: Sequence[torch.Tensor], class_labels: Sequence[torch.Tensor]):
        """Forward pass with targets; returns the Hungarian-matched Mask2Former loss (scalar tensor)."""
        out = self.network(
            pixel_values=pixel_values.to(self.device),
            mask_labels=[m.to(self.device) for m in mask_labels],
            class_labels=[c.to(self.device) for c in class_labels],
        )
        return out.loss

    def _post(self):
        if self._processor is None:
            from transformers import Mask2FormerImageProcessor

            self._processor = Mask2FormerImageProcessor()
        return self._processor

    @torch.no_grad()
    def infer(
        self,
        images: np.ndarray | Sequence[np.ndarray],
        score_thresh: float = 0.5,
        mask_thresh: float = 0.5,
        overlap_thresh: float = 0.8,
    ) -> list[PanopticResult]:
        """Panoptic prediction for uint8 ``(H, W, 3)`` image(s), at each image's native ``(H, W)``."""
        if isinstance(images, np.ndarray) and images.ndim == 3:
            images = [images]
        sizes = [tuple(im.shape[:2]) for im in images]
        was_training = self.network.training
        self.network.eval()
        try:
            pixel_values = to_pixel_values(list(images), self.input_size).to(self.device)
            outputs = self.network(pixel_values=pixel_values)
            processed = self._post().post_process_panoptic_segmentation(
                outputs,
                threshold=score_thresh,
                mask_threshold=mask_thresh,
                overlap_mask_area_threshold=overlap_thresh,
                label_ids_to_fuse={int(PanopticClass.BACKGROUND)},
                target_sizes=sizes,
            )
        finally:
            self.network.train(was_training)
        return [_to_result(p, size) for p, size in zip(processed, sizes)]


def _to_result(processed: dict, size: tuple[int, int]) -> PanopticResult:
    seg = processed["segmentation"].cpu().numpy().astype(np.int64)
    semantic = np.zeros(size, dtype=np.uint8)
    instance = np.zeros(size, dtype=np.int32)
    confidence = np.zeros(size, dtype=np.float32)
    instances: list[PanopticInstance] = []
    next_id = 1
    for info in processed["segments_info"]:
        cls = int(info["label_id"])
        mask = seg == int(info["id"])
        if cls == int(PanopticClass.BACKGROUND) or not mask.any():
            continue
        semantic[mask] = cls
        instance[mask] = next_id
        confidence[mask] = float(info["score"])
        instances.append(PanopticInstance(next_id, cls, float(info["score"]), int(mask.sum())))
        next_id += 1
    return PanopticResult(semantic=semantic, instance=instance, instances=tuple(instances), confidence_map=confidence)
