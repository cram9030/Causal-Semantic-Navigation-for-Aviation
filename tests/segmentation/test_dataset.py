"""Label -> Mask2Former target conversion, augmentation alignment, lazy dataset."""

from __future__ import annotations

import numpy as np

from csnav.segmentation.config import load_params
from csnav.segmentation.dataset import TileDataset, augment, collate, iter_eval_samples, label_to_targets
from csnav.segmentation.splits import iter_tile_records

from .conftest import tile_arrays


def test_label_to_targets_hand_checked():
    semantic, instance, _ = tile_arrays(0, 0, 16)  # (0+0)%3==0 -> has an intersection
    masks, classes = label_to_targets(semantic, instance)
    assert classes.tolist() == [0, 1, 2]
    assert masks.shape == (3, 16, 16)
    assert np.array_equal(masks[0], semantic == 0)
    assert np.array_equal(masks[1], instance == 1)
    assert np.array_equal(masks[2], instance == 2)
    # Masks partition the tile.
    assert (masks.sum(axis=0) == 1).all()


def test_label_to_targets_empty_and_all_background():
    masks, classes = label_to_targets(np.zeros((4, 4), np.uint32), np.zeros((4, 4), np.uint32))
    assert classes.tolist() == [0] and masks.shape == (1, 4, 4)


def test_augment_keeps_image_and_labels_aligned():
    """Encode the label into the image; after any augmentation the encoding must still agree."""
    semantic, instance, _ = tile_arrays(0, 0, 16)
    semantic = semantic.copy()
    semantic[0, :3] = 1  # break symmetry so rotations/flips are distinguishable
    instance = instance.copy()
    instance[0, :3] = 1
    image = np.stack([semantic * 100, instance * 100, np.zeros_like(semantic)], axis=-1).astype(np.uint8)
    for seed in range(16):
        img, sem, inst = augment(image, semantic, instance, np.random.default_rng(seed))
        # Photometric jitter changes values but not which pixels are bright.
        assert np.array_equal(img[..., 0] > 50, sem > 0)
        assert img.shape == image.shape and sem.shape == semantic.shape and inst.shape == instance.shape


def test_tile_dataset_items_and_balance(synthetic_project):
    params = load_params(synthetic_project)
    records = [r for r in iter_tile_records(params, pixel_stats=False) if r.role == "train"]
    ds = TileDataset(records, params.vintages, input_size=64, augment=True)
    item = ds[0]
    assert item["pixel_values"].shape == (3, 64, 64)
    assert item["mask_labels"].shape[1:] == (64, 64)
    assert item["mask_labels"].shape[0] == item["class_labels"].shape[0]
    batch = collate([ds[0], ds[1]])
    assert batch["pixel_values"].shape == (2, 3, 64, 64) and len(batch["mask_labels"]) == 2
    weights = ds.balanced_weights()
    per_vintage = {}
    for r, w in zip(records, weights.tolist()):
        per_vintage[r.vintage] = per_vintage.get(r.vintage, 0) + w
    assert all(abs(v - 1.0) < 1e-9 for v in per_vintage.values())


def test_iter_eval_samples_is_lazy(synthetic_project):
    params = load_params(synthetic_project)
    consumed = []

    def records():
        for r in iter_tile_records(params, pixel_stats=False):
            consumed.append(r.key)
            yield r

    it = iter_eval_samples(records(), params.vintages)
    first = next(it)
    assert len(consumed) == 1 and first.image.shape == (32, 32, 3)
