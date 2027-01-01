"""Roads broken up on purpose, so tests can check partial detections against a known answer (test side only)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from csnav.sim.frames import CameraFrameLabel
from csnav.sim.segmenters import CLASS_IDS, Segmentation, SegmentationSource


class OccludedSource:
    """``inner``'s segmentation with tree crowns over some roads.

    Each road instance is hit with probability ``broken_share``; it then loses
    ``crowns`` discs of ``crown_radius_px`` pixels centred on its own surface.
    Its separated remains get their own instance ids and keep its true identity.
    """

    def __init__(self, inner: SegmentationSource, broken_share: float, crowns: int, crown_radius_px: float, seed: int = 0) -> None:
        if not 0.0 <= broken_share <= 1.0 or crowns < 0 or crown_radius_px <= 0:
            raise ValueError("need 0 <= broken_share <= 1, crowns >= 0 and crown_radius_px > 0")
        self.inner, self.broken_share, self.crowns, self.crown_radius_px = inner, broken_share, crowns, crown_radius_px
        self.name = f"{inner.name}+occlusion"
        self._rng = np.random.default_rng(seed)

    def segment(self, label: CameraFrameLabel, image: np.ndarray | None = None) -> Segmentation:
        seg, rng = self.inner.segment(label, image), self._rng
        semantic, instance = seg.semantic.copy(), seg.instance.copy()
        scores, truth = dict(seg.scores), dict(seg.true_instance)
        next_id = int(instance.max()) + 1
        rr, cc = np.indices(instance.shape)
        for i in sorted(set(np.unique(instance[semantic == CLASS_IDS["road"]]).tolist()) - {0}):
            if rng.random() >= self.broken_share:
                continue
            rows, cols = np.nonzero(instance == i)
            for q in rng.integers(len(rows), size=self.crowns):
                crown = (rr - rows[q]) ** 2 + (cc - cols[q]) ** 2 < self.crown_radius_px**2
                hidden = crown & (instance == i)
                semantic[hidden] = instance[hidden] = 0
            blobs, count = ndimage.label(instance == i)
            for k in range(2, count + 1):
                instance[blobs == k] = next_id
                scores[next_id], truth[next_id] = scores[i], truth[i]
                next_id += 1
            if not count:
                del scores[i], truth[i]
        return Segmentation(semantic, instance, scores, truth, self.name)
