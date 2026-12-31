"""The trained network's masks for the frames of a simulated flight, and their files.

`csnav.sim.flight_prediction` makes them; `solve_slices` reads them, so changing
the causal model never runs the network again. No torch here.

Frame: masks are in camera pixels, as `csnav.sim.frames` renders them.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from csnav.data.ground_truth.labels import PanopticClass
from csnav.segmentation.features import containing_instances, match_instances
from csnav.sim.frames import CameraFrameLabel, CameraView
from csnav.sim.segmenters import Segmentation
from csnav.sim.track_io import StoredSlice, read_tracks


def selected_slices(tracks: str | Path, settings: Mapping[str, Any]) -> Iterator[StoredSlice]:
    """The slices ``causal_model.solve_slices`` selects, streamed from a tracks file in file order.

    Uses ``tracks``, ``every_n_slices`` and ``max_slices`` of ``settings``;
    reading stops at the last one.
    """
    wanted, every = {int(t) for t in settings.get("tracks", [0])}, max(1, int(settings.get("every_n_slices", 1)))
    left = int(settings.get("max_slices", 60))
    if left < 1:
        return
    for stored in read_tracks(tracks):
        if stored.track in wanted and stored.truth.index % every == 0:
            yield stored
            left -= 1
            if not left:
                return


def _taken_from(view: CameraView) -> np.ndarray:
    """What identifies a frame: position (degrees, m), attitude (degrees), ground (m), image size (px)."""
    s, a = view.state, view.attitude
    return np.array([s.lat, s.lon, s.height, a.roll_deg, a.pitch_deg, a.yaw_deg, view.ground_up, *view.shape], dtype=float)


@dataclass(frozen=True)
class FrameMasks:
    """One frame's prediction in camera pixels, ``(rows, cols)``.

    ``semantic`` holds class ids, ``instance`` instance ids (0 = none),
    ``scores`` each instance's confidence. ``covered_share`` is the share of
    the frame that had imagery; ``trained_share`` the share of the ground in
    it that lies in the network's training blocks (seen in other years).
    """

    semantic: np.ndarray
    instance: np.ndarray
    scores: dict[int, float]
    covered_share: float
    trained_share: float

    @staticmethod
    def path(directory: str | Path, stored: StoredSlice) -> Path:
        """The file of one slice."""
        return Path(directory) / f"track_{stored.track:03d}" / f"slice_{stored.truth.index:04d}.npz"

    def save(self, path: Path, view: CameraView) -> None:
        """Write a compressed ``.npz``, with the ``view`` it was taken from."""
        path.parent.mkdir(parents=True, exist_ok=True)
        ids = sorted(self.scores)
        np.savez_compressed(path, semantic=self.semantic.astype(np.uint8), instance=self.instance.astype(np.uint16),
                            score_ids=np.array(ids, dtype=np.int64),
                            scores=np.array([self.scores[i] for i in ids], dtype=np.float32),
                            shares=np.array([self.covered_share, self.trained_share]), view=_taken_from(view))  # fmt: skip

    @classmethod
    def load(cls, path: Path, view: CameraView) -> FrameMasks:
        """Read `save`'s file back. Raises if it is missing or was made for another ``view``."""
        if not path.is_file():
            raise FileNotFoundError(f"no predicted masks at {path}: run `uv run dvc repro predict_flight_masks`")
        with np.load(path) as raw:
            taken = _taken_from(view)
            if raw["view"].shape != taken.shape or not np.allclose(raw["view"], taken, rtol=0.0, atol=1e-7):
                raise ValueError(f"{path} was made for another flight or camera: run `uv run dvc repro predict_flight_masks`")
            scores = dict(zip(raw["score_ids"].tolist(), raw["scores"].tolist()))
            covered, trained = raw["shares"].tolist()
            return cls(raw["semantic"], raw["instance"], scores, covered, trained)


@dataclass
class SavedMasks:
    """The network's saved masks of one slice, as a `csnav.sim.segmenters.SegmentationSource`.

    A predicted road's true identity is the instance it matches
    (`match_instances` at ``iou_thresh``), else the true road that holds at
    least ``piece_min_inside`` of its pixels (a piece of a partly covered
    road), else 0: a false positive.
    """

    masks: FrameMasks
    iou_thresh: float = 0.5
    piece_min_inside: float | None = 0.5
    name: str = "mask2former"

    def segment(self, label: CameraFrameLabel, image: np.ndarray | None = None) -> Segmentation:
        """The saved masks, with each instance's identity in ``label``."""
        semantic, instance = self.masks.semantic.astype(np.uint32), self.masks.instance.astype(np.uint32)
        truth = dict.fromkeys(self.masks.scores, 0)
        if self.piece_min_inside is not None:
            road = int(PanopticClass.ROAD)
            true_roads = {s.instance_id for s in label.segments if s.class_id == road}
            roads = set(np.unique(instance[semantic == road]).tolist())
            inside = containing_instances(label.instance, instance, self.piece_min_inside)
            truth.update({p: g for p, (g, _) in inside.items() if p in roads and g in true_roads})
        truth.update({p: g for p, (g, _) in match_instances(label.instance, instance, max(self.iou_thresh, 0.5)).items()})
        return Segmentation(semantic, instance, dict(self.masks.scores), truth, self.name)
