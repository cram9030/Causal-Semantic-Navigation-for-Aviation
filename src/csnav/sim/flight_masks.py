"""The trained network's masks for the frames of a simulated flight, and their files.

`csnav.sim.flight_prediction` makes them; `solve_slices` reads them, so changing
the causal model never runs the network again. No torch here.

Frame: masks are in camera pixels, as `csnav.sim.frames` renders them.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

from csnav.sim.frames import CameraView
from csnav.sim.track_io import StoredSlice, read_tracks


@dataclass(frozen=True)
class SliceSelection:
    """Which slices of a tracks file to use: every ``every_n_slices``-th one of ``tracks``, at most ``max_slices``."""

    tracks: tuple[int, ...]
    every_n_slices: int
    max_slices: int

    def __post_init__(self) -> None:
        if not self.tracks or self.every_n_slices < 1 or self.max_slices < 1:
            raise ValueError(f"need at least one track, every_n_slices >= 1 and max_slices >= 1, got {self}")

    @classmethod
    def from_params(cls, block: Mapping[str, Any]) -> SliceSelection:
        """From a ``params.yaml`` block that selects slices; its other keys are ignored."""
        return cls(tuple(block["tracks"]), block["every_n_slices"], block["max_slices"])

    def read(self, tracks: str | Path) -> Iterator[StoredSlice]:
        """The selected slices, streamed from a tracks file in file order. Reading stops at the last one."""
        wanted = (s for s in read_tracks(tracks) if s.track in self.tracks and s.truth.index % self.every_n_slices == 0)
        return islice(wanted, self.max_slices)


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
            scores = dict(zip(raw["score_ids"].tolist(), raw["scores"].tolist(), strict=True))
            covered, trained = raw["shares"].tolist()
            return cls(raw["semantic"], raw["instance"], scores, covered, trained)
