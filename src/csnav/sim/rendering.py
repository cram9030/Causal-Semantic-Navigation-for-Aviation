"""What the camera saw at one stored slice: the ideal label, the image and a segmentation of it. Offline only."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.geometry.camera import Camera
from csnav.scene_graph.slice_pose import SlicePose
from csnav.sim.frames import (
    CameraFrameLabel,
    StreetIndex,
    TileMosaic,
    camera_view,
    render_imagery_frame,
    render_label_frame,
)
from csnav.sim.segmenters import Segmentation, SegmentationSource
from csnav.sim.track_io import StoredSlice


def true_pose(stored: StoredSlice, camera: Camera) -> SlicePose:
    """The camera geometry at the true state, in a slice frame of its own (`SlicePose`)."""
    truth = stored.truth
    return SlicePose.from_prediction(replace(truth.prediction, waypoint=truth.state), camera, truth.attitude, stored.ground_height_m)


@dataclass(frozen=True)
class RenderedSlice:
    """The camera's view of one stored slice from its true state, segmented. ``image`` is ``None`` without tiles."""

    label: CameraFrameLabel
    segmentation: Segmentation
    image: np.ndarray | None


def render_slice(
    stored: StoredSlice, streets: StreetIndex, segmenter: SegmentationSource, camera: Camera, labels: GroundTruthBuilder,
    mosaic: TileMosaic | None = None,
) -> RenderedSlice:  # fmt: skip
    """Render the frame at the true state over ``stored.ground_height_m`` (ellipsoidal meters), and segment it."""
    truth = stored.truth
    view = camera_view(camera, truth.state, truth.attitude, stored.ground_height_m)
    label, image = render_label_frame(labels, streets, view), None
    if mosaic is not None:
        rgb, covered = render_imagery_frame(mosaic, view)
        image = rgb if covered.any() else None
    return RenderedSlice(label, segmenter.segment(label, image), image)
