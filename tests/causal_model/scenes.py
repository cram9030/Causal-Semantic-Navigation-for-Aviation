"""Simulated slices with known truth, and roads broken up by occlusion (test side only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from shapely.geometry import LineString, Point

from csnav.geometry.camera import Attitude
from csnav.scene_graph.slice_builder import SliceBuilder, SliceEvidence
from csnav.scene_graph.slice_pose import SlicePose
from csnav.segmentation.features import ROAD
from csnav.trajectory.config import ConopsConfig
from tests.scene_graph.conftest import (
    CAM,
    GROUND_M,
    SIGMA_V_M,
    TUBE_M,
    FlatGround,
    prediction,
    render,
    waypoint,
)


@dataclass(frozen=True)
class Scene:
    """``delta``: true minus predicted position (m). ``rows``: true meters of each CSJ row under each road detection."""

    evidence: SliceEvidence
    delta: np.ndarray
    street: dict[int, set[str]]
    rows: dict[int, dict[str, float]]
    broken: set[str]

    def ids_right(self, detection: int, answer: tuple[str, ...]) -> bool:
        """Every row the detection covers for 12 m or more is named, and none it does not touch."""
        truth = self.rows[detection]
        return {k for k, m in truth.items() if m >= 12.0} <= set(answer) <= {k for k, m in truth.items() if m >= 1.0}


def make_scene(streets, manifest, rng, *, error_sigma_m: float = 24.5, broken_share: float = 0.0, crowns: int = 5) -> Scene:
    """One slice over the grid. ``broken_share`` of the roads lose ``crowns`` round tree crowns; the
    pieces left become separate detections."""
    at = rng.uniform(-50, 50, 2)
    error = rng.normal(0, error_sigma_m, 2)
    error *= min(1.0, 0.97 * TUBE_M / max(float(np.hypot(*error)), 1e-9))
    truth, hat = waypoint(*at, 260.0 + rng.normal(0, 0.7 * SIGMA_V_M)), waypoint(*(at + error), 260.0)
    attitude = Attitude(0.0, 0.0, 20.0)
    label = render(truth, attitude, streets)
    source = {s.instance_id: s for s in label.segments if not s.intersection_segment_ids}
    owner = {i: i for i in source}
    broken = rng.permutation(sorted(source))[: round(broken_share * len(source))]
    rr, cc = np.indices(label.instance.shape)
    for i in broken:
        r, c = np.nonzero(label.instance == i)
        if not len(r):
            continue
        for _ in range(crowns):
            q = rng.integers(len(r))
            crown = ((rr - r[q]) ** 2 + (cc - c[q]) ** 2 < 28**2) & (label.instance == i)
            label.instance[crown] = label.semantic[crown] = 0
        blobs, count = ndimage.label(label.instance == i)
        for k in range(2, count + 1):
            new = int(label.instance.max()) + 1
            label.instance[blobs == k], owner[new] = new, i
    conops = ConopsConfig(tube_radius=TUBE_M, window_length=1000.0, camera=CAM, vertical_containment=SIGMA_V_M * 1.96)
    evidence = SliceBuilder(conops, FlatGround(GROUND_M)).build(prediction(hat), attitude, manifest, label)
    pose = SlicePose.from_prediction(prediction(truth), CAM, attitude, GROUND_M)
    lines = {str(s.object_id): LineString(pose.from_wgs84(np.array(s.parts[0]))) for s in streets}
    pixels = {r.instance_id: r for r in evidence.observation.pixels.roads}
    rows, street = {}, {}
    for r in evidence.observation.roads:
        ids = source[owner[r.instance_id]].segment_ids
        street[r.instance_id], rows[r.instance_id] = set(ids), {}
        if r.has_centerline:
            track = LineString(pose.project(pixels[r.instance_id].polyline_px))
            for k in ids:
                a, b = sorted(track.project(Point(p)) for p in lines[k].coords)
                rows[r.instance_id][k] = b - a
    names = {k for i in broken for k in source[int(i)].segment_ids}
    assert (label.semantic[label.instance == 0] != ROAD).all()
    return Scene(evidence, -error, street, rows, names)
