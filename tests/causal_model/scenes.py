"""Simulated slices with known truth, and roads broken up by occlusion (test side only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from csnav.geometry.camera import Attitude
from csnav.geometry.centerline_match import rows_under
from csnav.scene_graph.slice_builder import SliceBuilder, SliceEvidence
from csnav.scene_graph.slice_pose import SlicePose
from csnav.sim.segmenters import OracleSource
from csnav.sim.slice_scoring import rows_right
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
from tests.sim.occluded import OccludedSource


@dataclass(frozen=True)
class Scene:
    """``delta``: true minus predicted position (m). ``rows``: true meters of each CSJ row under each road detection."""

    evidence: SliceEvidence
    delta: np.ndarray
    street: dict[int, set[str]]
    rows: dict[int, dict[str, float]]

    def ids_right(self, detection: int, answer: tuple[str, ...]) -> bool:
        return rows_right(answer, self.rows[detection])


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
    seg = OccludedSource(OracleSource(), broken_share, crowns, 28.0, int(rng.integers(1 << 31))).segment(label)
    conops = ConopsConfig(tube_radius=TUBE_M, window_length=1000.0, camera=CAM, vertical_containment=SIGMA_V_M * 1.96)
    evidence = SliceBuilder(conops, FlatGround(GROUND_M)).build(prediction(hat), attitude, manifest, seg)
    pose = SlicePose.from_prediction(prediction(truth), CAM, attitude, GROUND_M)
    lines = {str(s.object_id): pose.from_wgs84(np.array(s.parts[0])) for s in streets}
    pixels = {r.instance_id: r for r in evidence.observation.pixels.roads}
    rows, street = {}, {}
    for r in evidence.observation.roads:
        ids = source[seg.true_instance[r.instance_id]].segment_ids
        track = pose.project(pixels[r.instance_id].polyline_px) if r.has_centerline else None
        street[r.instance_id] = set(ids)
        rows[r.instance_id] = {} if track is None else rows_under(track, {k: [lines[k]] for k in ids})
    return Scene(evidence, -error, street, rows)
