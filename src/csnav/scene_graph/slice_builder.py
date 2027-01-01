"""One slice's evidence: N1 Predict -> N2 Possible roads -> N3 Features.

Phase 3 plan §6.2-§6.5 and the ``SliceBuilder`` of `INTEGRATION_PLAN.md` §7.
Everything here is deterministic; N4 (the fitted identity mechanisms) and N5
(the posterior) consume what it returns.

**N2 is a lookup** (core decision 3). The camera footprint ``F`` of x̂_t is
dilated by the tube radius, ``F⁺ = F ⊕ B(r_tube)``, because the true state
may be anywhere in the tube and so may see roads up to ``r_tube`` outside
``F``. ``F⁺`` is then intersected with the *pinned* manifest
(`LandmarkManifest.query` / `query_intersections`). Nothing on this path
reads CSJ Streets or the simulator.

The tube radius is never a constant here (core decision 4). N1's prior is
built from the CONOPS radius for the trajectory being flown; the manifest
records the radius it was built at; N2 dilates by that radius and refuses a
manifest built at a different one, since its candidate set would not cover
``F⁺``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from shapely.geometry import Polygon

from csnav.geometry.camera import Attitude, Camera
from csnav.data.street_topology import StreetRules
from csnav.geometry.discs import disc_covered_shares
from csnav.geometry.vertical import EllipsoidalGround
from csnav.scene_graph.expected import (
    ExpectedFeatures,
    ExpectedIntersection,
    ExpectedRoad,
)
from csnav.scene_graph.metric import MetricObservation, to_metric
from csnav.scene_graph.predict import Prediction, predict
from csnav.scene_graph.slice_pose import SlicePose
from csnav.segmentation.features import (
    DEFAULT_FEATURE_CONFIG,
    FeatureConfig,
    extract_frame_features,
)
from csnav.trajectory.config import ConopsConfig
from csnav.trajectory.manifest import LandmarkManifest, ManifestBundle
from csnav.trajectory.trajectory import Trajectory
from csnav.trajectory.waypoints import Waypoint

#: Relative tolerance when checking the manifest's tube radius against N1's.
_RADIUS_RTOL = 1e-6


@dataclass(frozen=True)
class Candidates:
    """N2's output for one slice: candidate landmarks with their expected features.

    ``footprint_enu`` is ``F`` and ``dilated_footprint_enu`` ``F⁺`` in the
    slice frame (meters); ``dilated_footprint_wgs84`` is ``F⁺`` as queried
    against the manifest (``(lon, lat)`` degrees). ``tube_radius_m`` is the
    dilation (meters); ``window_id`` the manifest window used.
    """

    pose: SlicePose
    window_id: str
    tube_radius_m: float
    footprint_enu: Polygon
    dilated_footprint_enu: Polygon
    dilated_footprint_wgs84: Polygon
    roads: tuple[ExpectedRoad, ...]
    intersections: tuple[ExpectedIntersection, ...]

    def road(self, segment_id: str) -> ExpectedRoad:
        """The candidate road with ``segment_id``; ``KeyError`` if it is not a candidate."""
        for r in self.roads:
            if r.segment_id == segment_id:
                return r
        raise KeyError(segment_id)


@dataclass(frozen=True)
class SliceEvidence:
    """Everything N4 and N5 receive from one slice: x̂_t, the candidates and the observation."""

    prediction: Prediction
    pose: SlicePose
    candidates: Candidates
    observation: MetricObservation


class SliceBuilder:
    """Runs N1, N2 and N3 for one slice (plan §6.2-§6.4).

    ``conops`` supplies the camera, the tube radius per trajectory and the
    vertical containment; ``ground`` the WGS84 ellipsoidal ground heights
    (wrap 3DEP's NAVD88 in `csnav.geometry.vertical.OrthometricGround`);
    ``feature_config`` the Stage A settings (``params.yaml``
    ``causal_model.features``); ``street_rules`` the junction settings the
    manifest was built with (``params.yaml`` ``ground_truth``).
    """

    def __init__(
        self,
        conops: ConopsConfig,
        ground: EllipsoidalGround,
        feature_config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
        street_rules: StreetRules = StreetRules(),
    ) -> None:
        if conops.camera is None or not conops.camera.has_pixels:
            raise ValueError("SliceBuilder needs a conops camera with image_width_px/image_height_px")
        if conops.vertical_containment is None:
            raise ValueError("SliceBuilder needs conops vertical_containment_m for N1's prior")
        self.conops = conops
        self.ground = ground
        self.feature_config = feature_config
        self.street_rules = street_rules

    @property
    def camera(self) -> Camera:
        """The scenario's camera."""
        return self.conops.camera

    def predict(self, previous: Waypoint, trajectory: Trajectory, dt_s: float) -> Prediction:
        """N1: x̂_t, ``dt_s`` seconds after the estimate ``previous`` (WGS84), flying as ``trajectory`` plans."""
        return predict(
            trajectory,
            previous,
            dt_s,
            tube_radius_m=self.conops.radius_for(trajectory),
            vertical_containment_m=self.conops.vertical_containment,
        )

    def pose(self, prediction: Prediction, attitude: Attitude, trajectory: Trajectory | None = None) -> SlicePose:
        """The slice pose of ``prediction`` at the known ``attitude`` (`SlicePose.from_prediction`)."""
        frame = None if trajectory is None else trajectory.local_frame
        return SlicePose.from_prediction(prediction, self.camera, attitude, self.ground, frame)

    @staticmethod
    def manifest_for(bundle: ManifestBundle, prediction: Prediction) -> LandmarkManifest:
        """The pinned window manifest whose arc-length range holds ``prediction.arc_length_m``."""
        manifests = bundle.for_trajectory(prediction.trajectory_id)
        for manifest in manifests:
            if manifest.window.contains_distance(prediction.arc_length_m):
                return manifest
        raise KeyError(f"no pinned manifest covers {prediction.trajectory_id} at s = {prediction.arc_length_m:.1f} m")

    def lookup_candidates(self, pose: SlicePose, manifest: LandmarkManifest) -> Candidates:
        """N2: candidates of ``manifest`` meeting ``F⁺ = F ⊕ B(r_tube)`` (plan §6.3), with expected features.

        ``r_tube`` is the radius ``manifest`` was built at, which must equal
        the radius behind N1's prior (``ValueError`` otherwise).
        """
        radius = float(manifest.tube_radius)
        if not math.isclose(radius, pose.tube_radius_m, rel_tol=_RADIUS_RTOL):
            raise ValueError(
                f"manifest {manifest.window_id} was built at r_tube = {radius} m but N1's prior uses "
                f"{pose.tube_radius_m:.6g} m: rebuild the manifest at the swept radius"
            )
        footprint = pose.footprint_enu()
        dilated = footprint.buffer(radius)
        dilated_wgs84 = pose.to_wgs84_polygon(dilated)
        roads = tuple(ExpectedFeatures.for_road(r, pose) for r in manifest.query(dilated_wgs84))
        junctions = [ExpectedFeatures.for_intersection(j, pose) for j in manifest.query_intersections(dilated_wgs84)]
        # A junction is derived from its window's rows, so they give the radius the manifest builder saw.
        rules, width = self.street_rules, {r.segment_id: r.width for r in manifest.candidate_roads}
        radii = [rules.junction_radius_m(width.get(i) or rules.default_width_m for i in j.segment_ids) for j in junctions]
        covered = disc_covered_shares([j.position_enu for j in junctions], radii)
        return Candidates(
            pose=pose,
            window_id=manifest.window_id,
            tube_radius_m=radius,
            footprint_enu=footprint,
            dilated_footprint_enu=dilated,
            dilated_footprint_wgs84=dilated_wgs84,
            roads=roads,
            intersections=tuple(replace(j, radius_m=r, covered_share=share) for j, r, share in zip(junctions, radii, covered, strict=True)),
        )

    def observe(self, panoptic: Any, pose: SlicePose) -> MetricObservation:
        """N3: Stage A on a camera-frame panoptic mask, then Stage B through ``pose``.

        ``panoptic`` has ``semantic`` and ``instance`` arrays (camera pixels)
        and optionally ``scores`` (instance id -> confidence): a Mask2Former
        `PanopticResult`, or any segmentation source with that shape.
        """
        pixels = extract_frame_features(
            panoptic.semantic, panoptic.instance, getattr(panoptic, "scores", None), self.feature_config
        )
        return to_metric(pixels, pose)

    def build(
        self, prediction: Prediction, attitude: Attitude, manifest: LandmarkManifest, panoptic: Any,
        trajectory: Trajectory | None = None,
    ) -> SliceEvidence:  # fmt: skip
        """N2 and N3 for an existing N1 ``prediction``: the evidence N4 and N5 receive."""
        pose = self.pose(prediction, attitude, trajectory)
        return SliceEvidence(prediction, pose, self.lookup_candidates(pose, manifest), self.observe(panoptic, pose))
