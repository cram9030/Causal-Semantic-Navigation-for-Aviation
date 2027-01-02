"""Expected features of each candidate landmark, seen from the predicted state.

Phase 3 plan §6.5. For every candidate N2 returns, these are the quantities an
observed detection is compared with in N4:

* **Road k**: width ``W_k`` (the manifest's width in meters, CSJ ``FOCWIDTH``
  converted from feet when the manifest was built); the offset
  ``o_k(x̂_t)``, unit normal ``n_k`` and bearing ``β_k`` at the foot of the
  perpendicular from nadir(x̂_t), with exactly the definitions N3 Stage B uses
  (`csnav.geometry.polyline.line_foot`); and the prior part of the offset's
  gating spread, ``sqrt(n_kᵀ Σ̂_EN n_k)``. N4 adds its fitted ``σ_o²``.
* **Intersection j**: position ``q_j`` and leg count ``L_j``, the number of
  manifest segments meeting there. A segment that runs straight through a
  junction is counted once, so this is a lower bound where CSJ does not split
  its rows at the junction.

Everything comes from the pinned manifest (core decision 3): no street
lookup, no truth. **Frames**: the manifest stores WGS84; the outputs are in
the slice frame of `csnav.scene_graph.slice_pose` (meters, nadir(x̂_t) at the
origin).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from csnav.data.street_topology import merge_key
from csnav.geometry.polyline import aligned_offset, line_foot
from csnav.scene_graph.slice_pose import SlicePose
from csnav.trajectory.manifest import ManifestIntersection, ManifestLandmark


@dataclass(frozen=True)
class ExpectedRoad:
    """Candidate road ``k`` seen from x̂_t, slice frame.

    ``parts_enu`` is the manifest centerline (one ``(M, 2)`` array per part,
    meters). ``width_m`` is ``W_k``, nan when the manifest has no width.
    ``foot_enu``, ``normal_enu`` (``n_k``), ``bearing_deg`` (``β_k``,
    ``[0, 180)``), ``offset_m`` (``o_k(x̂_t)``), ``distance_m`` and
    ``foot_extended`` follow `csnav.geometry.polyline.LineFoot`.
    ``offset_sigma_m`` is ``sqrt(n_kᵀ Σ̂_EN n_k)``, the prior's spread along the
    normal (meters).
    """

    landmark: ManifestLandmark
    parts_enu: tuple[np.ndarray, ...]
    width_m: float
    foot_enu: np.ndarray
    normal_enu: np.ndarray
    bearing_deg: float
    offset_m: float
    offset_sigma_m: float
    distance_m: float
    foot_extended: bool

    @property
    def segment_id(self) -> str:
        """The manifest segment id."""
        return self.landmark.segment_id

    @property
    def street(self) -> str:
        """The street this row is part of: its CSJ ``STREETMASTERID``, else its name, else the row alone."""
        key = merge_key(self.landmark.attributes)
        return str(key[0]) if key is not None else self.landmark.name or f"row {self.segment_id}"

    def offset_along(self, reference_normal_enu: np.ndarray) -> float:
        """``offset_m`` with its sign taken along ``reference_normal_enu``, meters."""
        return aligned_offset(self.offset_m, self.normal_enu, reference_normal_enu)

    def offset_from(self, nadir_enu: np.ndarray) -> float:
        """``o_k(x)`` for another nadir point (slice frame, meters), signed along this candidate's ``n_k``.

        N5 needs the offset at candidate states other than x̂_t; on a curved
        road the foot moves, so it is recomputed rather than shifted.
        """
        foot = line_foot(self.parts_enu, nadir_enu)
        if foot is None:
            return math.nan
        return aligned_offset(foot.offset_m, foot.normal_enu, self.normal_enu)


@dataclass(frozen=True)
class ExpectedIntersection:
    """Candidate intersection ``j`` seen from x̂_t, slice frame.

    ``position_enu`` is ``q_j`` (meters), ``legs`` is ``L_j``, ``distance_m``
    the distance from nadir(x̂_t). `SliceBuilder.lookup_candidates` fills in
    ``radius_m``, the disc's radius, and ``covered_share``, the share of the
    disc under other candidates' discs on the map (0 unless several streets
    cross within a few meters).
    """

    junction: ManifestIntersection
    position_enu: np.ndarray
    legs: int
    distance_m: float
    radius_m: float = math.nan
    covered_share: float = 0.0

    @property
    def segment_ids(self) -> tuple[str, ...]:
        """The manifest segment ids meeting here."""
        return self.junction.segment_ids


class ExpectedFeatures:
    """Builds the expected features of a candidate from x̂_t (the UML's ``ExpectedFeatures``)."""

    @staticmethod
    def for_road(landmark: ManifestLandmark, pose: SlicePose) -> ExpectedRoad:
        """`ExpectedRoad` for one manifest road. ``ValueError`` if its geometry has no length."""
        parts = tuple(pose.from_wgs84(np.asarray(part, dtype=float)) for part in landmark.parts)
        foot = line_foot(parts, pose.nadir_enu)
        if foot is None:
            raise ValueError(f"manifest road {landmark.segment_id} has no length")
        n = foot.normal_enu
        return ExpectedRoad(
            landmark=landmark,
            parts_enu=parts,
            width_m=math.nan if landmark.width is None else float(landmark.width),
            foot_enu=foot.point_enu,
            normal_enu=n,
            bearing_deg=foot.bearing_deg,
            offset_m=foot.offset_m,
            offset_sigma_m=float(math.sqrt(max(float(n @ pose.covariance_en @ n), 0.0))),
            distance_m=foot.distance_m,
            foot_extended=foot.extended,
        )

    @staticmethod
    def for_intersection(junction: ManifestIntersection, pose: SlicePose) -> ExpectedIntersection:
        """`ExpectedIntersection` for one manifest junction.

        ``L_j`` is the manifest's geometric leg count. ``ValueError`` for a
        manifest built before legs were recorded: rebuild it.
        """
        if junction.legs is None:
            raise ValueError(f"manifest junction {junction.segment_ids} has no leg count; rebuild the manifest")
        q = pose.from_wgs84(np.array([[junction.lon, junction.lat]]))[0]
        return ExpectedIntersection(
            junction=junction,
            position_enu=q,
            legs=junction.legs,
            distance_m=float(np.linalg.norm(q - pose.nadir_enu)),
        )

    @classmethod
    def for_candidate(
        cls, candidate: ManifestLandmark | ManifestIntersection, pose: SlicePose
    ) -> ExpectedRoad | ExpectedIntersection:
        """Either of the above, by the candidate's type."""
        if isinstance(candidate, ManifestLandmark):
            return cls.for_road(candidate, pose)
        if isinstance(candidate, ManifestIntersection):
            return cls.for_intersection(candidate, pose)
        raise TypeError(f"not a manifest candidate: {type(candidate).__name__}")
