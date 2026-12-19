"""The camera geometry of one slice at the predicted state x̂_t.

Phase 3 plan §6.1-§6.4. N2 (the footprint lookup), N3 Stage B (pixels to
meters) and the expected candidate features all look through the same
predicted state, so they share one `SlicePose`.

**The slice frame.** Every metric quantity of a slice is in a `LocalFrame`
anchored on the ground directly below x̂_t (origin height 0, so ENU ``up`` is
height above the WGS84 ellipsoid there). The aircraft sits at
``(0, 0, h)`` and nadir(x̂_t) is the origin. Anchoring at the slice rather than
at the trajectory's first waypoint keeps the tangent plane's tilt and
meridian convergence out of the camera geometry: a few kilometers from the
trajectory anchor they would move projected points by tens of centimeters. It
is also the frame `csnav.sim.frames.camera_view` renders in, so the same
pixels projected through the true state land where they were drawn. Results
leave the slice in WGS84 (`to_wgs84`).

**Ground.** The ground under the frame is one flat plane at the WGS84
ellipsoidal height of the ground below x̂_t, as in `csnav.geometry.camera`.
Heights come from an `csnav.geometry.vertical.EllipsoidalGround`, never NAVD88.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from csnav.geometry.camera import Attitude, Camera
from csnav.geometry.frame_change import horizontal_rotation
from csnav.geometry.local_frame import LocalFrame
from csnav.geometry.shapes import to_wgs84
from csnav.geometry.vertical import EllipsoidalGround
from csnav.scene_graph.predict import CHI2_2_95_SQRT, Prediction


@dataclass(frozen=True)
class SlicePose:
    """x̂_t, its attitude and the ground under it, in the slice frame (module docstring).

    ``prediction`` is N1's output; ``attitude`` the known attitude ``a_t``
    (degrees); ``ground_height_m`` the ground's height above the WGS84
    ellipsoid below x̂_t (meters); ``frame`` the slice frame; ``covariance_enu``
    N1's 3x3 prior covariance (m^2) carried into the slice frame.
    """

    prediction: Prediction
    camera: Camera
    attitude: Attitude
    ground_height_m: float
    frame: LocalFrame
    covariance_enu: np.ndarray

    @classmethod
    def from_prediction(
        cls,
        prediction: Prediction,
        camera: Camera,
        attitude: Attitude,
        ground: EllipsoidalGround | float,
        trajectory_frame: LocalFrame | None = None,
    ) -> SlicePose:
        """The pose for ``prediction``, looking through ``camera`` at ``attitude``.

        ``ground`` is an `EllipsoidalGround` (evaluated below x̂_t) or the
        ground's ellipsoidal height in meters. ``trajectory_frame`` is the
        frame ``prediction.covariance_enu`` is expressed in
        (``Trajectory.local_frame``); it may be omitted only when that
        covariance is horizontally isotropic, which N1's always is, because
        such a covariance is the same in every rotated frame.

        Raises ``ValueError`` if the camera has no pixel size, the ground is
        unknown below x̂_t, or x̂_t is not above it.
        """
        if not camera.has_pixels:
            raise ValueError("Stage B needs a camera with image_width_px/image_height_px")
        wp = prediction.waypoint
        if isinstance(ground, EllipsoidalGround):
            height = ground.ellipsoidal_height_m(wp.lon, wp.lat)
            if height is None:
                raise ValueError(f"no ground height below x_hat at ({wp.lat:.6f}, {wp.lon:.6f})")
        else:
            height = float(ground)
        if wp.height <= height:
            raise ValueError(f"x_hat ({wp.height:.1f} m) is not above the ground ({height:.1f} m, WGS84 ellipsoidal)")
        frame = LocalFrame(origin_lat=wp.lat, origin_lon=wp.lon, origin_height=0.0)
        cov = np.array(prediction.covariance_enu, dtype=float)
        if trajectory_frame is not None:
            rot = np.eye(3)
            rot[:2, :2] = horizontal_rotation(trajectory_frame, frame, wp.lat, wp.lon, wp.height)
            cov = rot @ cov @ rot.T
        elif not (np.isclose(cov[0, 0], cov[1, 1]) and np.isclose(cov[0, 1], 0.0) and np.allclose(cov[:2, 2], 0.0)):
            raise ValueError("an anisotropic prior covariance needs its trajectory_frame to be rotated correctly")
        return cls(prediction, camera, attitude, float(height), frame, cov)

    @property
    def position_enu(self) -> tuple[float, float, float]:
        """x̂_t in the slice frame: ``(0, 0, h)`` meters, ``h`` above the WGS84 ellipsoid."""
        return (0.0, 0.0, float(self.prediction.waypoint.height))

    @property
    def nadir_enu(self) -> np.ndarray:
        """nadir(x̂_t) in the slice frame, ``(east, north)`` meters: the origin."""
        return np.zeros(2)

    @property
    def agl_m(self) -> float:
        """Height of x̂_t above the ground plane, meters."""
        return float(self.prediction.waypoint.height) - self.ground_height_m

    @property
    def covariance_en(self) -> np.ndarray:
        """The horizontal 2x2 block of the prior covariance, slice frame (m^2)."""
        return self.covariance_enu[:2, :2]

    @property
    def tube_radius_m(self) -> float:
        """The 95 % lateral containment radius N1's prior was built from (meters): ``sigma_lat * 2.448``."""
        return float(self.prediction.sigma_lat_m) * CHI2_2_95_SQRT

    @property
    def gsd_nadir_m(self) -> float:
        """Ground sample distance at the principal point, meters/pixel (``h_AGL / sqrt(f_x f_y)`` for a nadir camera)."""
        _, _, cx, cy = self.camera.intrinsics()
        return float(self.camera.gsd_at(np.array([cx]), np.array([cy]), *self._ray_args())[0])

    def _ray_args(self) -> tuple[tuple[float, float, float], Attitude, float]:
        return self.position_enu, self.attitude, self.ground_height_m

    def project(self, points_px: np.ndarray) -> np.ndarray:
        """``(N, 2)`` image ``(u, v)`` pixels -> ``(N, 2)`` ground ``(east, north)`` meters in the slice frame (π⁻¹)."""
        pts = np.asarray(points_px, dtype=float).reshape(-1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2))
        east, north = self.camera.pixel_to_ground(pts[:, 0], pts[:, 1], *self._ray_args())
        return np.column_stack([east, north])

    def gsd_at(self, points_px: np.ndarray) -> np.ndarray:
        """Local ground sample distance (meters/pixel) at ``(N, 2)`` image pixels."""
        pts = np.asarray(points_px, dtype=float).reshape(-1, 2)
        return self.camera.gsd_at(pts[:, 0], pts[:, 1], *self._ray_args())

    def footprint_enu(self) -> Polygon:
        """The image's ground footprint ``F(x̂_t, a_t)`` in the slice frame (meters)."""
        return Polygon(self.camera.footprint_enu(*self._ray_args()))

    def to_wgs84_polygon(self, polygon_enu: Polygon) -> Polygon:
        """A slice-frame polygon (meters) as a WGS84 ``(lon, lat)`` polygon."""
        return to_wgs84(polygon_enu, self.frame)

    def to_wgs84(self, points_enu: np.ndarray) -> np.ndarray:
        """``(N, 2)`` slice-frame ground points (meters) -> ``(N, 2)`` WGS84 ``(lon, lat)`` degrees, on the ground plane."""
        out = []
        for e, n in np.asarray(points_enu, dtype=float).reshape(-1, 2):
            ll = self.frame.to_wgs84(float(e), float(n), self.ground_height_m)
            out.append((ll.lon, ll.lat))
        return np.array(out).reshape(-1, 2)

    def from_wgs84(self, lonlat: np.ndarray) -> np.ndarray:
        """``(N, 2)`` WGS84 ``(lon, lat)`` degrees -> ``(N, 2)`` slice-frame ``(east, north)`` meters."""
        out = []
        for lon, lat in np.asarray(lonlat, dtype=float).reshape(-1, 2):
            p = self.frame.to_enu(float(lat), float(lon), self.ground_height_m)
            out.append((p.east, p.north))
        return np.array(out).reshape(-1, 2)
