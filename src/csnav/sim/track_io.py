"""Streamed storage of simulated tracks (one Parquet row per slice), Phase 3 plan §7.

Columns are flat scalars with units in their names' docs below; positions
are WGS84 (degrees, meters above the ellipsoid) for storage, with the
trajectory-frame ENU copy (meters) alongside for convenience. N1's
prediction is stored with its two sigmas, which fully determine its
diagonal covariance. Each row also carries the ground height under the true
state (meters above the WGS84 ellipsoid, from the 3DEP DEM converted out of
NAVD88), which is the plane its camera frames are rendered against. Writing and reading both stream: a writer holds one
track's rows at a time, a reader yields one slice at a time from Parquet
record batches (CLAUDE.md's per-item dataset rule).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from csnav.geometry.camera import Attitude
from csnav.geometry.local_frame import Point
from csnav.geometry.vertical import EllipsoidalGround
from csnav.scene_graph.predict import Prediction
from csnav.sim.tracks import SliceTruth
from csnav.trajectory.waypoints import Waypoint

#: Column name -> (pyarrow type name, unit).
COLUMNS: dict[str, tuple[str, str]] = {
    "track": ("int32", "track number"),
    "index": ("int32", "slice index"),
    "time_s": ("float64", "s"),
    "trajectory_id": ("string", ""),
    "arc_length_m": ("float64", "m"),
    "lat": ("float64", "deg"),
    "lon": ("float64", "deg"),
    "height_m": ("float64", "m above WGS84 ellipsoid"),
    "east_m": ("float64", "m, trajectory ENU"),
    "north_m": ("float64", "m, trajectory ENU"),
    "up_m": ("float64", "m, trajectory ENU"),
    "cross_track_m": ("float64", "m, + left of travel"),
    "vertical_m": ("float64", "m, + up"),
    "roll_deg": ("float64", "deg"),
    "pitch_deg": ("float64", "deg"),
    "yaw_deg": ("float64", "deg clockwise from north"),
    "pred_arc_length_m": ("float64", "m"),
    "pred_lat": ("float64", "deg"),
    "pred_lon": ("float64", "deg"),
    "pred_height_m": ("float64", "m above WGS84 ellipsoid"),
    "pred_east_m": ("float64", "m, trajectory ENU"),
    "pred_north_m": ("float64", "m, trajectory ENU"),
    "pred_up_m": ("float64", "m, trajectory ENU"),
    "pred_heading_deg": ("float64", "deg clockwise from north"),
    "sigma_lat_m": ("float64", "m"),
    "sigma_v_m": ("float64", "m"),
    "ground_height_m": ("float64", "m above WGS84 ellipsoid, ground at the true state's nadir"),
}


def schema():
    import pyarrow as pa

    return pa.schema([(name, getattr(pa, kind)()) for name, (kind, _) in COLUMNS.items()])


def slice_row(track: int, s: SliceTruth, ground_height_m: float) -> dict:
    """One Parquet row for ``s``; ``ground_height_m`` is meters above the WGS84 ellipsoid."""
    p = s.prediction
    return {
        "track": track, "index": s.index, "time_s": s.time_s, "trajectory_id": s.trajectory_id,
        "arc_length_m": s.arc_length_m, "lat": s.state.lat, "lon": s.state.lon, "height_m": s.state.height,
        "east_m": s.state_enu.east, "north_m": s.state_enu.north, "up_m": s.state_enu.up,
        "cross_track_m": s.cross_track_m, "vertical_m": s.vertical_m,
        "roll_deg": s.attitude.roll_deg, "pitch_deg": s.attitude.pitch_deg, "yaw_deg": s.attitude.yaw_deg,
        "pred_arc_length_m": p.arc_length_m, "pred_lat": p.waypoint.lat, "pred_lon": p.waypoint.lon,
        "pred_height_m": p.waypoint.height, "pred_east_m": p.enu.east, "pred_north_m": p.enu.north,
        "pred_up_m": p.enu.up, "pred_heading_deg": p.heading_deg, "sigma_lat_m": p.sigma_lat_m,
        "sigma_v_m": p.sigma_v_m, "ground_height_m": float(ground_height_m),
    }  # fmt: skip


class TrackWriter:
    """Appends tracks to a Parquet file one track (row group) at a time. Use as a context manager."""

    def __init__(self, path: str | Path) -> None:
        import pyarrow.parquet as pq

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = pq.ParquetWriter(self.path, schema())
        self.rows = 0

    def write_track(self, track: int, slices: Iterable[SliceTruth], ground: EllipsoidalGround) -> int:
        """Append one track; ``ground`` gives each slice's ground height (WGS84 ellipsoidal, m) at its nadir.

        Raises ``ValueError`` if ``ground`` has no data under a slice: a frame
        rendered over unknown ground would have no defined geometry.
        """
        import pyarrow as pa

        rows = []
        for s in slices:
            h = ground.ellipsoidal_height_m(s.state.lon, s.state.lat)
            if h is None:
                raise ValueError(
                    f"track {track} slice {s.index}: no ground elevation at "
                    f"({s.state.lon:.6f}, {s.state.lat:.6f}); is the DEM's AOI too small for the scenario?"
                )
            rows.append(slice_row(track, s, h))
        if rows:
            self._writer.write_table(pa.Table.from_pylist(rows, schema=schema()))
        self.rows += len(rows)
        return len(rows)

    def close(self) -> None:
        self._writer.close()

    def __enter__(self) -> TrackWriter:  # noqa: PYI034
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@dataclass(frozen=True)
class StoredSlice:
    """A slice read back from storage: its track number, the `SliceTruth`, and the ground under it.

    ``ground_height_m`` is meters above the WGS84 ellipsoid at the true
    state's nadir - the flat-ground plane height for rendering that slice's
    frames (`csnav.sim.frames.camera_view`).
    """

    track: int
    truth: SliceTruth
    ground_height_m: float


def _truth(row: dict) -> SliceTruth:
    pred = Prediction(
        trajectory_id=row["trajectory_id"],
        arc_length_m=row["pred_arc_length_m"],
        waypoint=Waypoint(row["pred_lat"], row["pred_lon"], row["pred_height_m"], row["time_s"]),
        enu=Point(row["pred_east_m"], row["pred_north_m"], row["pred_up_m"]),
        covariance_enu=np.diag([row["sigma_lat_m"] ** 2, row["sigma_lat_m"] ** 2, row["sigma_v_m"] ** 2]),
        heading_deg=row["pred_heading_deg"],
        sigma_lat_m=row["sigma_lat_m"],
        sigma_v_m=row["sigma_v_m"],
    )
    return SliceTruth(
        index=row["index"],
        time_s=row["time_s"],
        trajectory_id=row["trajectory_id"],
        arc_length_m=row["arc_length_m"],
        state=Waypoint(row["lat"], row["lon"], row["height_m"], row["time_s"]),
        state_enu=Point(row["east_m"], row["north_m"], row["up_m"]),
        cross_track_m=row["cross_track_m"],
        vertical_m=row["vertical_m"],
        attitude=Attitude(row["roll_deg"], row["pitch_deg"], row["yaw_deg"]),
        prediction=pred,
    )


def read_tracks(path: str | Path, batch_size: int = 4096) -> Iterator[StoredSlice]:
    """Stream slices back from a file written by `TrackWriter`, in file order."""
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as fh:
        for batch in fh.iter_batches(batch_size=batch_size):
            for row in batch.to_pylist():
                yield StoredSlice(track=int(row["track"]), truth=_truth(row), ground_height_m=row["ground_height_m"])
