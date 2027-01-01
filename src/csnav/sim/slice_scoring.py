"""Solved slices against the simulated truth: position error, whether the CSJ rows are right, calibration.

Offline only: this is where the truth meets the solver's answer. Errors are
estimate minus truth, in meters, along and across the direction of flight.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

import numpy as np

from csnav.causal_model.localization import StateBelief, position_enu, prior_belief
from csnav.causal_model.solution import SliceSolution
from csnav.data.ground_truth.labels import PanopticClass
from csnav.geometry.centerline_match import rows_under
from csnav.scene_graph.metric import to_metric
from csnav.scene_graph.slice_builder import SliceEvidence
from csnav.scene_graph.slice_pose import SlicePose
from csnav.sim.rendering import RenderedSlice, true_pose
from csnav.sim.track_io import StoredSlice

#: A CSJ row must be named if this many meters of it lie under the detection ...
MUST_NAME_M = 12.0
#: ... and may be named if at least this many do.
MAY_NAME_M = 1.0


def rows_right(answer: Iterable[str], truth: Mapping[str, float]) -> bool:
    """Whether ``answer`` names every row `rows_under` (`csnav.geometry.centerline_match`) finds for `MUST_NAME_M`, and none it does not touch."""
    must = {k for k, m in truth.items() if m >= MUST_NAME_M}
    may = {k for k, m in truth.items() if m >= MAY_NAME_M}
    return bool(set(answer)) and must <= set(answer) <= may


def true_position_enu(stored: StoredSlice, pose: SlicePose) -> np.ndarray:
    """``(east, north, height above the ellipsoid)`` of the aircraft in ``pose``'s slice frame, meters."""
    state = stored.truth.state
    east, north = pose.from_wgs84(np.array([[state.lon, state.lat]]))[0]
    return np.array([east, north, state.height])


def true_rows(stored: StoredSlice, rendered: RenderedSlice, evidence: SliceEvidence) -> dict[int, dict[str, float]]:
    """Road detection -> meters of each CSJ row truly under it (`rows_under`; empty for a false positive)."""
    pose, segments = true_pose(stored, evidence.pose.camera), {s.instance_id: s for s in rendered.label.segments}
    parts = {k.segment_id: [pose.from_wgs84(np.asarray(p, dtype=float)) for p in k.landmark.parts] for k in evidence.candidates.roads}
    out: dict[int, dict[str, float]] = {}
    for road in to_metric(evidence.observation.pixels, pose).roads:
        truth = segments.get(rendered.segmentation.true_instance.get(road.instance_id, 0))
        rows = {i: parts[i] for i in truth.segment_ids if i in parts} if truth else {}
        out[road.instance_id] = rows_under(road.polyline_enu, rows) if rows and road.has_centerline else {}
    return out


def road_outside_mask(rendered: RenderedSlice) -> tuple[dict[str, float], float | None]:
    """Share of the mapped road surface the masks do not show as road: per CSJ row, and over the whole frame.

    One value per labelled road, given to each of its rows; ``None`` without a mapped road in the frame. It says
    what the network missed, for whatever reason: cover, shade, its own error or a wrong map.
    """
    road, rows, shown, total = int(PanopticClass.ROAD), {}, 0, 0
    for s in rendered.label.segments:
        surface = rendered.label.instance == s.instance_id
        size = int(surface.sum())
        if s.class_id != road or not size:
            continue
        seen = int((rendered.segmentation.semantic[surface] == road).sum())
        rows.update(dict.fromkeys(s.segment_ids, 1.0 - seen / size))
        shown, total = shown + seen, total + size
    return rows, 1.0 - shown / total if total else None


@dataclass(frozen=True)
class SliceScore:
    """One slice's error in one ``run`` (noise set and solver), for one ``source``: ``"prediction"`` (N1,
    before the update) or ``"updated"``.

    ``horizontal_m`` is unsigned; ``along_m``, ``cross_m`` (positive right of
    flight) and ``height_m`` are signed. ``nees`` is the squared horizontal
    error in units of the claimed covariance (2 on average if that is honest).
    ``ids_right`` of ``ids_given`` detections were given the right CSJ rows;
    ``p_ca`` is the claimed probability that the whole set is right.
    """

    track: int
    index: int
    run: str
    source: str
    horizontal_m: float
    along_m: float
    cross_m: float
    height_m: float
    nees: float
    ids_right: int = 0
    ids_given: int = 0
    pieces: int = 0
    p_ca: float = math.nan


def _errors(belief: StateBelief, evidence: SliceEvidence, truth_enu: np.ndarray, heading_deg: float) -> dict[str, float]:
    position, cov = position_enu(belief, evidence.pose)
    error = position - truth_enu
    h = math.radians(heading_deg)
    along = error[0] * math.sin(h) + error[1] * math.cos(h)
    cross = error[0] * math.cos(h) - error[1] * math.sin(h)
    return {"horizontal_m": float(np.hypot(error[0], error[1])), "along_m": float(along), "cross_m": float(cross),
            "height_m": float(error[2]), "nees": float(error[:2] @ np.linalg.solve(cov[:2, :2], error[:2]))}  # fmt: skip


def score_prediction(evidence: SliceEvidence, truth_enu: np.ndarray, heading_deg: float, track: int, index: int, run: str) -> SliceScore:
    """N1's own error. ``truth_enu`` is ``(east, north, height above the ellipsoid)`` in the slice frame, meters."""
    return SliceScore(track, index, run, "prediction", **_errors(prior_belief(evidence.pose), evidence, truth_enu, heading_deg))


def score_solution(
    solution: SliceSolution, evidence: SliceEvidence, truth_enu: np.ndarray, heading_deg: float,
    true_rows: Mapping[int, Mapping[str, float]], track: int, index: int, run: str,
) -> SliceScore:  # fmt: skip
    """The solver's error. ``true_rows``: detection id -> `rows_under` (empty for a false positive)."""
    answers = solution.best.roads
    right = sum(rows_right(rows, true_rows.get(d, {})) for d, rows in answers.items())
    return SliceScore(track, index, run, "updated", **_errors(solution.state, evidence, truth_enu, heading_deg),
                      ids_right=right, ids_given=len(answers), pieces=len(solution.pieces),
                      p_ca=solution.best.probability)  # fmt: skip


def summarize(scores: Iterable[SliceScore]) -> dict[str, dict[str, dict]]:
    """Per run and source: error quantiles, share of CSJ IDs right, mean NEES, and claimed against actual P(IDs right).

    The last two leave out slices where no detection was matched: they claim nothing.
    """
    groups: dict[tuple[str, str], list[SliceScore]] = {}
    for s in scores:
        groups.setdefault((s.run, s.source), []).append(s)
    out: dict[str, dict[str, dict]] = {}
    for (run, source), group in groups.items():
        row: dict = {"slices": len(group)}
        for name in ("horizontal_m", "along_m", "cross_m", "height_m"):
            size = np.abs([getattr(s, name) for s in group])
            p50, p90, p95 = np.percentile(size, [50, 90, 95])
            row[name] = {"median": round(p50, 3), "p90": round(p90, 3), "p95": round(p95, 3), "max": round(size.max(), 3)}
        row["nees_mean"] = round(float(np.mean([s.nees for s in group])), 3)
        given = sum(s.ids_given for s in group)
        if source != "prediction":
            matched = [s for s in group if s.ids_given]
            row["slices_without_a_match"] = len(group) - len(matched)
            row["ids_right"] = round(sum(s.ids_right for s in group) / given, 4) if given else None
            row["ids_given"] = given
            row["all_ids_right"] = round(float(np.mean([s.ids_right == s.ids_given for s in matched])), 4) if matched else None
            row["p_ca_mean"] = round(float(np.mean([s.p_ca for s in matched])), 4) if matched else None
        out.setdefault(run, {})[source] = row
    return out


def as_row(score: SliceScore) -> dict:
    """CSV row."""
    return asdict(score)
