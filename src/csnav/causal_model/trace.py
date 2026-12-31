"""One solved slice written onto the causal diagram: every node's value, per CSJ row where the node is.

`trace_slice` returns plain JSON types keyed by the node ids of
`csnav.causal_model.slice_dag_spec.SLICE_DAG`, so a slice can be read node by
node and stored with one line per slice. It holds what the software knew: no
truth (the caller may add it). Meters and degrees, slice ENU frame.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from csnav.causal_model.association import SliceSolution, detection_middle, is_clean
from csnav.causal_model.config import Mechanisms, SolverConfig
from csnav.causal_model.filter_loop import PosteriorState, posterior_state
from csnav.causal_model.localization import StateBelief, position_enu, true_ground
from csnav.geometry.polyline import (
    axial_difference_deg,
    line_foot,
    perpendicular_distances,
)
from csnav.scene_graph.slice_builder import SliceEvidence


def _clean(value: Any) -> Any:
    """Round floats and drop nan, recursively, so the result is strict JSON."""
    if isinstance(value, dict):
        return {str(k): v if k in ("lat_deg", "lon_deg") else _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _state(belief: StateBelief, evidence: SliceEvidence) -> dict[str, float]:
    position, cov = position_enu(belief, evidence.pose)
    return {"east_m": position[0], "north_m": position[1], "height_change_m": position[2] - evidence.pose.position_enu[2],
            "sigma_east_m": math.sqrt(cov[0, 0]), "sigma_north_m": math.sqrt(cov[1, 1]),
            "sigma_height_m": math.sqrt(cov[2, 2])}  # fmt: skip


def trace_slice(
    evidence: SliceEvidence, solution: SliceSolution, mechanisms: Mechanisms, config: SolverConfig,
    max_hypotheses: int = 10, previous: PosteriorState | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The slice as ``{"mode", "nodes", "rows", "detections", "hypotheses"}``.

    ``nodes``: node id -> values, for nodes with one copy. ``rows``: CSJ
    ``OBJECTID`` -> node id -> values, for rows that may be in view.
    ``detections``: road detections with P(CSJ row). ``hypotheses``: the most
    probable sets of IDs with the terms of each log weight. East and north are
    measured from the predicted position. ``previous`` is the state the slice
    started from, if it was solved in a chain (`csnav.causal_model.filter_loop`).
    """
    pose, best, mech = evidence.pose, solution.best, mechanisms
    roads = {r.instance_id: r for r in evidence.observation.roads}
    middle = {i: detection_middle(r) for i, r in roads.items() if r.has_centerline}
    by_junction = {j: d for d, j in best.junctions.items()}
    waypoint = evidence.prediction.waypoint
    updated = posterior_state(evidence, solution, waypoint.time).waypoint
    nodes: dict[str, Any] = {
        "pred": {"lat_deg": round(waypoint.lat, 7), "lon_deg": round(waypoint.lon, 7), "height_m": waypoint.height,
                 "arc_length_m": evidence.prediction.arc_length_m, "sigma_lateral_m": evidence.prediction.sigma_lat_m},
        "attitude": {"roll_deg": pose.attitude.roll_deg, "pitch_deg": pose.attitude.pitch_deg,
                     "yaw_deg": pose.attitude.yaw_deg, "ground_height_m": pose.ground_height_m},
        "hat_FoV": {"candidate_rows": len(evidence.candidates.roads), "candidate_junctions": len(evidence.candidates.intersections),
                    "tube_radius_m": evidence.candidates.tube_radius_m, "manifest_window": evidence.candidates.window_id},
        "Label": {"road_detections": len(roads), "junction_detections": len(evidence.observation.intersections),
                  "without_centerline": len(solution.unlocated)},
        "upd": _state(best.belief, evidence) | {"probability_of_ids": best.probability, "lat_deg": round(updated.lat, 7),
                                                "lon_deg": round(updated.lon, 7), "height_m": updated.height},
        "noise_x": {"sigma_lateral_m": evidence.prediction.sigma_lat_m, "sigma_vertical_m": evidence.prediction.sigma_v_m},
        "noise_L": {"clear_road_missed": mech.outcomes["clear"][2], "false_roads_per_km2": 1e6 * mech.fp_road_per_m2},
        "noise_loc": {"sigma_m": mech.localization_sigma_m}, "noise_FoC": {"relative_sigma": mech.width_rel_sigma},
        "noise_bearing": {"sigma_deg": mech.bearing_sigma_deg}, "noise_center": {"sigma_m": mech.center_sigma_m},
        "noise_legs": {"count_right": mech.legs_exact},
    }  # fmt: skip

    if previous is not None:
        at = previous.waypoint
        nodes["prev"] = {"lat_deg": round(at.lat, 7), "lon_deg": round(at.lon, 7), "height_m": at.height, "time_s": at.time,
                         "sigma_east_m": math.sqrt(previous.covariance_enu[0, 0]),
                         "sigma_north_m": math.sqrt(previous.covariance_enu[1, 1]),
                         "probability_of_ids": previous.p_correct_association}  # fmt: skip

    detections = {}
    for i, r in roads.items():
        rows = best.roads.get(i, ())
        detections[i] = {
            "status": "matched" if rows else "no centerline" if i in solution.unlocated else "piece or false",
            "rows": rows, "row_probability": solution.row_probability(i), "clean": is_clean(r, config),
            "length_m": r.length_m, "width_m": r.width_m_median, "bearing_deg": r.bearing_deg,
        }  # fmt: skip

    shown_by: dict[str, list[int]] = {}
    for i, rows in best.roads.items():
        for row in rows:
            shown_by.setdefault(row, []).append(i)
    probability = {k.segment_id: 0.0 for k in evidence.candidates.roads}
    for h in solution.hypotheses:
        for row in {row for rows in h.roads.values() for row in rows}:
            probability[row] += h.probability
    rows_out = {}
    for k in evidence.candidates.roads:
        row, occlusion = k.segment_id, solution.occlusion[k.segment_id]
        shown = shown_by.get(row, [])
        if occlusion.in_view < 0.01 and not shown:
            continue
        near = [i for i in solution.pieces if i in middle and perpendicular_distances(
            true_ground(middle[i][None], best.belief.mean), k.parts_enu)[0] < 2.5 * mech.piece_sigma_m]  # fmt: skip
        values: dict[str, Any] = {
            "segment": {"objectid": row, "street": k.landmark.name},
            "loc": {"distance_from_predicted_m": k.distance_m}, "FoC": {"recorded_m": k.width_m},
            "bearing": {"recorded_deg": k.bearing_deg},
            "cause": dict(zip(("clear_prior", "partial_prior", "hidden_prior"), mech.occlusion_rates(k.width_m), strict=True)),
            "occ_hat": {"clear": occlusion.clear, "partial": occlusion.partial, "hidden": occlusion.hidden,
                        "in_view": occlusion.in_view},
            "presence": {"status": "detected" if shown else "in pieces" if near else "not detected",
                         "probability_detected": min(probability[row], 1.0), "detections": shown, "pieces": near},
        }  # fmt: skip
        if shown:
            det, m = roads[shown[0]], middle[shown[0]]
            before = line_foot(k.parts_enu, m)
            after = line_foot(k.parts_enu, true_ground(m[None], best.belief.mean)[0])
            values["loc_hat"] = {"off_centerline_as_predicted_m": before.offset_m, "off_centerline_after_update_m": after.offset_m}
            values["FoC_hat"] = {"measured_m": det.width_m_median, "relative_error": det.width_m_median / k.width_m - 1.0}
            values["bearing_hat"] = {"measured_deg": det.bearing_deg,
                                     "error_deg": axial_difference_deg(det.bearing_deg, before.bearing_deg)}  # fmt: skip
        reached = [j for j, q in enumerate(evidence.candidates.intersections) if row in q.segment_ids]
        if reached:
            values["inter"] = {"junctions": reached}
            j = next((j for j in reached if j in by_junction), reached[0])
            target = evidence.candidates.intersections[j]
            values["legs"], values["center"] = {"recorded": target.legs}, {"distance_from_predicted_m": target.distance_m}
            if j in by_junction:
                q = evidence.observation.intersection(by_junction[j])
                there = true_ground(q.position_enu[None], best.belief.mean)[0]
                values["legs_hat"] = {"measured": q.legs, "detection": q.instance_id}
                values["center_hat"] = {"off_center_after_update_m": float(np.linalg.norm(there - target.position_enu)),
                                        "off_center_as_predicted_m": float(np.linalg.norm(q.position_enu - target.position_enu))}  # fmt: skip
                values["radius_hat"] = {"measured_m": q.radius_m}
        rows_out[row] = values

    hypotheses = [
        {"probability": h.probability, "roads": h.roads, "junctions": h.junctions, "terms": h.terms,
         "east_m": h.belief.mean[0], "north_m": h.belief.mean[1]}
        for h in solution.hypotheses[:max_hypotheses]
    ]  # fmt: skip
    return _clean({"mode": solution.mode, "nodes": nodes, "rows": rows_out, "detections": detections, "hypotheses": hypotheses})
