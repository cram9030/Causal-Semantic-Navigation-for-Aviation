"""One solved slice written onto the causal diagram: every node's value, per CSJ row or intersection where the node is.

`trace_slice` returns plain JSON types keyed by the node ids of
`csnav.causal_model.slice_dag_spec.SLICE_DAG`, so a slice can be read node by
node and stored with one line per slice. It holds what the software knew: no
truth (the caller may add it). Meters and degrees, slice ENU frame.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from csnav.causal_model.config import (
    OUTCOMES,
    ROW_STATES,
    Mechanisms,
    SolverConfig,
)
from csnav.causal_model.filter_loop import FilterStep
from csnav.causal_model.localization import StateBelief, position_enu, true_ground
from csnav.causal_model.slice_problem import detection_middle, is_clean
from csnav.causal_model.solution import RowOcclusion, SliceSolution
from csnav.geometry.polyline import axial_difference_deg, line_foot
from csnav.scene_graph.expected import ExpectedRoad
from csnav.scene_graph.slice_builder import SliceEvidence

#: Rows, intersections and sources less likely than this are left out of a trace.
NOTICEABLE = 0.01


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


def _states(o: RowOcclusion) -> dict[str, float]:
    """By `ROW_STATES`, then P(in view)."""
    return {name: getattr(o, name) for name in ROW_STATES} | {"in_view": o.in_view}


def _named(probabilities: np.ndarray, suffix: str = "") -> dict[str, float]:
    return {name + suffix: float(p) for name, p in zip(ROW_STATES, probabilities, strict=True)}


def _junctions(step: FilterStep) -> dict[int, dict[str, Any]]:
    """Candidate intersection -> node id -> values, for those that may be in view or were matched."""
    evidence, solution, best = step.evidence, step.solution, step.solution.best
    shown_by, out = {j: d for d, j in best.junctions.items()}, {}
    detected = np.zeros(len(evidence.candidates.intersections))
    for h in solution.hypotheses:
        detected[list(h.junctions.values())] += h.probability
    for j, known in enumerate(evidence.candidates.intersections):
        state = solution.junction_occlusion[j]
        if state.in_view < NOTICEABLE and j not in shown_by:
            continue
        values: dict[str, Any] = {
            "inter": {"rows": known.segment_ids, "covered_by_other_discs_share": known.covered_share},
            "center": {"distance_from_predicted_m": known.distance_m}, "legs": {"recorded": known.legs},
            "radius": {"recorded_m": known.radius_m}, "occ_j_hat": {k: v for k, v in _states(state).items() if k != "absent"},
            "presence_j": {"status": "detected" if j in shown_by else "not detected", "probability_detected": min(detected[j], 1.0)},
        }  # fmt: skip
        if j in shown_by:
            q = evidence.observation.intersection(shown_by[j])
            error = true_ground(q.position_enu, best.belief.mean) - known.position_enu
            values["presence_j"] |= {"detection": q.instance_id, "probability_seen_whole": best.whole[q.instance_id], "cut_by_frame_edge": q.cut}
            values["legs_hat"] = {"measured": q.legs}
            values["center_hat"] = {
                "off_center_after_update_m": float(np.linalg.norm(error)), "largest_axis_error_m": float(np.abs(error).max()),
                "off_center_as_predicted_m": float(np.linalg.norm(q.position_enu - known.position_enu)),
            }  # fmt: skip
            values["radius_hat"] = {"measured_m": q.radius_m}
        out[j] = values
    return out


def _influence(solution: SliceSolution, touches: dict[int, list[int]]) -> dict[str, Any]:
    """What the partial detections did to the probabilities: each one's likely rows, and the answer without it."""
    partial = sorted({d for h in solution.hypotheses for d in h.support})

    nothing = solution.without()
    each = {d: solution.without([d]) for d in partial}
    shown = solution.match_probability
    before, after, single = shown(nothing), shown(), {d: shown(w) for d, w in each.items()}
    return {
        "ids": {"now": solution.best.probability, "without_any": nothing[0]},
        "detections": {
            d: {"rows": solution.row_probability(d), "false_probability": solution.false_probability(d), "touches": touches[d],
                "ids_without": each[d][0]}
            for d in partial
        },
        "rows": {
            row: {"now": p, "without_any": before.get(row, 0.0), "without": {d: single[d].get(row, 0.0) for d in partial}}
            for row, p in after.items() if partial
        },
    }  # fmt: skip


def _slice_nodes(step: FilterStep, mech: Mechanisms) -> dict[str, Any]:
    """Node id -> values, for nodes with one copy per slice."""
    evidence, solution, previous = step.evidence, step.solution, step.previous
    pose, prediction, candidates = evidence.pose, evidence.prediction, evidence.candidates
    waypoint, updated = prediction.waypoint, step.posterior.waypoint
    dt = None if previous is None else updated.time - previous.waypoint.time
    nodes: dict[str, Any] = {
        "pred": {"lat_deg": round(waypoint.lat, 7), "lon_deg": round(waypoint.lon, 7), "height_m": waypoint.height,
                 "arc_length_m": prediction.arc_length_m, "sigma_lateral_m": prediction.sigma_lat_m, "sigma_vertical_m": prediction.sigma_v_m},
        "attitude": {"roll_deg": pose.attitude.roll_deg, "pitch_deg": pose.attitude.pitch_deg,
                     "yaw_deg": pose.attitude.yaw_deg, "ground_height_m": pose.ground_height_m},
        "hat_FoV": {"candidate_rows": len(candidates.roads), "candidate_junctions": len(candidates.intersections),
                    "tube_radius_m": candidates.tube_radius_m, "manifest_window": candidates.window_id},
        "Label": {"road_detections": len(evidence.observation.roads), "junction_detections": len(evidence.observation.intersections),
                  "without_centerline": len(solution.unlocated)},
        "upd": _state(solution.state, evidence) | {"probability_of_ids": solution.best.probability, "lat_deg": round(updated.lat, 7),
                                                   "lon_deg": round(updated.lon, 7), "height_m": updated.height},
        "noise_x": {"sigma_lateral_m": prediction.sigma_lat_m, "sigma_vertical_m": prediction.sigma_v_m},
        "noise_L": {"clear_road_missed": mech.outcomes["clear"][OUTCOMES.index("none")], "false_roads_per_km2": 1e6 * mech.fp_road_per_m2},
        "noise_loc": {"sigma_m": mech.localization_sigma_m}, "noise_FoC": {"relative_sigma": mech.width_rel_sigma},
        "noise_bearing": {"sigma_deg": mech.bearing_sigma_deg},
        "noise_center": {"sigma_whole_m": mech.center_sigma_m, "sigma_part_m": mech.center_part_sigma_m},
        "noise_legs": {"count_right": mech.legs_exact},
        "noise_O": {"change_per_second": mech.occlusion_change_per_s, "seconds_since_previous": dt,
                    "change_probability": 1.0 if dt is None else mech.change_probability(dt)},
    }  # fmt: skip
    if previous is not None:
        at = previous.waypoint
        nodes["prev"] = {"lat_deg": round(at.lat, 7), "lon_deg": round(at.lon, 7), "height_m": at.height, "time_s": at.time,
                         "sigma_east_m": math.sqrt(previous.covariance_enu[0, 0]),
                         "sigma_north_m": math.sqrt(previous.covariance_enu[1, 1]),
                         "probability_of_ids": previous.p_correct_association}  # fmt: skip
    return nodes


def _detections(evidence: SliceEvidence, solution: SliceSolution, config: SolverConfig) -> dict[int, dict[str, Any]]:
    """Road detection -> its status, the CSJ rows it is given, and P(CSJ row)."""
    out = {}
    for r in evidence.observation.roads:
        i = r.instance_id
        rows, probability, false = solution.best.roads.get(i, ()), solution.row_probability(i), solution.false_probability(i)
        partial = max(probability.values(), default=0.0) >= false
        out[i] = {
            "status": "matched" if rows else "no centerline" if i in solution.unlocated else "partial" if partial else "likely false",
            "rows": rows, "row_probability": probability, "false_probability": None if i in solution.unlocated else false,
            "clean": is_clean(r, config), "length_m": r.length_m, "width_m": r.width_m_median, "bearing_deg": r.bearing_deg,
        }  # fmt: skip
    return out


def _measured(evidence: SliceEvidence, belief: StateBelief, k: ExpectedRoad, detection: int) -> dict[str, dict[str, float]]:
    """The measurement nodes of CSJ row ``k``, from the clean ``detection`` that shows it."""
    det = next(r for r in evidence.observation.roads if r.instance_id == detection)
    middle = detection_middle(det)
    predicted, after = line_foot(k.parts_enu, middle), line_foot(k.parts_enu, true_ground(middle, belief.mean))
    return {
        "loc_hat": {"off_centerline_as_predicted_m": predicted.offset_m, "off_centerline_after_update_m": after.offset_m},
        "FoC_hat": {"measured_m": det.width_m_median, "relative_error": det.width_m_median / k.width_m - 1.0},
        "bearing_hat": {"measured_deg": det.bearing_deg, "error_deg": axial_difference_deg(det.bearing_deg, predicted.bearing_deg)},
    }


def _rows(step: FilterStep, junctions: dict[int, Any], detections: dict[int, Any]) -> dict[str, dict[str, Any]]:
    """CSJ row -> node id -> values, for those that may be in view or were matched."""
    evidence, solution, previous = step.evidence, step.solution, step.previous
    best, probability, out = solution.best, solution.match_probability(), {}
    for k in evidence.candidates.roads:
        row, occlusion = k.segment_id, solution.occlusion[k.segment_id]
        shown = [i for i, rows in best.roads.items() if row in rows]
        if occlusion.in_view < NOTICEABLE and not shown:
            continue
        pieces = {i: p for i in solution.pieces if (p := detections[i]["row_probability"].get(row, 0.0)) >= NOTICEABLE}
        values: dict[str, Any] = {
            "segment": {"objectid": row, "street": k.landmark.name, "street_id": k.street,
                        "intersections": [j for j, v in junctions.items() if row in v["inter"]["rows"]]},
            "loc": {"distance_from_predicted_m": k.distance_m}, "FoC": {"recorded_m": k.width_m},
            "bearing": {"recorded_deg": k.bearing_deg},
            "occ_hat": _states(occlusion) | _named(step.streets_before.row(row), "_before")
            | {f"{name}_alone": getattr(solution.occlusion_alone[row], name) for name in ROW_STATES},
            "presence": {"status": "detected" if shown else "in pieces" if sum(pieces.values()) >= 0.5 else "not detected",
                         "probability_detected": min(probability.get(row, 0.0), 1.0), "detections": shown, "pieces": pieces},
        }  # fmt: skip
        if previous is not None and row in previous.streets.rows:
            values["occ_hat_prev"] = _named(previous.streets.row(row))
        if shown:
            values |= _measured(evidence, best.belief, k, shown[0])
        out[row] = values
    return out


def _streets(step: FilterStep, rows: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Street -> node id -> values, for the streets of ``rows``."""
    now, before, previous, out = step.solution.streets, step.streets_before, step.previous, {}
    for row, values in rows.items():
        g = values["segment"]["street_id"]
        if g not in out:
            out[g] = {"street": {"name": values["segment"]["street"], "rows": []},
                      "street_hat": _named(now.streets[g]) | _named(before.streets[g], "_before")}  # fmt: skip
            if previous is not None and g in previous.streets.streets:
                out[g]["street_hat_prev"] = _named(previous.streets.streets[g])
        out[g]["street"]["rows"].append(row)
    return out


def trace_slice(step: FilterStep, mechanisms: Mechanisms, config: SolverConfig, max_hypotheses: int = 10) -> dict[str, Any]:
    """The slice as ``{"mode", "nodes", "streets", "rows", "junctions", "detections", "influence", "hypotheses"}``.

    ``nodes``: node id -> values, for nodes with one copy per slice. ``rows``:
    CSJ ``OBJECTID`` -> node id -> values, ``streets``: street -> the same, and ``junctions``: candidate
    intersection -> node id -> values, for those that may be in view.
    ``detections``: road detections with P(CSJ row), partial ones included.
    ``influence``: what the partial detections did to the probabilities.
    ``hypotheses``: the most probable sets of IDs with the terms of each log
    weight. East and north are measured from the predicted position.
    """
    evidence, solution = step.evidence, step.solution
    detections, junctions = _detections(evidence, solution, config), _junctions(step)
    rows = _rows(step, junctions, detections)
    by_disc = solution.best.junctions
    touches = {r.instance_id: [by_disc[q] for q in r.intersection_ids if q in by_disc] for r in evidence.observation.roads}
    hypotheses = [
        {"probability": h.probability, "roads": h.roads, "junctions": h.junctions, "terms": h.terms, "support": h.support,
         "east_m": h.belief.mean[0], "north_m": h.belief.mean[1]}
        for h in solution.hypotheses[:max_hypotheses]
    ]  # fmt: skip
    return _clean({"mode": solution.mode, "nodes": _slice_nodes(step, mechanisms), "streets": _streets(step, rows), "rows": rows,
                   "junctions": junctions, "detections": detections, "influence": _influence(solution, touches),
                   "hypotheses": hypotheses})  # fmt: skip
