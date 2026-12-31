"""Noise values read off the measurements of stage ``measure_noise`` (`docs/phase3_n4_design.md` §4.4).

Gives one value per name in `csnav.causal_model.config.NOISE_VALUES`, so the
result can be used as a noise set next to an expert's. The estimates are
simple on purpose: shares for probabilities, and for a spread the normal
distribution that has 90 % of the errors in the same range, which a few gross
errors barely move. Whether a detection is clean is the solver's own rule.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from csnav.causal_model.config import OCCLUSION_STATES, OUTCOMES, CleanRule
from csnav.scene_graph.predict import Z_90

Line = Mapping[str, str]


def _spread(errors: Iterable[float], what: str) -> float:
    size = np.abs([e for e in errors if np.isfinite(e)])
    if not size.size:
        raise ValueError(f"no measurement to fit {what} on")
    return float(np.quantile(size, 0.9)) / Z_90


def _number(line: Line, name: str) -> float:
    return float(line[name]) if line[name] else float("nan")


def fit_noise(
    roads: Iterable[Line], rows: Iterable[Line], junctions: Iterable[Line], area_m2: float,
    rule: CleanRule, whole_coverage: float,
) -> tuple[dict[str, Any], dict[str, int]]:  # fmt: skip
    """``(values, counts)``: a value per noise name, and how many measurements each rests on.

    The arguments are the lines of ``roads.csv``, ``rows.csv`` and
    ``junctions.csv`` (each read once) and the total of ``windows.csv``'s
    ``area_m2``. Shares get one pseudo-count spread over the outcomes, so none is 0.
    """
    clean: set[tuple[str, str]] = set()
    errors: dict[str, list[float]] = defaultdict(list)
    false_roads = 0
    for r in (r for r in roads if r["source"] == "pred"):
        false_roads += r["status"] == "false_positive"
        if not np.isfinite(_number(r, "length_m")):  # missed, or no centerline could be fitted
            continue
        shape = rule.shape_ok(
            _number(r, "length_m"), _number(r, "width_m"), _number(r, "width_iqr_m"),
            int(r["n_width_samples"]), r["poor_fit"] == "True",
        )  # fmt: skip
        if r["status"] == "false_positive" or not np.isfinite(_number(r, "offset_m")):
            continue
        if shape and rule.width_ok(_number(r, "width_rel_error")):
            clean.add((r["key"], r["instance_id"]))
            for name in ("offset_m", "bearing_error_deg", "width_rel_error"):
                errors[name].append(_number(r, name))
        else:
            errors["piece"].append(_number(r, "offset_m"))

    seen: dict[tuple[str, str], list[Line]] = defaultdict(list)
    for r in rows:
        if r["source"] == "pred" and not r["left_out"] and r["unsure"] != "True" and r["map_error"] != "True":
            seen[r["key"], r["segment_id"]].append(r)
    outcomes: dict[str, Counter] = {s: Counter() for s in OCCLUSION_STATES}
    pieces: Counter = Counter()
    for (key, _), lines in seen.items():
        good = [r for r in lines if (key, r["instance_id"]) in clean and float(r["covered_m"]) > 0.0]
        whole = len(good) == 1 and float(good[0]["covered_m"]) >= whole_coverage * float(good[0]["in_window_m"])
        state = lines[0]["state"]
        outcomes[state]["whole" if whole else "stretch" if good else "none"] += 1
        pieces[state] += sum(int(r["instance_id"] or 0) > 0 for r in lines) - len(good)

    status: Counter = Counter()
    for j in (j for j in junctions if j["source"] == "pred"):
        status[j["status"]] += 1
        if j["status"] == "scored":
            errors["center"] += [_number(j, "east_error_m"), _number(j, "north_error_m")]
            status["legs_exact"] += j["legs"] == j["true_legs"]

    n_rows = {s: sum(outcomes[s].values()) for s in OCCLUSION_STATES}
    in_view = status["scored"] + status["missed"]
    share = {s: [(outcomes[s][o] + 1 / len(OUTCOMES)) / (n_rows[s] + 1) for o in OUTCOMES] for s in OCCLUSION_STATES}
    values = {
        "outcomes": share,
        "piece_rate": {s: (pieces[s] + 0.5) / (n_rows[s] + 1) for s in OCCLUSION_STATES},
        "localization_sigma_m": _spread(errors["offset_m"], "localization_sigma_m"),
        "bearing_sigma_deg": _spread(errors["bearing_error_deg"], "bearing_sigma_deg"),
        "piece_sigma_m": _spread(errors["piece"], "piece_sigma_m"),
        "center_sigma_m": _spread(errors["center"], "center_sigma_m"),
        "width_rel_sigma": _spread(errors["width_rel_error"], "width_rel_sigma"),
        "legs_exact": (status["legs_exact"] + 0.5) / (status["scored"] + 1),
        "junction_detect": (status["scored"] + 0.5) / (in_view + 1),
        "fp_road_per_m2": (false_roads + 0.5) / area_m2,
        "fp_junction_per_m2": (status["false_positive"] + 0.5) / area_m2,
    }
    counts = {
        **{f"outcomes.{s}": n for s, n in n_rows.items()}, **{f"piece_rate.{s}": n for s, n in n_rows.items()},
        "localization_sigma_m": len(errors["offset_m"]), "bearing_sigma_deg": len(errors["bearing_error_deg"]),
        "piece_sigma_m": len(errors["piece"]), "center_sigma_m": status["scored"],
        "width_rel_sigma": len(errors["width_rel_error"]), "legs_exact": status["scored"], "junction_detect": in_view,
        "fp_road_per_m2": false_roads, "fp_junction_per_m2": status["false_positive"],
    }  # fmt: skip
    return values, counts
