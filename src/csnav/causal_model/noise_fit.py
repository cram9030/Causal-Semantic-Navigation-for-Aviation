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
from dataclasses import dataclass
from typing import Any

import numpy as np

from csnav.causal_model.config import (
    JUNCTION_OUTCOMES,
    OCCLUSION_STATES,
    OUTCOMES,
    CleanRule,
)
from csnav.scene_graph.predict import Z_90

Line = Mapping[str, str]


def _spread(errors: Iterable[float], what: str) -> float:
    size = np.abs([e for e in errors if np.isfinite(e)])
    if not size.size:
        raise ValueError(f"no measurement to fit {what} on")
    return float(np.quantile(size, 0.9)) / Z_90


def fit_center_noise(east_m: Iterable[float], north_m: Iterable[float], steps: int = 200) -> tuple[float, float, np.ndarray]:
    """``(sigma whole, sigma part, P(whole) per disc)``: center errors as a mixture of a narrow and a wide normal.

    Meters, per axis, both centered on zero. Whether a found disc was seen
    whole is not recorded, so expectation-maximization infers it from the size
    of the error. The wide part keeps at least twice the narrow one's sigma.
    """
    r2 = np.asarray(list(east_m), dtype=float) ** 2 + np.asarray(list(north_m), dtype=float) ** 2
    if len(r2) < 2:
        raise ValueError("need at least 2 matched junctions to fit center noise")
    order = np.sort(r2)
    narrow, wide, share = order[: len(r2) // 2 + 1].mean() / 2, order[-max(len(r2) // 4, 1) :].mean() / 2, 0.75
    whole = np.ones(len(r2))
    for _ in range(steps):
        narrow, wide = max(narrow, 1e-4), max(wide, 4.0 * max(narrow, 1e-4))
        a = share * np.exp(-r2 / (2 * narrow)) / narrow
        b = (1.0 - share) * np.exp(-r2 / (2 * wide)) / wide
        whole = a / (a + b)
        share = (whole.sum() + 0.5) / (len(r2) + 1)
        narrow = float(whole @ r2) / (2 * whole.sum())
        wide = float((1 - whole) @ r2) / max(2 * (1 - whole).sum(), 1e-9)
    narrow, wide = max(narrow, 1e-4), max(wide, 4.0 * max(narrow, 1e-4))
    return float(np.sqrt(narrow)), float(np.sqrt(wide)), whole


def fit_street_share(rows: Iterable[tuple[str, str, str]]) -> tuple[float, int]:
    """``(row_follows_street, pairs of rows it rests on)`` from ``rows``: ``(window, street, state)`` of each labeled CSJ row.

    Two rows of a street are both in its state with probability ``share**2``;
    otherwise they agree only by chance. So the share is the root of how much
    more often pairs agree than two rows drawn at random from all of them do.
    ``measure_noise`` records a street's name, not the master id the solver goes
    by; inside one window the two tell the same rows apart.
    """
    by_street: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for window, street, state in rows:
        by_street[window, street][state] += 1
    overall = sum(by_street.values(), Counter())
    chance = sum((n / overall.total()) ** 2 for n in overall.values()) if overall else 1.0
    pairs = sum(c.total() * (c.total() - 1) // 2 for c in by_street.values())
    agree = sum(n * (n - 1) // 2 for c in by_street.values() for n in c.values())
    if not pairs or chance >= 1.0:
        return 0.0, pairs
    return max((agree / pairs - chance) / (1.0 - chance), 0.0) ** 0.5, pairs


def _number(line: Line, name: str) -> float:
    return float(line[name]) if line[name] else float("nan")


@dataclass(frozen=True)
class _Fitted:
    """Some of the noise values, and the number of measurements behind each."""

    values: dict[str, Any]
    counts: dict[str, int]


def _fit_detections(roads: Iterable[Line], rule: CleanRule, area_m2: float) -> tuple[_Fitted, set[tuple[str, str]]]:
    """Spreads of position, bearing and width, and false roads; and which detections are clean, ``(window, id)``."""
    clean: set[tuple[str, str]] = set()
    errors: dict[str, list[float]] = defaultdict(list)
    false_roads = 0
    for r in roads:
        if r["source"] != "pred":
            continue
        false_roads += r["status"] == "false_positive"
        length, offset = _number(r, "length_m"), _number(r, "offset_m")
        if r["status"] == "false_positive" or not np.isfinite([length, offset]).all():  # or missed, or without a centerline
            continue
        shape = rule.shape_ok(length, _number(r, "width_m"), _number(r, "width_iqr_m"), int(r["n_width_samples"]), r["poor_fit"] == "True")
        if shape and rule.width_ok(_number(r, "width_rel_error")):
            clean.add((r["key"], r["instance_id"]))
            for name in ("offset_m", "bearing_error_deg", "width_rel_error"):
                errors[name].append(_number(r, name))
        else:
            errors["piece"].append(offset)
    source = {"localization_sigma_m": "offset_m", "bearing_sigma_deg": "bearing_error_deg", "piece_sigma_m": "piece", "width_rel_sigma": "width_rel_error"}
    values = {name: _spread(errors[of], name) for name, of in source.items()}
    counts = {name: len(errors[of]) for name, of in source.items()}
    return _Fitted(values | {"fp_road_per_m2": (false_roads + 0.5) / area_m2}, counts | {"fp_road_per_m2": false_roads}), clean


def _fit_rows(seen: Mapping[tuple[str, str], list[Line]], clean: set[tuple[str, str]], whole_coverage: float) -> _Fitted:
    """What is seen of a CSJ row given its occlusion, and how far rows follow their street.

    ``seen``: ``(window, row)`` -> its lines, one per detection on it.
    """
    outcomes: dict[str, Counter] = {s: Counter() for s in OCCLUSION_STATES}
    pieces: Counter = Counter()
    for (key, _), lines in seen.items():
        good = [r for r in lines if (key, r["instance_id"]) in clean and float(r["covered_m"]) > 0.0]
        whole = len(good) == 1 and float(good[0]["covered_m"]) >= whole_coverage * float(good[0]["in_window_m"])
        state = lines[0]["state"]
        outcomes[state]["whole" if whole else "stretch" if good else "none"] += 1
        pieces[state] += sum(int(r["instance_id"] or 0) > 0 for r in lines) - len(good)
    follows, n_pairs = fit_street_share((key, lines[0]["name"], lines[0]["state"]) for (key, _), lines in seen.items() if lines[0]["name"])
    n = {s: c.total() for s, c in outcomes.items()}
    values = {
        "outcomes": {s: [(c[o] + 1 / len(OUTCOMES)) / (n[s] + 1) for o in OUTCOMES] for s, c in outcomes.items()},
        "piece_rate": {s: (pieces[s] + 0.5) / (n[s] + 1) for s in OCCLUSION_STATES},
        "row_follows_street": follows,
    }
    counts = {f"{name}.{s}": n[s] for name in ("outcomes", "piece_rate") for s in OCCLUSION_STATES} | {"row_follows_street": n_pairs}
    return _Fitted(values, counts)


def _fit_junctions(junctions: Iterable[Line], row_state: Mapping[tuple[str, str], str], area_m2: float) -> _Fitted:
    """Junction values. ``row_state``: ``(window, CSJ row)`` -> its labeled state."""
    status: Counter = Counter()
    found: list[tuple[str, float, float]] = []  # state, east and north error
    missed: Counter = Counter()  # by state
    not_clear, rows_not_clear = 0.5, 1.0  # pseudo-counts: junctions, and the mean share of their rows
    for j in junctions:
        if j["source"] != "pred":
            continue
        status[j["status"]] += 1
        if j["status"] == "scored":
            found.append((j["state"], _number(j, "east_error_m"), _number(j, "north_error_m")))
            status["legs_exact"] += j["legs"] == j["true_legs"]
        elif j["status"] == "missed":
            missed[j["state"]] += 1
        around = [row_state[j["key"], r] for r in j["segment_ids"].split("+") if (j["key"], r) in row_state]
        if j["state"] and around:
            not_clear += j["state"] != "clear"
            rows_not_clear += sum(s != "clear" for s in around) / len(around)
    center, center_part, whole_disc = fit_center_noise([f[1] for f in found], [f[2] for f in found])
    shown = {s: np.array([0.0, 0.0, float(missed[s])]) for s in OCCLUSION_STATES}
    for (state, _, _), w in zip(found, whole_disc, strict=True):
        if state in shown:  # a junction the labels leave out has none
            shown[state] += [w, 1.0 - w, 0.0]
    pooled = sum(shown.values()) + 1 / len(JUNCTION_OUTCOMES)
    n = {s: round(float(c.sum())) for s, c in shown.items()}
    values = {
        "center_sigma_m": center, "center_part_sigma_m": center_part,
        "legs_exact": (status["legs_exact"] + 0.5) / (status["scored"] + 1),
        "junction_outcomes": {s: list((c + pooled / pooled.sum()) / (c.sum() + 1)) for s, c in shown.items()},
        "junction_follows_rows": min(not_clear / rows_not_clear, 1.0),
        "fp_junction_per_m2": (status["false_positive"] + 0.5) / area_m2,
    }  # fmt: skip
    counts = {
        **dict.fromkeys(("center_sigma_m", "center_part_sigma_m", "legs_exact"), status["scored"]),
        **{f"junction_outcomes.{s}": k for s, k in n.items()}, "junction_follows_rows": sum(n.values()),
        "fp_junction_per_m2": status["false_positive"],
    }  # fmt: skip
    return _Fitted(values, counts)


def fit_noise(
    roads: Iterable[Line], rows: Iterable[Line], junctions: Iterable[Line], area_m2: float,
    rule: CleanRule, whole_coverage: float,
) -> tuple[dict[str, Any], dict[str, int]]:  # fmt: skip
    """``(values, counts)``: a value per noise name, and how many measurements each rests on.

    The arguments are the lines of ``roads.csv``, ``rows.csv`` and
    ``junctions.csv`` (each read once) and the total of ``windows.csv``'s
    ``area_m2``. Shares get one pseudo-count spread over the outcomes, so none is 0; for
    junctions it is spread as the outcomes of all junctions are, so a state no
    junction was labeled with gets the overall rates.
    """
    detections, clean = _fit_detections(roads, rule, area_m2)
    seen: dict[tuple[str, str], list[Line]] = defaultdict(list)
    for r in rows:
        if r["source"] == "pred" and not r["left_out"] and r["unsure"] != "True" and r["map_error"] != "True":
            seen[r["key"], r["segment_id"]].append(r)
    by_row = _fit_rows(seen, clean, whole_coverage)
    by_junction = _fit_junctions(junctions, {k: lines[0]["state"] for k, lines in seen.items()}, area_m2)
    return detections.values | by_row.values | by_junction.values, detections.counts | by_row.counts | by_junction.counts
