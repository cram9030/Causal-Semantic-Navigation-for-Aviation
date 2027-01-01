"""Conditional probability tables of the slice's noise and hidden nodes, for reading.

`mechanism_tables` writes one noise set's mechanisms out as tables, keyed by
the node ids of `csnav.causal_model.slice_dag_spec.SLICE_DAG`. They are the
solver's own numbers, not a second definition: discrete mechanisms are copied
from `Mechanisms`, normal ones are integrated over bands of the error. A table
is ``{"title", "head", "rows"}``; a row's first entry is its condition, the
rest are probabilities. A normal one also has ``"bands"``, the upper edges of
its rows, and ``"observed"``, the traced value (node, name) that falls into one
of them.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm

from csnav.causal_model.association import LEG_CHOICES
from csnav.causal_model.config import OCCLUSION_STATES, ROW_STATES, Mechanisms

_BANDS = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)  # in units of the smallest standard deviation
_LEGS = range(1, LEG_CHOICES + 1)  # counts a detection can report


def _bands(sigma: float) -> list[float]:
    return [float(f"{b * sigma:.2g}") for b in _BANDS]


def _labels(edges: list[float], unit: str) -> list[str]:
    lows = [0.0, *edges]
    return [f"{a:g} to {b:g}{unit}" for a, b in zip(lows, edges)] + [f"over {edges[-1]:g}{unit}"]


def _size_table(title: str, sigmas: dict[str, float], unit: str, observed: tuple[str, str], scale: float = 1.0) -> dict[str, Any]:
    """P(size of a normal error falls in each band), one column per standard deviation."""
    edges = _bands(min(sigmas.values()))
    columns = [np.diff([0.0, *(2.0 * norm.cdf(np.array(edges) / s) - 1.0), 1.0]) for s in sigmas.values()]
    shown = [round(e * scale, 4) for e in edges]
    return {"title": title, "head": ["Size of the error", *sigmas], "bands": edges, "observed": list(observed),
            "rows": [[label, *(float(c[i]) for c in columns)] for i, label in enumerate(_labels(shown, unit))]}  # fmt: skip


def mechanism_tables(mech: Mechanisms) -> dict[str, list[dict[str, Any]]]:
    """Node id -> its tables under ``mech``. Nodes without an entry are deterministic or solved for."""
    states = list(OCCLUSION_STATES)
    classes, low = [], 0.0
    for c in mech.occlusion_prior:
        name = f"{low:g} m and wider" if c.below_m is None else f"under {c.below_m:g} m" if low == 0.0 else f"{low:g} to {c.below_m:g} m"
        classes.append((name, c, low))
        low = c.below_m or low
    row_states = [*ROW_STATES[:-1], "not there"]
    prior = {"title": "P(row's state), nothing known", "head": ["Recorded width", *row_states],
             "rows": [[name, *mech.row_rates(low)] for name, _, low in classes]}  # fmt: skip
    given_street = [
        {"title": f"P(row's state | its street's condition), width {name}", "head": ["Street is", *row_states],
         "rows": [[s, *map(float, line)] for s, line in zip(row_states, mech.row_given_street(low), strict=True)]}
        for name, _, low in classes
    ]  # fmt: skip
    c = mech.occlusion_change_per_s
    change = {"title": "P(the row's occlusion is drawn afresh). Whether the row is there never changes", "head": ["Within", "probability"],
              "rows": [[f"{t} s", 1.0 - (1.0 - c) ** t] for t in (1, 2, 5, 10)]}  # fmt: skip
    rows_seen = {"title": "P(what is detected of a row | its state)",
                 "head": ["Row's state", "whole", "clean stretch", "no clean detection", "partial detections, mean number"],
                 "rows": [*([s, *mech.outcomes[s], f"{mech.piece_rate[s]:g}"] for s in states), ["not there", 0.0, 0.0, 1.0, "0"]]}  # fmt: skip
    discs_seen = {"title": "P(what is detected of an intersection | its state)", "head": ["Intersection's state", "whole", "in part", "nothing"],
                  "rows": [[s, *mech.junction_outcomes[s]] for s in states]}  # fmt: skip
    clutter = {"title": "False detections", "head": ["Kind", "mean number per km²"],
               "rows": [["road", f"{1e6 * mech.fp_road_per_m2:.3g}"], ["intersection", f"{1e6 * mech.fp_junction_per_m2:.3g}"]]}  # fmt: skip
    follow, copies = mech.junction_follows_rows, []
    for name, mix in (("all clear", (1, 0, 0)), ("one of three partial", (2 / 3, 1 / 3, 0)), ("all partial", (0, 1, 0)), ("all hidden", (0, 0, 1))):
        copies.append([name, 1.0 - follow + follow * mix[0], follow * mix[1], follow * mix[2]])
    legs = {"title": "P(legs counted | legs on the map)", "head": ["On the map", *(str(n) for n in _LEGS)],
            "rows": [[str(true), *(mech.legs_exact if n == true else (1.0 - mech.legs_exact) / (len(_LEGS) - 1) for n in _LEGS)]
                     for true in _LEGS[2:]]}  # fmt: skip
    return {
        "street_state": [prior | {"title": "P(street's condition), nothing known: the mean over its rows of"}],
        "noise_O": [change],
        "occ": [prior, *given_street],
        "occ_j": [{"title": "P(intersection's state | its rows), no other disc over it", "head": ["Its rows are", *states], "rows": copies}],
        "noise_L": [rows_seen, discs_seen, clutter],
        "Label": [rows_seen, discs_seen, clutter],
        "noise_loc": [_size_table("P(error across the road)", {"clean detection": mech.localization_sigma_m, "partial detection": mech.piece_sigma_m},
                                  " m", ("loc_hat", "off_centerline_after_update_m"))],
        "noise_FoC": [_size_table("P(relative width error)", {"clean detection": mech.width_rel_sigma}, "%", ("FoC_hat", "relative_error"), 100.0)],
        "noise_bearing": [_size_table("P(bearing error)", {"clean detection": mech.bearing_sigma_deg}, "°", ("bearing_hat", "error_deg"))],
        "noise_center": [_size_table("P(center error along one axis)", {"seen whole": mech.center_sigma_m, "seen in part": mech.center_part_sigma_m},
                                     " m", ("center_hat", "largest_axis_error_m"))],
        "noise_legs": [legs],
    }  # fmt: skip


def within_table(title: str, sigma_m: tuple[float, float]) -> dict[str, Any]:
    """P(a position lies within a distance of the estimate) for a normal belief with these two horizontal standard deviations."""
    a, b = (max(s, 1e-6) for s in sigma_m)
    radii = [float(f"{f * math.hypot(a, b) / math.sqrt(2):.2g}") for f in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)]
    angle = (np.arange(720) + 0.5) * math.pi / 360.0
    spread = (np.cos(angle) / a) ** 2 + (np.sin(angle) / b) ** 2
    share = [float(np.mean((1.0 - np.exp(-0.5 * r * r * spread)) / (a * b * spread))) for r in radii]
    return {"title": title, "head": ["Within", "probability"], "rows": [[f"{r:g} m", p] for r, p in zip(radii, share)]}
