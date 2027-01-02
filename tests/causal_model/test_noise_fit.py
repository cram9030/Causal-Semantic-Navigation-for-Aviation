"""The measured noise set, against numbers worked out by hand and against the stored tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from csnav.causal_model.config import NOISE_VALUES, CleanRule
from csnav.causal_model.noise_fit import (
    fit_center_noise,
    fit_noise,
    fit_street_share,
)
from csnav.data.arcgis.streets import (
    segments_from_geojson,
    street_master_id,
    street_name,
)
from tests.helpers import load_script

ROOT = Path(__file__).resolve().parents[2]


def test_street_names_group_rows_as_the_solver_does():
    """`fit_street_share` goes by street name, the solver by CSJ's street id: on real streets, the same rows."""
    fc = json.loads((ROOT / "tests/fixtures/san_jose_imagery/streets.geojson").read_text(encoding="utf-8"))
    by_name, by_id = {}, {}
    for s in segments_from_geojson(fc):
        by_name.setdefault(street_name(s.attributes), set()).add(s.object_id)
        by_id.setdefault(street_master_id(s.attributes), set()).add(s.object_id)
    assert len(by_name) > 10 and sorted(map(sorted, by_name.values())) == sorted(map(sorted, by_id.values()))


def _road(i, status="scored", **changes):
    line = {"key": "w", "source": "pred", "status": status, "instance_id": str(i), "length_m": "50", "width_m": "10",
            "width_iqr_m": "1", "n_width_samples": "9", "poor_fit": "False", "offset_m": "1.0", "bearing_error_deg": "-2.0",
            "width_rel_error": "0.1"}  # fmt: skip
    return line | changes


def _row(segment, i, covered, state="clear", **changes):
    line = {"key": "w", "source": "pred", "segment_id": segment, "instance_id": str(i), "covered_m": covered, "in_window_m": "50",
            "state": state, "unsure": "False", "map_error": "False", "left_out": "", "name": "Elm St" if segment in "ab" else "Oak St"}  # fmt: skip
    return line | changes


def test_values_worked_out_by_hand():
    missed = dict.fromkeys(("length_m", "width_m", "width_iqr_m", "offset_m", "bearing_error_deg", "width_rel_error"), "nan")
    roads = [
        _road(1), _road(2), _road(3, "piece", length_m="5", offset_m="-4.0"),  # too short to be clean
        _road(4, width_rel_error="0.5", offset_m="4.0"),  # too wide for its row: not clean either
        _road(0, "missed", **missed), _road(5, "false_positive", offset_m="nan"), _road(9, source="gt", offset_m="99"),
    ]  # fmt: skip
    rows = [_row("a", 1, "48"), _row("b", 2, "20"), _row("b", 3, "4"), _row("c", 0, "0"),
            _row("d", 4, "50", "partial"), _row("e", 1, "50", unsure="True"), _row("f", 1, "50", left_out="short")]  # fmt: skip
    q = {"key": "w", "state": "clear", "segment_ids": "a+d", "source": "pred", "status": "scored", "east_error_m": "1", "north_error_m": "-1", "legs": "4", "true_legs": "4"}
    junctions = [q, q | {"legs": "3"}, q | {"status": "missed"}, q | {"status": "false_positive", "state": "", "segment_ids": ""}, q | {"source": "gt"}]
    values, counts = fit_noise(iter(roads), iter(rows), iter(junctions), 1000.0, CleanRule(), 0.8)
    assert set(values) == set(NOISE_VALUES)
    third = 1 / 3
    assert values["outcomes"]["clear"] == pytest.approx([(1 + third) / 4] * 3)  # a whole, b a stretch, c none
    assert values["outcomes"]["partial"] == pytest.approx([third / 2, third / 2, (1 + third) / 2])
    assert values["outcomes"]["hidden"] == pytest.approx([third] * 3) and counts["outcomes.hidden"] == 0
    assert values["piece_rate"]["clear"] == pytest.approx(1.5 / 4) and values["piece_rate"]["partial"] == pytest.approx(0.75)
    assert values["localization_sigma_m"] == pytest.approx(1 / 1.6449, rel=1e-4)
    assert values["bearing_sigma_deg"] == pytest.approx(2 / 1.6449, rel=1e-4)
    assert values["piece_sigma_m"] == pytest.approx(4 / 1.6449, rel=1e-4) and counts["piece_sigma_m"] == 2
    assert values["legs_exact"] == 0.5 and values["center_sigma_m"] == pytest.approx(1.0)
    shown = values["junction_outcomes"]["clear"]
    assert shown[2] == pytest.approx((1 + 4 / 12) / 4) and sum(shown) == pytest.approx(1.0)  # 2 found, 1 missed
    assert values["junction_outcomes"]["hidden"][2] == pytest.approx(4 / 12)  # none labeled: the overall rate
    assert values["junction_follows_rows"] == pytest.approx(0.5 / 2.5)  # one of the two rows is covered, the disc never
    # Elm St's two rows agree, Oak St's do not; two of all four at random agree with 1 - 2 x 3/4 x 1/4 = 0.625.
    assert values["row_follows_street"] == 0.0 and counts["row_follows_street"] == 2
    assert (values["fp_road_per_m2"], values["fp_junction_per_m2"]) == (0.0015, 0.0015)


def test_street_share_is_recovered():
    rng, share, rates = np.random.default_rng(0), 0.6, [0.5, 0.4, 0.1]
    rows = []
    for g in range(4000):
        street = rng.choice(3, p=rates)
        rows += [("w", str(g), str(street if rng.random() < share else rng.choice(3, p=rates))) for _ in range(3)]
    assert fit_street_share(rows)[0] == pytest.approx(share, abs=0.03)
    assert fit_street_share(iter([("w", "a", "clear"), ("v", "a", "partial")])) == (0.0, 0)  # not the same window


def test_center_noise_separates_whole_discs_from_partly_seen_ones():
    rng = np.random.default_rng(0)
    e = np.concatenate([rng.normal(0, 0.5, (300, 2)), rng.normal(0, 4.0, (100, 2))])
    whole, part, p = fit_center_noise(e[:, 0], e[:, 1])
    assert (whole, part) == (pytest.approx(0.5, rel=0.1), pytest.approx(4.0, rel=0.15))
    assert p.mean() == pytest.approx(0.75, abs=0.05)
    whole, part, p = fit_center_noise([1.0, 1.0], [1.0, -1.0])
    assert part >= 2 * whole * 0.999 and np.isfinite(p).all()


def test_the_stored_set_is_the_fit_of_the_stored_tables(tmp_path):
    out = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["causal_model"]["output"]["noise_dir"]
    args = ["--params", str(ROOT / "params.yaml"), "--tables", str(ROOT / out), "--output", str(tmp_path / "m.json")]
    assert load_script("fit_noise").main(args) == 0
    assert json.loads((tmp_path / "m.json").read_text()) == json.loads((ROOT / out / "measured.json").read_text())
