"""Phase 3 additions to the scenario config: sensor pixels, vertical containment, integrity."""

from __future__ import annotations

import copy

import pytest

from csnav.trajectory.config import IntegrityConfig, ScenarioConfigError, load_scenario, scenario_from_dict

DEV = "configs/scenarios/san_jose_dev_block.yaml"


def _raw():
    import yaml

    with open(DEV, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_dev_scenario_loads_phase3_fields():
    conops = load_scenario(DEV).conops
    assert (conops.camera.image_width_px, conops.camera.image_height_px) == (1024, 735)
    assert conops.vertical_containment == 20.0
    assert conops.integrity == IntegrityConfig(alert_limit_m=40.0, epsilon_ca=0.001, alpha=0.001, k_md=5.33, w_min=1e-4)


def test_phase3_fields_round_trip_through_to_dict():
    conops = load_scenario(DEV).conops
    out = conops.to_dict()
    assert out["camera"]["image_width_px"] == 1024
    assert out["vertical_containment_m"] == 20.0
    assert out["integrity"]["alert_limit_m"] == 40.0


def test_phase3_fields_are_optional():
    raw = _raw()
    del raw["conops"]["integrity"], raw["conops"]["vertical_containment_m"]
    del raw["conops"]["camera"]["image_width_px"], raw["conops"]["camera"]["image_height_px"]
    conops = scenario_from_dict(raw).conops
    assert conops.integrity is None and conops.vertical_containment is None
    assert not conops.camera.has_pixels


@pytest.mark.parametrize(
    "path, value",
    [
        (("integrity", "alert_limit_m"), -1.0),
        (("integrity", "epsilon_ca"), 1.5),
        (("integrity", "alpha"), 0.0),
        (("vertical_containment_m",), 0.0),
    ],
)
def test_invalid_phase3_values_rejected(path, value):
    raw = copy.deepcopy(_raw())
    target = raw["conops"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ScenarioConfigError):
        scenario_from_dict(raw)


def test_integrity_requires_alert_limit():
    raw = _raw()
    del raw["conops"]["integrity"]["alert_limit_m"]
    with pytest.raises(ScenarioConfigError, match="alert_limit_m"):
        scenario_from_dict(raw)
