"""What the slice scripts share: their settings, the simulated scenario, and where masks and imagery come from."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from csnav.sim import slice_inputs
from csnav.sim.flight_masks import SliceSelection
from csnav.sim.segmenters import OracleSource
from csnav.sim.setup import sim_scenario
from csnav.sim.slice_inputs import SliceInputs, SliceSettings
from tests.helpers import ROOT

BLOCK = {"tracks": [0, 2], "every_n_slices": 3, "max_slices": 2, "segmenter": "oracle", "seed": 0, "imagery_dir": None, "image_px": 800}


def _settings(**changes) -> SliceSettings:
    return SliceSettings.from_params({"causal_model": {"solve_slices": BLOCK | changes}}, "solve_slices")


def _inputs(raw=None, root=Path("."), tile_level=21) -> SliceInputs:
    scenario = SimpleNamespace(conops=SimpleNamespace(tile_level=tile_level))
    return SliceInputs(raw or {"causal_model": {}}, root, scenario, None, None, None, None)


def test_settings_must_be_exactly_the_block():
    assert _settings().selection == SliceSelection((0, 2), 3, 2)
    with pytest.raises(ValueError, match="unknown causal_model.solve_slices keys: .*max_slice'"):
        _settings(max_slice=1)
    for name in BLOCK:
        short = {k: v for k, v in BLOCK.items() if k != name}
        with pytest.raises(ValueError, match=f"missing causal_model.solve_slices keys: .*{name}"):
            SliceSettings.from_params({"causal_model": {"solve_slices": short}}, "solve_slices")
    with pytest.raises(ValueError, match="unknown segmenter"):
        _settings(segmenter="mask2fromer")


@pytest.mark.parametrize("wrong", [{"tracks": ()}, {"every_n_slices": 0}, {"max_slices": 0}])
def test_a_selection_must_select_something(wrong):
    with pytest.raises(ValueError, match="at least one track"):
        SliceSelection(**({"tracks": (0,), "every_n_slices": 1, "max_slices": 1} | wrong))


def test_a_selection_reads_no_further_than_it_needs(monkeypatch):
    def slices(_):
        for track in (0, 1, 2):
            for index in range(7):
                assert (track, index) <= (2, 0), "read past the last slice selected"
                yield SimpleNamespace(track=track, truth=SimpleNamespace(index=index))

    monkeypatch.setattr("csnav.sim.flight_masks.read_tracks", slices)
    got = [(s.track, s.truth.index) for s in SliceSelection((0, 2), 3, 4).read("any")]
    assert got == [(0, 0), (0, 3), (0, 6), (2, 0)]


@pytest.mark.parametrize("radius", [None, 73.5])
def test_the_simulation_can_fly_another_tube(radius):
    raw = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    raw["causal_model"]["sim"]["tube_radius_m"] = None
    own = sim_scenario(raw, ROOT)
    raw["causal_model"]["sim"]["tube_radius_m"] = radius
    assert sim_scenario(raw, ROOT).conops.tube_radius == (radius or own.conops.tube_radius) != 0


def test_missing_imagery_is_said_out_loud(tmp_path, caplog):
    assert _inputs(root=tmp_path).mosaic(_settings()) is None and not caplog.records  # none asked for
    assert _inputs(root=tmp_path).mosaic(_settings(imagery_dir="tiles")) is None
    assert "no imagery" in caplog.text
    (tmp_path / "tiles").mkdir()
    assert _inputs(root=tmp_path).mosaic(_settings(imagery_dir="tiles")) is not None
    assert _inputs(root=tmp_path, tile_level=None).mosaic(_settings(imagery_dir="tiles")) is None


def test_synthetic_masks(monkeypatch, tmp_path):
    assert isinstance(_inputs().mask_source(_settings())(None), OracleSource)
    asked = {}
    monkeypatch.setattr(slice_inputs.NoisePriors, "load", lambda path: asked.setdefault("path", path))
    monkeypatch.setattr(slice_inputs.NoisyOracleSource, "from_noise_priors", lambda priors, **kw: asked.update(kw) or "noisy")
    raw = {"causal_model": {}, "segmentation": {"output": {"priors": "p.json"}}}
    source = _inputs(raw, tmp_path).mask_source(_settings(segmenter="noisy_oracle", seed=7))
    assert source(None) == source(None) == "noisy"  # one source, so its random draws go on from slice to slice
    assert asked == {"path": tmp_path / "p.json", "seed": 7}
