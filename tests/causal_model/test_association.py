"""N4/N5: the solver against a brute-force solution of the same model, and on simulated slices."""

from __future__ import annotations

import json
import math
from dataclasses import fields, replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.stats import norm

from csnav.causal_model.association import is_clean, solve_slice
from csnav.causal_model.config import (
    NOISE_VALUES,
    OCCLUSION_STATES,
    CleanRule,
    Mechanisms,
    SolverConfig,
    load_noise_sets,
)
from csnav.causal_model.localization import (
    Measurement,
    StateBelief,
    belief_nodes,
    fuse,
    position_enu,
    prior_belief,
)
from csnav.geometry.camera import Attitude
from csnav.occlusion_labels.config import width_class
from csnav.scene_graph.expected import ExpectedFeatures
from csnav.scene_graph.metric import MetricObservation, MetricRoad
from csnav.scene_graph.slice_builder import Candidates, SliceEvidence
from csnav.scene_graph.slice_pose import SlicePose
from csnav.trajectory.manifest import ManifestLandmark
from tests.causal_model.scenes import make_scene
from tests.scene_graph.conftest import CAM, GROUND_M, TUBE_M, prediction, waypoint

REPO = Path(__file__).resolve().parents[2]
MECH = Mechanisms()
MODES = ("joint", "two_stage")


def _unit(bearing: float) -> np.ndarray:
    return np.array([math.sin(math.radians(bearing)), math.cos(math.radians(bearing))])


def _detection(i: int, middle, bearing: float, length: float, width: float, iqr: float = 0.02) -> MetricRoad:
    line = np.array(middle) + np.linspace(-0.5, 0.5, 9)[:, None] * length * _unit(bearing)
    nan2 = np.full(2, np.nan)
    return MetricRoad(i, 1.0, 1, line, line, length, np.full(20, width), width, width, iqr * width, nan2, nan2,
                      bearing % 180, math.nan, False, False, True, iqr > 0.25, ())  # fmt: skip


# Rows as (offset point, bearing, width). A1-A3 are parallel look-alikes 30 m apart; X crosses them; the
# occluded O runs 8 degrees off A.
ROWS = {"A1": ((0.0, 0.0), 150.0, 12.0), "A2": ((26.0, 15.0), 150.0, 12.0), "A3": ((-26.0, -15.0), 150.0, 12.0),
        "X": ((0.0, 5.0), 60.0, 9.0), "O": ((70.0, 40.0), 142.0, 8.0)}  # fmt: skip
TRUE_DELTA = np.array([8.0, -5.0])


def _toy_evidence(pieces: bool = True) -> SliceEvidence:
    """The worked example of docs/phase3_n4_design.md §4.1: height known, rows longer than the footprint."""
    hat = prediction(waypoint(0.0, 0.0, 260.0))
    cov = hat.covariance_enu.copy()
    cov[2, 2] = 1e-6
    pose = SlicePose.from_prediction(replace(hat, covariance_enu=cov), CAM, Attitude(0, 0, 0), GROUND_M)
    roads = []
    for name, (at, bearing, width) in ROWS.items():
        ends = pose.to_wgs84(np.array([np.array(at) + s * 400.0 * _unit(bearing) for s in (-1, 1)]))
        roads.append(ExpectedFeatures.for_road(ManifestLandmark(name, (tuple(map(tuple, ends)),), 0.0, width, name), pose))

    def seen(name, along, off, bearing_error=0.0):
        at, bearing, _ = ROWS[name]
        across = np.array([-_unit(bearing)[1], _unit(bearing)[0]])
        return np.array(at) + along * _unit(bearing) + off * across - TRUE_DELTA, bearing + bearing_error

    dets = [_detection(1, *seen("A1", 10.0, 0.4, 0.5), 50.0, 12.3), _detection(2, *seen("X", -20.0, -0.3), 45.0, 9.1)]
    if pieces:
        dets += [_detection(3, *seen("O", 30.0, 1.5, 9.0), 9.0, 6.0, 0.6), _detection(4, *seen("O", -35.0, -2.0), 8.0, 7.4, 0.6)]
    footprint = pose.footprint_enu()
    cands = Candidates(pose, "toy", TUBE_M, footprint, footprint.buffer(TUBE_M), footprint, tuple(roads), ())
    return SliceEvidence(hat, pose, cands, MetricObservation(pose, tuple(dets), (), None))


def _brute_force(evidence: SliceEvidence, mech: Mechanisms) -> tuple[dict, dict]:
    """P(IDs) and P(occlusion state) by summing the model over a grid of true positions and every occlusion state.

    Written from the model's definition, sharing no code with the solver.
    """
    sigma = math.sqrt(evidence.pose.covariance_enu[0, 0])
    axis = np.arange(-3.4 * sigma, 3.4 * sigma, 1.0)
    e, n = (g.ravel() for g in np.meshgrid(axis, axis))
    prior = np.exp(-(e**2 + n**2) / (2 * sigma**2))
    corners = np.array(evidence.candidates.footprint_enu.exterior.coords)
    x0, x1, y0, y1 = corners[:, 0].min(), corners[:, 0].max(), corners[:, 1].min(), corners[:, 1].max()

    names = list(ROWS)
    length, across = {}, {}
    for name, (at, bearing, _) in ROWS.items():
        u = _unit(bearing)
        lo, hi = np.full(len(e), -400.0), np.full(len(e), 400.0)
        for k, (low, high) in enumerate(((x0, x1), (y0, y1))):  # clip the line to the moved rectangle
            shift = (e, n)[k]
            ends = np.sort(np.stack([(low + shift - at[k]) / u[k], (high + shift - at[k]) / u[k]]), axis=0)
            lo, hi = np.maximum(lo, ends[0]), np.minimum(hi, ends[1])
        length[name] = np.clip(hi - lo, 0.0, None)
        w = np.array([-u[1], u[0]])
        across[name] = lambda p, w=w, at=at: w[0] * (p[0] + e - at[0]) + w[1] * (p[1] + n - at[1])

    dets = evidence.observation.roads
    middle = {d.instance_id: d.polyline_enu[4] for d in dets}
    uniform = 1.0 / 180.0 / (mech.width_range_m[1] - mech.width_range_m[0])
    states = ("clear", "partial", "hidden")
    weights, by_state = {}, {}
    choices = [[None, *(r for r in names if abs(d.width_m_median / ROWS[r][2] - 1) <= 0.25
                        and abs((d.bearing_deg - ROWS[r][1] + 90) % 180 - 90) < 5.9)]
               if d.width_m_iqr < 1.0 else [None] for d in dets]  # fmt: skip
    for ids in product(*choices):
        taken = [r for r in ids if r]
        if len(set(taken)) < len(taken):
            continue
        base = prior.copy()
        for d, r in zip(dets, ids):
            if r:
                _, bearing, width = ROWS[r]
                base *= norm.pdf(across[r](middle[d.instance_id]), 0, mech.localization_sigma_m)
                base *= norm.pdf((d.bearing_deg - bearing + 90) % 180 - 90, 0, mech.bearing_sigma_deg)
                base *= norm.pdf(d.width_m_median / width - 1, 0, mech.width_rel_sigma) / width / np.maximum(length[r], d.length_m)
        keep = base > 1e-12 * base.max()
        base = base[keep]
        near = {(d.instance_id, k): norm.pdf(across[k](middle[d.instance_id]), 0, mech.piece_sigma_m)[keep]
                / np.maximum(length[k][keep], 1.0) for d in dets for k in names}  # fmt: skip
        for combo in product(states, repeat=len(names)):
            w, rate = base.copy(), {}
            for name, state in zip(names, combo):
                seen = length[name][keep] >= mech.min_visible_m
                outcome = mech.outcomes[state][1 if name in taken else 2]
                p = outcome * math.exp(-mech.piece_rate[state])
                w *= mech.occlusion_rates(ROWS[name][2])[states.index(state)] * np.where(seen, p, 1e-9 if name in taken else 1.0)
                rate[name] = np.where(seen, mech.piece_rate[state], 0.0)
            for d, r in zip(dets, ids):
                if not r:
                    w *= uniform * (mech.fp_road_per_m2 + sum(rate[k] * near[d.instance_id, k] for k in names))
            weights[ids] = weights.get(ids, 0.0) + w.sum()
            by_state[combo[names.index("O")]] = by_state.get(combo[names.index("O")], 0.0) + w.sum()
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}, {k: v / total for k, v in by_state.items()}


@pytest.mark.parametrize("pieces", [True, False])
def test_joint_solution_is_the_models_posterior(pieces):
    evidence = _toy_evidence(pieces)
    ids, occlusion = _brute_force(evidence, MECH)
    solution = solve_slice(evidence, MECH, SolverConfig())
    solved = {}
    for h in solution.hypotheses:
        key = tuple(h.roads.get(d.instance_id, (None,))[0] for d in evidence.observation.roads)
        solved[key] = solved.get(key, 0.0) + h.probability
    for key, p in ids.items():
        assert solved.get(key, 0.0) == pytest.approx(p, abs=0.01), key
    row = solution.occlusion["O"]
    assert row.in_view > 0.95
    for state, p in occlusion.items():
        assert getattr(row, state) == pytest.approx(p, abs=0.02), state


def test_an_occluded_road_settles_the_ids_and_never_moves_the_state():
    with_pieces, without = (solve_slice(_toy_evidence(p), MECH, SolverConfig()) for p in (True, False))
    assert with_pieces.best.roads == {1: ("A1",), 2: ("X",)}
    right = next(h for h in without.hypotheses if h.roads == with_pieces.best.roads)
    assert with_pieces.best.probability > right.probability + 0.2
    np.testing.assert_allclose(with_pieces.state.mean, right.belief.mean, atol=1e-9)
    np.testing.assert_allclose(with_pieces.state.cov, right.belief.cov, atol=1e-9)
    assert set(with_pieces.pieces) == {3, 4}
    # Its hidden state is solved for: two pieces and no clean stretch is what "partial" looks like.
    assert with_pieces.occlusion["O"].partial > 0.9 > without.occlusion["O"].partial
    assert without.occlusion["O"].clear < 0.5 * MECH.occlusion_rates(ROWS["O"][2])[0]  # nothing seen of it


def test_occluded_roads_setting():
    evidence = _toy_evidence()
    ignored = solve_slice(evidence, MECH, SolverConfig(occluded_roads="ignore"))
    assert ignored.pieces == () and ignored.best.probability < 0.9
    localized = solve_slice(evidence, MECH, SolverConfig(occluded_roads="localize"))
    assert localized.best.roads[4] == ("O",)
    assert np.trace(localized.state.cov[:2, :2]) < np.trace(ignored.state.cov[:2, :2])


@pytest.mark.parametrize("mode", MODES)
def test_probabilities_and_terms_add_up(mode):
    solution = solve_slice(_toy_evidence(), MECH, SolverConfig(mode=mode))
    assert solution.mode == mode
    assert sum(h.probability for h in solution.hypotheses) == pytest.approx(1.0)
    for h in solution.hypotheses:
        assert sum(h.terms.values()) == pytest.approx(h.log_weight)
        best = solution.best
        assert h.probability / best.probability == pytest.approx(math.exp(h.log_weight - best.log_weight))
    for row in solution.occlusion.values():
        assert row.clear + row.partial + row.hidden == pytest.approx(1.0)
    assert sum(solution.row_probability(1).values()) <= 1.0 + 1e-9


def test_two_stage_position_is_the_factor_graph_of_its_ids():
    """N5 depends on N4 only through the committed IDs: same IDs, same state, in either mode."""
    joint, split = (solve_slice(_toy_evidence(), MECH, SolverConfig(mode=m)) for m in MODES)
    same = next(h for h in joint.hypotheses if h.roads == split.best.roads)
    np.testing.assert_allclose(split.state.mean, same.belief.mean, atol=1e-9)
    assert np.hypot(*(joint.state.mean[:2] - TRUE_DELTA)) < 1.5


def test_clean_rule():
    good = _detection(1, (0, 0), 30.0, 40.0, 10.0)
    assert is_clean(good, SolverConfig())
    assert not is_clean(_detection(1, (0, 0), 30.0, 12.0, 10.0), SolverConfig())  # too short
    assert not is_clean(_detection(1, (0, 0), 30.0, 40.0, 10.0, iqr=0.4), SolverConfig())  # ragged
    assert not is_clean(replace(good, poor_fit=True), SolverConfig())
    assert is_clean(replace(good, poor_fit=True), SolverConfig(clean=CleanRule(reject_poor_fit=False)))
    assert not is_clean(replace(good, width_samples_m=np.full(3, 10.0)), SolverConfig())


def test_kalman_update_matches_the_closed_form_and_ignores_order():
    rng = np.random.default_rng(0)
    prior = StateBelief(np.zeros(3), np.diag([600.0, 500.0, 0.002]))
    ms = [Measurement(rng.normal(0, 5, k), rng.normal(0, 1, (k, 3)), np.eye(k) * 2.0) for k in (1, 2, 1)]
    belief, log_p = fuse(prior, ms)
    H, z, R = np.vstack([m.H for m in ms]), np.concatenate([m.z for m in ms]), np.eye(4) * 2.0
    info = np.linalg.inv(prior.cov) + H.T @ np.linalg.solve(R, H)
    np.testing.assert_allclose(belief.cov, np.linalg.inv(info), rtol=1e-6)
    np.testing.assert_allclose(belief.mean, np.linalg.solve(info, H.T @ np.linalg.solve(R, z)), rtol=1e-6)
    S = H @ prior.cov @ H.T + R
    assert log_p == pytest.approx(-0.5 * (z @ np.linalg.solve(S, z) + np.linalg.slogdet(2 * np.pi * S)[1]))
    assert fuse(prior, ms[::-1])[1] == pytest.approx(log_p)


def test_belief_nodes_reproduce_the_belief():
    cov = np.array([[400.0, 150.0, 0.1], [150.0, 100.0, 0.05], [0.1, 0.05, 0.002]])
    nodes, w = belief_nodes(StateBelief(np.array([3.0, -2.0, 0.01]), cov), step_m=3.0)
    np.testing.assert_allclose(w @ nodes, [3.0, -2.0, 0.01], atol=1e-9)
    np.testing.assert_allclose(np.cov(nodes[:, :2].T, aweights=w, ddof=0), cov[:2, :2], rtol=0.05)
    assert len(belief_nodes(StateBelief(np.zeros(3), np.eye(3) * 0.01), 3.0)[0]) == 1


def test_prior_and_position_round_trip():
    pose = _toy_evidence().pose
    position, cov = position_enu(prior_belief(pose), pose)
    np.testing.assert_allclose(position, pose.position_enu)
    np.testing.assert_allclose(cov, pose.covariance_enu)


def test_settings_refuse_mistakes():
    assert SolverConfig.from_dict({"mode": "two_stage", "clean": {"min_length_widths": 2.0}}).clean.min_length_widths == 2.0
    for bad in ({"mode": "both"}, {"occluded_roads": "maybe"}, {"solver": 1}, {"clean": {"width": 1}}):
        with pytest.raises(ValueError):
            SolverConfig.from_dict(bad)
    with pytest.raises(ValueError):
        Mechanisms.from_dict({"occlusion_prior": [{"below_m": None, "clear": 0.5, "partial": 0.1, "hidden": 0.1}]})
    even = {"clear": 0.5, "partial": 0.3, "hidden": 0.2}
    for edges in ([], [10.0], [None, 10.0], [12.0, 10.0, None]):
        with pytest.raises(ValueError):
            Mechanisms.from_dict({"occlusion_prior": [{"below_m": e, **even} for e in edges]})


def test_occlusion_prior_is_the_hand_labeled_rates():
    """``params.yaml``'s prior is copied by hand from the summary of the labels; new labels must reach the solver."""
    params = yaml.safe_load((REPO / "params.yaml").read_text(encoding="utf-8"))
    summary = json.loads((REPO / "out/phase3/features/occlusion_summary.json").read_text(encoding="utf-8"))
    mech, edges = Mechanisms.from_dict(params["causal_model"]["mechanisms"]), summary["width_class_edges_m"]
    assert [c.below_m for c in mech.occlusion_prior] == [*edges, None]
    for width in (6.0, float("nan"), *edges, 25.0):  # a width on an edge belongs to the wider class
        group = summary["pooled"][width_class(6.0 if math.isnan(width) else width, tuple(edges))]
        rates = [group["rates"][state]["mean"] for state in OCCLUSION_STATES]
        np.testing.assert_allclose(mech.occlusion_rates(width), rates, atol=0.0101)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("broken", [0.0, 0.5])
def test_simulated_slice(grid_streets, grid_manifest, mode, broken):
    """Real extraction on a rendered frame, prediction off by tens of meters, half the roads broken up."""
    scene = make_scene(grid_streets, grid_manifest, np.random.default_rng(3), broken_share=broken)
    assert np.hypot(*scene.delta) > 15.0
    solution = solve_slice(scene.evidence, MECH, SolverConfig(mode=mode))
    assert np.hypot(*(solution.state.mean[:2] - scene.delta)) < 0.5
    answers = solution.best.roads
    assert len(answers) >= 2
    assert all(set(rows) & scene.street[d] for d, rows in answers.items())
    if mode == "joint":  # the blocks too: the other roads fix the position along each street
        assert all(scene.ids_right(d, rows) for d, rows in answers.items())


def test_params_yaml_settings_load():
    raw = yaml.safe_load((REPO / "params.yaml").read_text(encoding="utf-8"))["causal_model"]
    assert SolverConfig.from_dict(raw["solver"]).mode in MODES
    sets, shared = load_noise_sets(raw, REPO), Mechanisms.from_dict(raw["mechanisms"])
    assert list(sets) == raw["noise_sets"]["use"]
    for mech in sets.values():  # a set changes the noise values and nothing else
        assert {f.name for f in fields(mech) if getattr(mech, f.name) != getattr(shared, f.name)} <= set(NOISE_VALUES)


def test_a_noise_set_must_be_complete(tmp_path):
    raw = yaml.safe_load((REPO / "params.yaml").read_text(encoding="utf-8"))["causal_model"]
    expert, base = raw["noise_sets"]["expert"], raw["mechanisms"]
    (tmp_path / "m.json").write_text(json.dumps({"values": expert | {"legs_exact": 0.5}}))
    loaded = load_noise_sets({"mechanisms": base, "noise_sets": {"use": ["file", "expert"], "expert": expert, "file": "m.json"}}, tmp_path)
    assert (loaded["file"].legs_exact, loaded["expert"].legs_exact) == (0.5, expert["legs_exact"])
    short = {k: v for k, v in expert.items() if k != "legs_exact"}
    for sets, words in (({"use": ["a"], "a": short}, "missing"), ({"use": ["a"], "a": expert | {"min_visible_m": 1.0}}, "not noise"),
                        ({"use": ["b"], "a": expert}, "must name"), ({"use": [], "a": expert}, "must name")):  # fmt: skip
        with pytest.raises(ValueError, match=words):
            load_noise_sets({"mechanisms": base, "noise_sets": sets}, tmp_path)
    with pytest.raises(ValueError, match="belong in"):
        load_noise_sets({"mechanisms": base | {"legs_exact": 0.8}, "noise_sets": {"use": ["a"], "a": expert}}, tmp_path)
