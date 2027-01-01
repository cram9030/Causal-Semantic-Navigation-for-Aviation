"""A small made-up slice for trying out and comparing the solvers: three look-alike streets, one that crosses them, one hidden.

`toy_evidence` is the worked example of `docs/phase3_n4_design.md` §4.1.
`scripts/toy_causal_models.py` asks it questions, and the tests check the
solvers on it against a brute-force sum.

Frame: slice ENU, meters, with the predicted position at the origin.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from shapely.affinity import translate
from shapely.geometry import LineString

from csnav.causal_model.config import Mechanisms
from csnav.geometry.camera import Attitude, Camera
from csnav.geometry.fov import FieldOfView
from csnav.geometry.local_frame import LocalFrame
from csnav.scene_graph.expected import ExpectedFeatures, ExpectedIntersection
from csnav.scene_graph.metric import (
    MetricIntersection,
    MetricObservation,
    MetricRoad,
)
from csnav.scene_graph.predict import CHI2_2_95_SQRT, Prediction
from csnav.scene_graph.slice_builder import Candidates, SliceEvidence
from csnav.scene_graph.slice_pose import SlicePose
from csnav.trajectory.manifest import ManifestIntersection, ManifestLandmark
from csnav.trajectory.waypoints import Waypoint

CAM = Camera(FieldOfView(horizontal_deg=60.0, vertical_deg=45.0), image_width_px=640, image_height_px=459)
GROUND_M, HEIGHT_M = 10.0, 260.0  # above the WGS84 ellipsoid
TUBE_M = 60.0


def _prediction() -> Prediction:
    """The aircraft's predicted state, with the isotropic uncertainty of the tube."""
    at, sigma = Waypoint(37.3382, -121.8863, HEIGHT_M), TUBE_M / CHI2_2_95_SQRT
    frame = LocalFrame(at.lat, at.lon)
    return Prediction("toy", 0.0, at, frame.to_enu(at.lat, at.lon, at.height), np.diag([sigma**2, sigma**2, 100.0]), 0.0, sigma, 10.0)


def unit(bearing: float) -> np.ndarray:
    return np.array([math.sin(math.radians(bearing)), math.cos(math.radians(bearing))])


def detection(i: int, middle, bearing: float, length: float, width: float, iqr: float = 0.02) -> MetricRoad:
    line = np.array(middle) + np.linspace(-0.5, 0.5, 9)[:, None] * length * unit(bearing)
    nan2 = np.full(2, np.nan)
    return MetricRoad(i, 1.0, 1, line, line, length, np.full(20, width), width, width, iqr * width, nan2, nan2,
                      bearing % 180, math.nan, False, False, True, iqr > 0.25, ())  # fmt: skip


# Rows as (offset point, bearing, width). A1-A3 are parallel look-alikes 30 m apart; X crosses them; the
# occluded O runs 8 degrees off A.
ROWS = {"A1": ((0.0, 0.0), 150.0, 12.0), "A2": ((26.0, 15.0), 150.0, 12.0), "A3": ((-26.0, -15.0), 150.0, 12.0),
        "X": ((0.0, 5.0), 60.0, 9.0), "O": ((70.0, 40.0), 142.0, 8.0)}  # fmt: skip
TRUE_DELTA = np.array([8.0, -5.0])
# Intersections as (rows meeting there, legs, share under other discs on the map). A2-X is never detected.
JUNCTIONS = ((("A1", "X"), 4, 0.0), (("A2", "X"), 4, 0.0), (("O", "X"), 3, 0.4))


def crossing(a: str, b: str) -> np.ndarray:
    (p, u, _), (q, v, _) = ROWS[a], ROWS[b]
    along = np.linalg.solve(np.column_stack([unit(u), -unit(v)]), np.subtract(q, p))[0]
    return np.array(p) + along * unit(u)


# Rows by street, for the tests that share one: O is on the street of A1, A2 on that of X.
SHARED = {"A1": 1, "O": 1, "A2": 2, "X": 2, "A3": 3}


def toy_evidence(pieces: bool = True, junctions: bool = False, street_of: dict[str, int] | None = None) -> SliceEvidence:
    """The worked example of docs/phase3_n4_design.md §4.1: height known, rows longer than the footprint.

    ``junctions`` adds `JUNCTIONS`, two of them detected: A1-X with its center 3.5 m off, and O-X, which piece 3 touches.
    ``street_of`` puts rows on a common street; by default each has its own.
    """
    hat = _prediction()
    cov = hat.covariance_enu.copy()
    cov[2, 2] = 1e-6
    pose = SlicePose.from_prediction(replace(hat, covariance_enu=cov), CAM, Attitude(0, 0, 0), GROUND_M)
    roads = []
    for name, (at, bearing, width) in ROWS.items():
        attributes = {"STREETMASTERID": street_of[name]} if street_of else {}
        ends = pose.to_wgs84(np.array([np.array(at) + s * 400.0 * unit(bearing) for s in (-1, 1)]))
        roads.append(ExpectedFeatures.for_road(ManifestLandmark(name, (tuple(map(tuple, ends)),), 0.0, width, name, attributes), pose))

    def seen(name, along, off, bearing_error=0.0):
        at, bearing, _ = ROWS[name]
        across = np.array([-unit(bearing)[1], unit(bearing)[0]])
        return np.array(at) + along * unit(bearing) + off * across - TRUE_DELTA, bearing + bearing_error

    dets = [detection(1, *seen("A1", 10.0, 0.4, 0.5), 50.0, 12.3), detection(2, *seen("X", -20.0, -0.3), 45.0, 9.1)]
    if pieces:
        dets += [detection(3, *seen("O", 30.0, 1.5, 9.0), 9.0, 6.0, 0.6), detection(4, *seen("O", -35.0, -2.0), 8.0, 7.4, 0.6)]
    known, found = (), ()
    if junctions:
        at = [crossing(*rows) for rows, _, _ in JUNCTIONS]
        known = tuple(
            ExpectedIntersection(ManifestIntersection(0.0, 0.0, rows, legs), xy, legs, float(np.hypot(*xy)), 7.0, share)
            for xy, (rows, legs, share) in zip(at, JUNCTIONS)
        )
        found = (MetricIntersection(11, 1.0, at[0] - TRUE_DELTA + [3.5, 0.0], 7.0, 4, (), False, False),
                 MetricIntersection(12, 1.0, at[2] - TRUE_DELTA + [0.5, 1.0], 7.0, 4, (), False, False))  # fmt: skip
        if pieces:
            dets[2] = replace(dets[2], intersection_ids=(12,))
    footprint = pose.footprint_enu()
    cands = Candidates(pose, "toy", TUBE_M, footprint, footprint.buffer(TUBE_M), footprint, tuple(roads), known)
    return SliceEvidence(hat, pose, cands, MetricObservation(pose, tuple(dets), found, None))


def rendered_evidence(delta: np.ndarray, seen: dict[str, str], rng: np.random.Generator, mechanisms: Mechanisms) -> SliceEvidence:
    """What would be measured if the aircraft were ``delta`` ``(east, north)`` meters from where it is predicted.

    ``seen``: row -> ``whole``, ``stretch`` or ``none`` (`csnav.causal_model.config.OUTCOMES`), as drawn from a
    causal model of the toy. The measurements get the noise of ``mechanisms``. No pieces, intersections or false detections.
    """
    toy = toy_evidence(pieces=False, street_of=SHARED)
    view = translate(toy.candidates.footprint_enu, *map(float, delta))
    dets = []
    for name, outcome in seen.items():
        at, bearing, width = ROWS[name]
        line = LineString([np.array(at) + s * 400.0 * unit(bearing) for s in (-1, 1)]).intersection(view)
        if outcome == "none" or line.length < mechanisms.min_visible_m:
            continue
        length = line.length if outcome == "whole" else min(45.0, line.length)
        start = rng.uniform(0.0, line.length - length)
        across = np.array([-unit(bearing)[1], unit(bearing)[0]])
        middle = np.array(line.interpolate(start + length / 2.0).coords[0]) + rng.normal(0.0, mechanisms.localization_sigma_m) * across - delta
        turned = bearing + rng.normal(0.0, mechanisms.bearing_sigma_deg)
        dets.append(detection(len(dets) + 1, middle, turned, length, width * (1.0 + rng.normal(0.0, mechanisms.width_rel_sigma))))
    return replace(toy, observation=replace(toy.observation, roads=tuple(dets)))
