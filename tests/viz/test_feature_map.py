"""V5 review map (csnav.viz.feature_map): geometry lands where Stage A measured it, and the layers say what they show."""

from __future__ import annotations

import numpy as np
import pytest
from rasterio.transform import from_bounds
from scipy import ndimage
from shapely.geometry import LineString, shape
from shapely.ops import unary_union

from csnav.data.ground_truth.labels import PanopticClass
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.geometry.local_frame import LocalFrame
from csnav.segmentation.feature_calibration import (
    TileMeta,
    drop_cut_intersections,
    label_width_records,
    prediction_width_records,
)
from csnav.viz.feature_map import (
    FALSE_POSITIVE_COLOR,
    MISSED_COLOR,
    PIECE_COLOR,
    TICK_COLOR,
    WIDTH_ERROR_BANDS,
    FeatureMapBuilder,
    PredictionInput,
    error_color,
    pixels_to_lonlat,
)
from tests.segmentation.san_jose import real_window
from tests.segmentation.test_feature_calibration import HALF, LAT0, PX, _streets, _tile

GREEN = WIDTH_ERROR_BANDS[0][1]


def _tile_inputs(vintage="v2026", lat0=LAT0, key="t0"):
    tile, transform = _tile(lat0=lat0)
    label = GroundTruthBuilder().rasterize(_streets(lat0=lat0), tile, PX, PX, transform)
    meta = TileMeta(key=f"{vintage}/{key}", vintage=vintage, role="holdout", spatial="test")
    frame, records = label_width_records(meta, label)
    return meta, label, frame, records


def _prediction(meta, label):
    """GT with the first road widened, the last road dropped, and a false-positive blob added."""
    sem, ins = label.semantic.copy(), label.instance.copy()
    roads = [s.instance_id for s in label.segments if s.class_id == int(PanopticClass.ROAD)]
    grow = ndimage.binary_dilation(ins == roads[0], iterations=6) & (sem == 0)
    sem[grow], ins[grow] = PanopticClass.ROAD, roads[0]
    drop = ins == roads[-1]
    sem[drop], ins[drop] = 0, 0
    sem[20:60, 400:500], ins[20:60, 400:500] = PanopticClass.ROAD, 99
    scores = {k: 0.9 for k in range(100)}
    frame, records = prediction_width_records(meta, label, sem, ins, scores)
    return PredictionInput(sem, ins, frame, records, scores), roads


def _features(builder, vintage, layer):
    return getattr(builder._vintages[vintage], layer)


def test_pixels_to_lonlat_uses_pixel_centres():
    tr = from_bounds(-122.0, 37.0, -121.0, 38.0, 10, 10)  # 0.1 deg pixels
    (lon, lat), = pixels_to_lonlat(tr, [[0, 0]])
    assert (lon, lat) == pytest.approx((-121.95, 37.95))


def test_error_color_bands():
    assert error_color(0.05) == GREEN and error_color(-0.05) == GREEN
    assert error_color(0.2) == WIDTH_ERROR_BANDS[1][1]
    assert error_color(-0.6) == WIDTH_ERROR_BANDS[2][1]
    assert error_color(None) == error_color(float("nan")) != GREEN


def test_gt_centerlines_sit_inside_their_roads_and_ticks_span_the_recorded_width():
    """The map's WGS84 geometry is Stage A's pixel geometry, placed and scaled correctly."""
    meta, label, frame, records = _tile_inputs()
    builder = FeatureMapBuilder(max_windows=5, imagery_px=0)
    assert builder.add_window(meta, label, frame, records)
    roads = unary_union([shape(f["geometry"]) for f in _features(builder, "v2026", "gt_mask")])
    feats = _features(builder, "v2026", "gt_features")
    lines = [f for f in feats if f["geometry"]["type"] == "LineString"]
    ticks = [f for f in feats if f["properties"]["color"] == TICK_COLOR]
    assert len(lines) == len(frame.roads) == 3 and len(ticks) == 3
    pixel_deg = 2 * HALF / PX
    for f in lines:
        assert roads.buffer(pixel_deg).contains(LineString(f["geometry"]["coordinates"]))
        assert f["properties"]["color"] == GREEN  # GT pass: extractor within 10 % of the recorded width
    recorded = {r.instance_id: r.recorded_width_m for r in records}
    enu = LocalFrame(origin_lat=LAT0, origin_lon=-121.8863)
    for road, f in zip(frame.roads, ticks):
        lengths = []
        for (lon0, lat0), (lon1, lat1) in f["geometry"]["coordinates"]:
            a, b = enu.to_enu(lat0, lon0), enu.to_enu(lat1, lon1)
            lengths.append(np.hypot(a.east - b.east, a.north - b.north))
        assert np.median(lengths) == pytest.approx(recorded[road.instance_id], rel=0.1)


def test_prediction_layer_marks_false_positives_and_missed_roads():
    meta, label, frame, records = _tile_inputs()
    pred, roads = _prediction(meta, label)
    builder = FeatureMapBuilder(max_windows=5, imagery_px=0)
    builder.add_window(meta, label, frame, records, prediction=pred)
    feats = _features(builder, "v2026", "pred_features")
    fp = [f for f in feats if f["properties"]["color"] == FALSE_POSITIVE_COLOR and f["geometry"]["type"] == "LineString"]
    missed = [f for f in feats if f["properties"]["color"] == MISSED_COLOR and f["properties"].get("dash") == "2 6"]
    assert len(fp) == 1 and "FALSE POSITIVE" in fp[0]["properties"]["info"]
    assert len(missed) == 1 and f"GT road {roads[-1]}" in missed[0]["properties"]["info"]
    widened = next(f for f in feats if f["geometry"]["type"] == "LineString" and f"road {roads[0]}<" in f["properties"]["info"])
    assert widened["properties"]["color"] != GREEN  # the widened road reads as a width error
    counts = builder._vintages["v2026"].counts
    assert counts["false_positive_roads"] == 1 and counts["missed_roads"] == 1


def test_a_piece_of_a_true_road_is_drawn_apart_from_false_positives():
    meta, label, frame, records = _tile_inputs()
    pred, roads = _prediction(meta, label)
    pred.pieces = {99: roads[-1]}
    builder = FeatureMapBuilder(max_windows=5, imagery_px=0)
    builder.add_window(meta, label, frame, records, prediction=pred)
    lines = [f["properties"] for f in _features(builder, "v2026", "pred_features") if f["geometry"]["type"] == "LineString"]
    piece = [p for p in lines if p["color"] == PIECE_COLOR]
    assert len(piece) == 1 and f"PIECE of GT road {roads[-1]}" in piece[0]["info"]
    assert not [p for p in lines if p["color"] == FALSE_POSITIVE_COLOR]
    assert "0 FP, 1 missed, 1 pieces)" in builder.build().get_root().render()


def test_cap_is_per_vintage_and_map_renders_grouped_layers():
    builder = FeatureMapBuilder(max_windows=1, imagery_px=32)
    image = np.full((PX, PX, 3), 90, dtype=np.uint8)
    m1 = _tile_inputs("v2026", key="a")
    assert builder.add_window(*m1, image=image)
    assert not builder.add_window(*_tile_inputs("v2026", lat0=LAT0 + 2 * HALF, key="b"), image=image)
    assert builder.add_window(*_tile_inputs("v2016", key="c"), image=image)
    assert builder.windows == 2
    html = builder.build().get_root().render()
    assert "vintage v2016" in html and "vintage v2026" in html
    assert html.count("data:image/jpeg;base64,") == 2
    assert "groupedLayers" in html or "GroupedLayer" in html


def test_grey_roads_say_why_they_are_not_compared():
    """Grey on the map means "not in V6": the tooltip names the exclusion (default width, too few samples)."""
    import dataclasses

    tile, transform = _tile()
    label = GroundTruthBuilder().rasterize(_streets(), tile, PX, PX, transform)
    roads = [s for s in label.segments if s.class_id == int(PanopticClass.ROAD)]
    fallback = roads[0].instance_id
    label.segments = tuple(dataclasses.replace(s, default_width_used=True) if s.instance_id == fallback else s
                           for s in label.segments)  # fmt: skip
    meta = TileMeta(key="v2026/w", vintage="v2026", role="holdout", spatial="test")
    frame, records = label_width_records(meta, label)

    builder = FeatureMapBuilder(max_windows=1, imagery_px=0, min_width_samples=10**6)
    builder.add_window(meta, label, frame, records)
    lines = [f for f in _features(builder, "v2026", "gt_features") if f["geometry"]["type"] == "LineString"]
    assert lines and all(f["properties"]["color"] == "#9e9e9e" for f in lines)
    tips = [f["properties"]["info"] for f in lines]
    assert sum("CSJ default fallback, not a measured width" in t for t in tips) == 1
    assert sum("min_width_samples" in t for t in tips) == len(tips) - 1

    # With V6's real threshold the measured roads are compared (coloured) again.
    builder = FeatureMapBuilder(max_windows=1, imagery_px=0, min_width_samples=5)
    builder.add_window(meta, label, frame, records)
    lines = [f for f in _features(builder, "v2026", "gt_features") if f["geometry"]["type"] == "LineString"]
    assert sum(f["properties"]["color"] != "#9e9e9e" for f in lines) == len(lines) - 1


def test_reference_layer_is_the_true_geometry():
    w = real_window("skewed_cross")
    meta = TileMeta(key="v2026/w", vintage="v2026", role="holdout", spatial="test")
    frame, records = label_width_records(meta, w.label)
    builder = FeatureMapBuilder(max_windows=1, imagery_px=0)
    builder.add_window(meta, w.label, frame, records, reference=w.reference)
    feats = builder.reference_features(True) + builder.reference_features(False)
    enu = w.reference.frame

    def to_enu(coords):
        return np.array([(p.east, p.north) for p in (enu.to_enu(lat, lon) for lon, lat in coords)])

    road = w.reference.roads[0]
    mine = [f for f in feats if f"REFERENCE road {road.instance_id}<" in f["properties"]["info"]]
    (line,) = [f for f in mine if f["geometry"]["type"] == "LineString"]
    assert road.offset_m(to_enu(line["geometry"]["coordinates"])).max() < 0.01
    (ticks,) = [f for f in mine if f["geometry"]["type"] == "MultiLineString"]
    for tick in ticks["geometry"]["coordinates"]:
        a, b = to_enu(tick)
        across = (b - a) / np.linalg.norm(b - a)
        assert np.linalg.norm(b - a) == pytest.approx(road.width_m, abs=0.01)
        assert abs(across @ road.tangent_at((a + b) / 2)) < 1e-3  # perpendicular on the ground, not in pixels

    junction = w.reference.intersections[0]
    circle = next(f for f in feats if f["geometry"]["type"] == "Polygon")
    radii = np.linalg.norm(to_enu(circle["geometry"]["coordinates"][0]) - junction.center, axis=1)
    assert radii == pytest.approx(junction.radius_m, abs=0.01)  # a true circle about the true centre


def test_cut_intersections_are_in_no_layer():
    """`split_widths` intersection 10 has 17 % of its circle in the window: no extractor could get it right."""
    w = real_window("split_widths")
    meta = TileMeta(key="v2026/w", vintage="v2026", role="holdout", spatial="test")
    frame, records = label_width_records(meta, w.label)
    frame, n_cut = drop_cut_intersections(frame, w.label.transform, w.reference)
    assert n_cut == 1
    builder = FeatureMapBuilder(max_windows=1, imagery_px=0)
    builder.add_window(meta, w.label, frame, records, reference=w.reference)
    shown = builder.reference_features(False) + _features(builder, "v2026", "gt_features")
    tips = " ".join(f["properties"]["info"] for f in shown)
    masks = " ".join(f["properties"]["info"] for f in _features(builder, "v2026", "gt_mask"))
    assert "instance 10<" not in masks and "instance 11<" in masks
    assert "intersection 10<" not in tips and "intersection 11<" in tips and "intersection 12<" in tips


def test_reference_is_one_shared_layer_above_every_vintages_extraction():
    w = real_window("cut_junction")
    builder = FeatureMapBuilder(max_windows=1, imagery_px=0)
    for vintage in ("v2016", "v2026"):
        meta = TileMeta(key=f"{vintage}/block_1_2", vintage=vintage, role="holdout", spatial="test")
        frame, records = label_width_records(meta, w.label)
        builder.add_window(meta, w.label, frame, records, reference=w.reference)
    lines = builder.reference_features(centerlines=True)
    assert len(lines) == len(w.reference.roads)  # same streets in both vintages: drawn once, naming both
    assert all("v2016, v2026" in f["properties"]["info"] for f in lines)

    # Different street geometry in another vintage is kept apart, not hidden behind the first.
    other = real_window("skewed_cross")
    meta = TileMeta(key="v2001/block_1_2", vintage="v2001", role="holdout", spatial="test")
    frame, records = label_width_records(meta, other.label)
    builder.add_window(meta, other.label, frame, records, reference=other.reference)
    assert len(builder.reference_features(True)) == len(w.reference.roads) + len(other.reference.roads)

    fmap = builder.build()
    groups = {c.layer_name: c for c in fmap._children.values() if getattr(c, "layer_name", "").startswith("reference")}
    assert len(groups) == 2 and all(g.show for g in groups.values())
    z = {c.name: c.z_index for c in fmap._children.values() if type(c).__name__ == "CustomPane"}
    assert z["v5refshapes"] < 400 < z["v5reflines"]  # 400: Leaflet's overlay pane, where Stage A is drawn


def test_empty_builder_refuses_to_build():
    with pytest.raises(ValueError):
        FeatureMapBuilder(max_windows=1).build()
