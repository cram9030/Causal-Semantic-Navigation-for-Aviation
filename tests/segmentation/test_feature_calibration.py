"""Stage A closed loop on Phase 2 ground-truth labels, and the streaming width calibration (V6).

The labels come from the real `GroundTruthBuilder` on a degree-square tile,
so its pixels are deliberately *not* square in meters (cos(latitude)): an
east-west and a north-south road of the same recorded width span different
pixel counts, and only the across-road scale (`perpendicular_scale_m`)
recovers both.
"""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
from rasterio.transform import from_bounds

from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.streets import StreetSegment
from csnav.data.ground_truth.labels import PanopticClass
from csnav.data.ground_truth.rasterize import GroundTruthBuilder
from csnav.segmentation.feature_calibration import (
    CSV_FIELDS,
    TileMeta,
    WidthCalibrationSummary,
    WidthRecordWriter,
    gsd_band,
    iter_label_width_records,
    label_width_records,
    perpendicular_scale_m,
    pixel_jacobian_enu,
    prediction_width_records,
)
from csnav.trajectory.coverage import TileRef

LAT0, LON0 = 37.3382, -121.8863
HALF = 0.0003  # degrees -> ~66.6 m N-S x ~53.0 m E-W
PX = 512
FT = 0.3048


def _tile(lat0=LAT0, lon0=LON0):
    bounds = Extent(xmin=lon0 - HALF, ymin=lat0 - HALF, xmax=lon0 + HALF, ymax=lat0 + HALF)
    tile = TileRef(level=21, row=1, col=1, bounds=bounds)
    return tile, from_bounds(bounds.xmin, bounds.ymin, bounds.xmax, bounds.ymax, PX, PX)


def _streets(lat0=LAT0, lon0=LON0, diagonal=True):
    streets = [
        StreetSegment(
            object_id=1,
            parts=(((lon0 - 2 * HALF, lat0 + 0.4 * HALF), (lon0 + 2 * HALF, lat0 + 0.4 * HALF)),),
            attributes={"WIDTH": 40.0, "STREETNAME": "East-West St"},
        ),
        StreetSegment(
            object_id=2,
            parts=(((lon0 - 0.3 * HALF, lat0 - 2 * HALF), (lon0 - 0.3 * HALF, lat0 + 2 * HALF)),),
            attributes={"WIDTH": 30.0, "STREETNAME": "North-South Ave"},
        ),
    ]
    if diagonal:
        streets.append(
            StreetSegment(
                object_id=3,
                parts=(((lon0 + 0.2 * HALF, lat0 - 0.95 * HALF), (lon0 + 0.95 * HALF, lat0 - 0.2 * HALF)),),
                attributes={"WIDTH": 36.0, "STREETNAME": "Diagonal Way"},
            )
        )
    return streets


def _label(**kw):
    tile, transform = _tile(**{k: v for k, v in kw.items() if k in ("lat0", "lon0")})
    return GroundTruthBuilder().rasterize(_streets(**kw), tile, PX, PX, transform)


def test_pixel_jacobian_matches_degree_grid_scale():
    _, transform = _tile()
    jac = pixel_jacobian_enu(transform, (PX, PX))
    m_per_deg_lat = 111_000.0
    m_per_deg_lon = 111_000.0 * math.cos(math.radians(LAT0))
    # +u is east, +v is south; pixels are non-square in meters.
    assert jac[0, 0] == pytest.approx(2 * HALF / PX * m_per_deg_lon, rel=0.01)
    assert jac[1, 1] == pytest.approx(-2 * HALF / PX * m_per_deg_lat, rel=0.01)
    assert abs(jac[1, 0]) < 1e-6 and abs(jac[0, 1]) < 1e-6
    # Across an east-west road (axis +u) the scale is the N-S pixel size, and vice versa.
    assert perpendicular_scale_m(jac, (1.0, 0.0)) == pytest.approx(abs(jac[1, 1]))
    assert perpendicular_scale_m(jac, (0.0, 1.0)) == pytest.approx(abs(jac[0, 0]))


def test_gt_closed_loop_width_matches_recorded_width():
    label = _label()
    frame, records = label_width_records(TileMeta(key="t/0"), label)
    by_name = {r.name: r for r in records}
    assert set(by_name) >= {"East-West St", "North-South Ave", "Diagonal Way"}
    for name, feet in (("East-West St", 40.0), ("North-South Ave", 30.0), ("Diagonal Way", 36.0)):
        rec = by_name[name]
        assert rec.recorded_width_m == pytest.approx(feet * FT)
        # Rasterization quantises each edge to a pixel (~0.1 m here): allow ~2 px.
        assert rec.measured_width_m == pytest.approx(feet * FT, abs=2.5 * rec.scale_m_per_px), name
        assert rec.n_width_samples >= 5
    # The same pixel count means different meters across E-W vs N-S roads.
    assert by_name["East-West St"].scale_m_per_px > by_name["North-South Ave"].scale_m_per_px * 1.15
    # Roads crossing the junction report touching it.
    junctions = [s for s in label.segments if s.class_id == int(PanopticClass.INTERSECTION)]
    assert junctions and by_name["East-West St"].n_intersections >= 1
    assert len(frame.intersections) == len(junctions)


def test_prediction_pass_matches_to_gt_identity():
    label = _label()
    # A "prediction" that is the label with relabelled ids, one road eroded by
    # ~2 px a side, and a false-positive blob.
    from scipy import ndimage

    sem = label.semantic.copy()
    ins = np.zeros_like(label.instance)
    remap = {int(i): 100 + k for k, i in enumerate(np.unique(label.instance)) if i != 0}
    for old, new in remap.items():
        ins[label.instance == old] = new
    ew_id = next(s.instance_id for s in label.segments if s.name == "East-West St")
    ew = label.instance == ew_id
    shrunk = ndimage.binary_erosion(ew, iterations=2)
    sem[ew & ~shrunk] = 0
    ins[ew & ~shrunk] = 0
    sem[10:30, 10:30] = int(PanopticClass.ROAD)
    ins[10:30, 10:30] = 999
    _, records = prediction_width_records(TileMeta(key="t/0"), label, sem, ins, {remap[ew_id]: 0.9})
    by_name = {r.name: r for r in records}
    assert all(r.source == "pred" for r in records)
    assert 999 not in {r.instance_id for r in records}
    ew_rec = by_name["East-West St"]
    assert ew_rec.gt_instance_id == ew_id and ew_rec.score == 0.9 and ew_rec.iou > 0.5
    # Erosion by 2 px a side removes ~4 px of width.
    assert ew_rec.width_px_median == pytest.approx(
        40 * FT / ew_rec.scale_m_per_px - 4.0, abs=2.0
    )


class _SinglePass:
    """An iterable that raises if iterated twice - catches an accidental list()/re-scan of a tile stream."""

    def __init__(self, gen):
        self._gen = gen
        self._used = False

    def __iter__(self):
        if self._used:
            raise AssertionError("tile stream consumed twice")
        self._used = True
        return self._gen


def test_calibration_streams_tiles_once_and_summarises():
    centres = [(LAT0 + 0.002 * i, LON0 + 0.002 * i) for i in range(4)]
    loaded = []

    def tiles():
        for i, (lat, lon) in enumerate(centres):
            loaded.append(i)
            meta = TileMeta(key=f"v/{i}", vintage="v2026" if i % 2 else "v2016", role="holdout", spatial="test")
            yield meta, _label(lat0=lat, lon0=lon, diagonal=False)

    stream = _SinglePass(tiles())
    summary = WidthCalibrationSummary(reservoir_size=3)
    buf = io.StringIO()
    writer = WidthRecordWriter(buf, summary)
    records = iter_label_width_records(stream)
    # Lazy: nothing is loaded until the consumer pulls.
    assert loaded == []
    writer.write(records)
    assert loaded == [0, 1, 2, 3]
    with pytest.raises(AssertionError):
        iter(stream)

    assert writer.rows == 8 and summary.seen == 8
    assert len(summary.reservoir) == 3
    out = summary.to_dict()
    overall = {g["statistic"]: g for g in out["groups"] if g["vintage"] == "all"}
    assert overall["median"]["n"] == 8
    assert abs(overall["median"]["bias"]) < 0.05
    assert out["recommended_statistic"] in ("median", "p75")
    vintages = {g["vintage"] for g in out["groups"]}
    assert {"v2016", "v2026", "all"} <= vintages
    header = buf.getvalue().splitlines()[0].split(",")
    assert tuple(header) == CSV_FIELDS


def test_summary_excludes_default_widths_and_thin_samples():
    label = _label(diagonal=False)
    _, records = label_width_records(TileMeta(key="t"), label)
    rec = records[0]
    from dataclasses import replace

    summary = WidthCalibrationSummary()
    summary.add(replace(rec, default_width_used=True))
    summary.add(replace(rec, n_width_samples=1))
    summary.add(rec)
    assert summary.excluded == {"default_width": 1, "few_samples": 1}
    assert summary.seen == 1


def test_gsd_band_labels():
    edges = (0.05, 0.1, 0.2)
    assert gsd_band(0.01, edges) == "0-0.05"
    assert gsd_band(0.07, edges) == "0.05-0.1"
    assert gsd_band(0.5, edges) == ">=0.2"
