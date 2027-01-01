from __future__ import annotations

import json

import numpy as np
import pytest

from csnav.data.ground_truth.labels import LABEL_SCHEMA_VERSION, PanopticClass, PanopticLabel, SegmentInfo


def _label(tile, transform):
    height, width = 8, 8
    semantic = np.zeros((height, width), dtype=np.uint32)
    instance = np.zeros((height, width), dtype=np.uint32)
    semantic[2:4, 2:6] = int(PanopticClass.ROAD)
    instance[2:4, 2:6] = 1
    semantic[3, 3] = int(PanopticClass.INTERSECTION)
    instance[3, 3] = 2
    segments = (
        SegmentInfo(instance_id=1, class_id=int(PanopticClass.ROAD), segment_id="1", name="First St", width_m=12.0),
        SegmentInfo(instance_id=2, class_id=int(PanopticClass.INTERSECTION), intersection_segment_ids=("1", "2")),
    )
    return PanopticLabel(
        tile=tile, semantic=semantic, instance=instance, transform=transform, crs="EPSG:4326",
        segments=segments, streets_source="test.geojson", imagery_source="test.tif",
    )


def test_shape_mismatch_raises(tile, transform):
    with pytest.raises(ValueError):
        PanopticLabel(
            tile=tile,
            semantic=np.zeros((8, 8), dtype=np.uint32),
            instance=np.zeros((4, 4), dtype=np.uint32),
            transform=transform,
            crs="EPSG:4326",
            segments=(),
        )


def test_save_and_load_round_trips(tmp_path, tile, transform):
    label = _label(tile, transform)
    raster_path, sidecar_path = label.save(tmp_path)

    assert raster_path.name == f"{tile.level}_{tile.row}_{tile.col}.tif"
    assert sidecar_path.name == f"{tile.level}_{tile.row}_{tile.col}.json"

    loaded = PanopticLabel.load(raster_path, sidecar_path)
    assert np.array_equal(loaded.semantic, label.semantic)
    assert np.array_equal(loaded.instance, label.instance)
    assert loaded.segments == label.segments
    assert loaded.tile == label.tile
    assert loaded.streets_source == label.streets_source
    assert loaded.imagery_source == label.imagery_source


def test_load_defaults_sidecar_path_from_raster_path(tmp_path, tile, transform):
    label = _label(tile, transform)
    raster_path, _ = label.save(tmp_path)

    loaded = PanopticLabel.load(raster_path)
    assert loaded.segments == label.segments


def test_load_rejects_mismatched_schema_version(tmp_path, tile, transform):
    label = _label(tile, transform)
    raster_path, sidecar_path = label.save(tmp_path)

    import json

    payload = json.loads(sidecar_path.read_text())
    payload["schema_version"] = LABEL_SCHEMA_VERSION + 1
    sidecar_path.write_text(json.dumps(payload))

    with pytest.raises(ValueError):
        PanopticLabel.load(raster_path, sidecar_path)


def test_segment_info_round_trips_through_dict():
    segment = SegmentInfo(
        instance_id=1, class_id=int(PanopticClass.ROAD), segment_id="42", name="Main St",
        width_m=5.5, default_width_used=True, attributes={"OBJECTID": 42, "STREETNAME": "Main St", "WIDTH": 18.0},
    )
    assert SegmentInfo.from_dict(segment.to_dict()) == segment


def test_save_writes_lossless_deflate_geotiff(tmp_path, tile, transform):
    import rasterio

    label = _label(tile, transform)
    raster_path, _ = label.save(tmp_path)

    with rasterio.open(raster_path) as src:
        assert src.compression is not None and src.compression.value == "DEFLATE"
        assert src.tags(ns="IMAGE_STRUCTURE").get("PREDICTOR") == "2"
        assert src.dtypes == ("uint32", "uint32")
    loaded = PanopticLabel.load(raster_path)
    assert np.array_equal(loaded.semantic, label.semantic)
    assert np.array_equal(loaded.instance, label.instance)


def test_save_replaces_rather_than_writes_through_a_hardlinked_file(tmp_path, tile, transform):
    """Overwriting a label must not modify a DVC-cache file hardlinked to it."""
    import os
    import stat

    label = _label(tile, transform)
    raster_path, sidecar_path = label.save(tmp_path / "ws")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cached = {}
    for path in (raster_path, sidecar_path):
        link = cache_dir / path.name
        os.link(path, link)
        cached[link] = link.read_bytes()
        path.chmod(stat.S_IREAD)  # DVC makes linked outputs read-only

    changed = PanopticLabel(
        tile=label.tile, semantic=np.zeros_like(label.semantic), instance=np.zeros_like(label.instance),
        transform=label.transform, crs=label.crs, segments=(), streets_source="other.geojson",
    )
    changed.save(tmp_path / "ws")

    for link, original in cached.items():
        assert link.read_bytes() == original
    assert not PanopticLabel.load(raster_path).semantic.any()


def test_labels_written_before_sets_were_shared_still_load(tmp_path, tile, transform):
    """Their sidecar names the imagery GeoTIFF the grid was read from; new ones have null there."""
    raster_path, sidecar_path = _label(tile, transform).save(tmp_path)
    raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert raw["imagery_source"] == "test.tif" and raw["schema_version"] == LABEL_SCHEMA_VERSION == 3
    for source in ("data/raw/dpw_imagery/DPW_ImageryCached2025/21_1_2.tif", None):
        sidecar_path.write_text(json.dumps({**raw, "imagery_source": source}), encoding="utf-8")
        assert PanopticLabel.load(raster_path).imagery_source == source
    del raw["imagery_source"]
    sidecar_path.write_text(json.dumps(raw), encoding="utf-8")
    assert PanopticLabel.load(raster_path).imagery_source is None
