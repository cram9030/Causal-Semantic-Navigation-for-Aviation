import numpy as np
import pytest
import responses
from rasterio.io import MemoryFile

from csnav.data.arcgis.models import Extent
from csnav.data.lidar import (
    DEFAULT_SERVICE_URL,
    LidarElevationClient,
    LidarElevationError,
)

SERVICE_URL = DEFAULT_SERVICE_URL


def _tiny_tiff_bytes(width: int = 2, height: int = 2) -> bytes:
    data = np.array([[10.0, 11.0], [12.0, 13.0]], dtype="float32")
    with MemoryFile() as memfile:
        with memfile.open(driver="GTiff", width=width, height=height, count=1, dtype="float32") as dst:
            dst.write(data, 1)
        return memfile.read()


@responses.activate
def test_identify_returns_elevation_value():
    responses.add(responses.GET, f"{SERVICE_URL}/identify", json={"value": "123.45"})

    client = LidarElevationClient()
    assert client.identify(lon=-121.9, lat=37.3) == pytest.approx(123.45)

    url = responses.calls[0].request.url
    assert "geometryType=esriGeometryPoint" in url
    # Regression test: the point's spatial reference must be embedded in the
    # geometry JSON, not passed as a separate bare `sr` param - the latter is
    # silently ignored by the live service (confirmed against a real
    # request), causing the point to be misinterpreted under the service's
    # native Web Mercator SR instead of EPSG:4326.
    assert "spatialReference" in url
    assert "4326" in url
    assert "&sr=4326" not in url and "?sr=4326" not in url


@responses.activate
def test_identify_returns_none_for_nodata():
    responses.add(responses.GET, f"{SERVICE_URL}/identify", json={"value": "NoData"})

    client = LidarElevationClient()
    assert client.identify(lon=-121.9, lat=37.3) is None


@responses.activate
def test_identify_raises_on_arcgis_error_payload():
    responses.add(responses.GET, f"{SERVICE_URL}/identify", json={"error": {"code": 400, "message": "boom"}})

    client = LidarElevationClient()
    with pytest.raises(LidarElevationError):
        client.identify(lon=-121.9, lat=37.3)


@responses.activate
def test_get_metadata_parses_extent_and_pixel_info():
    responses.add(
        responses.GET,
        SERVICE_URL,
        json={
            "extent": {
                "xmin": -125.0, "ymin": 24.0, "xmax": -66.0, "ymax": 50.0,
                "spatialReference": {"wkid": 4326},
            },
            "pixelSizeX": 1.0,
            "pixelSizeY": 1.0,
            "pixelType": "F32",
        },
    )

    client = LidarElevationClient()
    meta = client.get_metadata()

    assert meta.extent == Extent(xmin=-125.0, ymin=24.0, xmax=-66.0, ymax=50.0, wkid=4326)
    assert meta.pixel_type == "F32"


@responses.activate
def test_read_window_requests_4326_and_returns_georeferenced_tile():
    tiff_bytes = _tiny_tiff_bytes()
    responses.add(responses.GET, f"{SERVICE_URL}/exportImage", body=tiff_bytes, content_type="image/tiff")

    client = LidarElevationClient()
    bbox = Extent(xmin=-122.0, ymin=37.2, xmax=-121.8, ymax=37.4, wkid=4326)
    tile = client.read_window(bbox, width=2, height=2)

    assert tile.crs == "EPSG:4326"
    assert tile.data.shape == (1, 2, 2)
    assert tile.data[0, 0, 0] == pytest.approx(10.0)
    assert tile.transform.c == pytest.approx(bbox.xmin)
    assert tile.transform.f == pytest.approx(bbox.ymax)

    url = responses.calls[0].request.url
    assert "bboxSR=4326" in url
    assert "imageSR=4326" in url


def test_read_window_rejects_non_4326_bbox():
    client = LidarElevationClient()
    bbox = Extent(xmin=0, ymin=0, xmax=1, ymax=1, wkid=3857)
    with pytest.raises(ValueError):
        client.read_window(bbox, width=2, height=2)


def _dem_tile(data, bbox=(-121.9, 37.3, -121.8, 37.4)):
    from rasterio.transform import from_bounds

    from csnav.data.arcgis.reproject import ReprojectedTile

    arr = np.asarray(data, dtype="float32")[None]
    h, w = arr.shape[1:]
    return ReprojectedTile(data=arr, transform=from_bounds(*bbox, w, h), crs="EPSG:4326", width=w, height=h)


def test_write_dem_records_the_vertical_datum_and_dem_raster_reads_it(tmp_path):
    from csnav.data.lidar import DemRaster, write_dem

    path = tmp_path / "dem.tif"
    write_dem(_dem_tile([[10.0, 20.0], [30.0, 40.0]]), path)
    dem = DemRaster.open(path)
    assert dem.tags["VERTICAL_CRS"] == "EPSG:5703"
    assert dem.tags["SOURCE"] == SERVICE_URL
    # Pixel centres sit at lon -121.875/-121.825, lat 37.375/37.325.
    assert dem.orthometric_height_m(-121.875, 37.375) == pytest.approx(10.0)
    assert dem.orthometric_height_m(-121.825, 37.325) == pytest.approx(40.0)
    assert dem.orthometric_height_m(-121.85, 37.35) == pytest.approx(25.0)  # bilinear centre
    assert dem.orthometric_height_m(-121.899, 37.399) == pytest.approx(10.0)  # edge clamps
    assert dem.orthometric_height_m(-121.7, 37.35) is None  # outside


def test_dem_raster_refuses_a_file_without_its_vertical_datum(tmp_path):
    from csnav.data.lidar import DemRaster

    path = tmp_path / "untagged.tif"
    _dem_tile([[10.0]]).to_geotiff(path)
    with pytest.raises(LidarElevationError, match="fetch_lidar"):
        DemRaster.open(path)


def test_dem_raster_treats_nodata_fill_as_missing():
    from rasterio.transform import from_bounds

    from csnav.data.lidar import DemRaster

    dem = DemRaster(np.array([[10.0, -3.4e38], [12.0, 13.0]]), from_bounds(0, 0, 2, 2, 2, 2))
    assert dem.orthometric_height_m(0.5, 1.5) == pytest.approx(10.0)
    assert dem.orthometric_height_m(1.0, 1.0) is None  # bilinear touches the fill
