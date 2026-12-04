import pytest
import requests
import responses

from csnav.data.arcgis.models import Extent
from csnav.data.arcgis.query import (
    OUTPUT_WKID,
    ArcGISFeatureLayerClient,
    fetch_layer_metadata,
    first_present,
    query_layer_geojson,
)

LAYER_URL = "https://example.test/server/rest/services/OPN/OPN_OpenDataService/MapServer/999"


class _Error(RuntimeError):
    pass


def test_first_present_returns_first_non_empty_candidate():
    assert first_present({"B": "value"}, ("A", "B", "C")) == "value"
    assert first_present({"A": "", "B": "value"}, ("A", "B")) == "value"
    assert first_present({}, ("A", "B")) is None


@responses.activate
def test_fetch_layer_metadata_raises_given_error_cls_on_arcgis_error_payload():
    responses.add(responses.GET, LAYER_URL, json={"error": {"message": "layer not found"}})
    with pytest.raises(_Error, match="layer not found"):
        fetch_layer_metadata(requests.Session(), LAYER_URL, timeout=5.0, error_cls=_Error)


def _feature(object_id: int):
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [0.0, 0.0]},
        "properties": {"OBJECTID": object_id},
    }


@responses.activate
def test_query_layer_geojson_paginates_until_no_more_results():
    page_size = 2
    responses.add(
        responses.GET,
        f"{LAYER_URL}/query",
        json={"features": [_feature(1), _feature(2)], "exceededTransferLimit": True},
    )
    responses.add(
        responses.GET,
        f"{LAYER_URL}/query",
        json={"features": [_feature(3)]},
    )

    features = query_layer_geojson(
        requests.Session(), LAYER_URL,
        where="1=1", out_fields="*", bbox=None,
        timeout=5.0, page_size=page_size, error_cls=_Error,
    )

    assert [f["properties"]["OBJECTID"] for f in features] == [1, 2, 3]
    assert len(responses.calls) == 2


@responses.activate
def test_query_layer_geojson_forwards_extra_params():
    responses.add(responses.GET, f"{LAYER_URL}/query", json={"features": [_feature(1)]})

    query_layer_geojson(
        requests.Session(), LAYER_URL,
        where="1=1", out_fields="*", bbox=None,
        timeout=5.0, page_size=100, error_cls=_Error,
        extra_params={"historicMoment": 12345},
    )

    assert responses.calls[0].request.params["historicMoment"] == "12345"


def test_query_layer_geojson_rejects_a_bbox_in_the_wrong_wkid():
    bbox = Extent(xmin=0, ymin=0, xmax=1, ymax=1, wkid=3857)
    with pytest.raises(ValueError, match=f"EPSG:{OUTPUT_WKID}"):
        query_layer_geojson(
            requests.Session(), LAYER_URL,
            where="1=1", out_fields="*", bbox=bbox,
            timeout=5.0, page_size=100, error_cls=_Error,
        )


@responses.activate
def test_query_layer_geojson_raises_given_error_cls_on_arcgis_error_payload():
    responses.add(responses.GET, f"{LAYER_URL}/query", json={"error": {"message": "bad where clause"}})
    with pytest.raises(_Error, match="bad where clause"):
        query_layer_geojson(
            requests.Session(), LAYER_URL,
            where="bogus", out_fields="*", bbox=None,
            timeout=5.0, page_size=100, error_cls=_Error,
        )


class _DummyClient(ArcGISFeatureLayerClient):
    error_cls = _Error


def test_arcgis_feature_layer_client_subclass_wires_constructor_and_error_cls():
    client = _DummyClient(f"{LAYER_URL}/", timeout=10.0, page_size=50)
    assert client.layer_url == LAYER_URL  # trailing slash stripped
    assert client.timeout == 10.0
    assert client.page_size == 50
    assert client.error_cls is _Error


@responses.activate
def test_arcgis_feature_layer_client_get_metadata_uses_subclass_error_cls():
    responses.add(responses.GET, LAYER_URL, json={"error": {"message": "layer not found"}})
    client = _DummyClient(LAYER_URL)
    with pytest.raises(_Error, match="layer not found"):
        client.get_metadata()


@responses.activate
def test_arcgis_feature_layer_client_query_geojson_uses_subclass_wiring():
    responses.add(responses.GET, f"{LAYER_URL}/query", json={"features": [_feature(1)]})
    client = _DummyClient(LAYER_URL, page_size=10)

    features = client._query_geojson(where="1=1", out_fields="*", bbox=None)

    assert [f["properties"]["OBJECTID"] for f in features] == [1]
    assert responses.calls[0].request.params["resultRecordCount"] == "10"
