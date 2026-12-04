"""Shared mechanics for querying an ArcGIS feature layer's ``/query`` endpoint.

Not San Jose-specific: the paginated-bbox-GeoJSON-query shape here
(``resultOffset``/``resultRecordCount`` pagination, ``esriGeometryEnvelope``
bbox, ``outSR`` forced to :data:`csnav.data.arcgis.models.OUTPUT_WKID`,
ArcGIS error-payload detection) is standard ArcGIS Server ``/query``
behavior, not a property of any one city's schema. `csnav.data.arcgis.streets`
and `csnav.data.arcgis.intersections` were each re-implementing this
byte-for-byte (including ``OUTPUT_WKID`` itself and the ``_first_present``
attribute-lookup helper) - this module is the one place that logic now
lives, so a client for a new layer (CSJ's or another city's) reuses it
instead of copy-pasting the HTTP/pagination loop. What genuinely differs
per dataset - field names, layer URLs, which rows count as real features,
and how a feature's geometry is parsed - stays local to each dataset's own
module, since that really is dataset-specific and gains nothing from being
forced into a shared shape here.
"""

from __future__ import annotations

from typing import Any

import requests

from .models import OUTPUT_WKID, Extent

__all__ = [
    "OUTPUT_WKID",
    "ArcGISFeatureLayerClient",
    "fetch_layer_metadata",
    "first_present",
    "query_layer_geojson",
]


def first_present(attributes: dict[str, Any], candidates: tuple[str, ...]) -> Any:
    """The first of ``candidates`` present (and non-empty) in ``attributes``, or ``None``.

    Shared by every CSJ attribute-field lookup (street width/name, street
    master id, intersection name/leg-count/traffic-control) - the live
    schema owns the field names, so this is a lookup list rather than a
    fixed contract; callers get ``None`` when none of ``candidates`` is
    present.
    """
    for key in candidates:
        value = attributes.get(key)
        if value not in (None, ""):
            return value
    return None


def fetch_layer_metadata(
    session: requests.Session, layer_url: str, timeout: float, error_cls: type[Exception]
) -> dict[str, Any]:
    """Raw layer metadata (fields, geometryType, name, ...) as returned by ArcGIS.

    ``error_cls`` is raised (wrapping the ArcGIS error payload) instead of
    a shared exception type, so callers keep their own
    ``CSJStreetsError``/``CSJIntersectionsError``-style error identity.
    """
    resp = session.get(layer_url, params={"f": "json"}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict) and data.get("error"):
        raise error_cls(f"ArcGIS error for {layer_url}: {data['error']}")
    return data


def query_layer_geojson(
    session: requests.Session,
    layer_url: str,
    *,
    where: str,
    out_fields: str,
    bbox: Extent | None,
    timeout: float,
    page_size: int,
    error_cls: type[Exception],
    extra_params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Every raw GeoJSON feature from ``layer_url``'s ``/query`` endpoint, paginated.

    ``bbox`` must already be in EPSG:``OUTPUT_WKID`` (callers building a
    tube envelope should convert it back to WGS84, per
    ``geometry/local_frame.py``, before calling this). Paginates via
    ``resultOffset``/``resultRecordCount`` until the service reports no
    more results, so this is safe to call unbounded against a layer with
    more features than one page can hold. ``extra_params`` lets a caller
    forward a layer-specific query parameter (e.g. CSJ Streets'
    ``historicMoment``) without this function needing to know about it.

    Returns raw GeoJSON feature dicts - parsing them into a dataset's own
    feature type (``StreetSegment``, ``StreetIntersection``, ...) is left to
    the caller, since that parsing is genuinely dataset-specific.
    """
    if bbox is not None and bbox.wkid != OUTPUT_WKID:
        raise ValueError(f"bbox must be EPSG:{OUTPUT_WKID}, got wkid={bbox.wkid}")

    features: list[dict[str, Any]] = []
    offset = 0
    while True:
        params: dict[str, Any] = {
            "f": "geojson",
            "where": where,
            "outFields": out_fields,
            "outSR": OUTPUT_WKID,
            "returnGeometry": "true",
            "resultOffset": offset,
            "resultRecordCount": page_size,
        }
        if extra_params:
            params.update(extra_params)
        if bbox is not None:
            params.update(
                {
                    "geometry": f"{bbox.xmin},{bbox.ymin},{bbox.xmax},{bbox.ymax}",
                    "geometryType": "esriGeometryEnvelope",
                    "inSR": OUTPUT_WKID,
                    "spatialRel": "esriSpatialRelIntersects",
                }
            )

        resp = session.get(f"{layer_url}/query", params=params, timeout=timeout)
        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError as exc:
            raise error_cls(f"non-JSON response from {layer_url}/query") from exc
        if isinstance(data, dict) and data.get("error"):
            raise error_cls(f"ArcGIS error querying {layer_url}: {data['error']}")

        page = data.get("features") or []
        features.extend(page)

        more = data.get("exceededTransferLimit")
        if more is None:
            more = len(page) >= page_size
        if not more or not page:
            break
        offset += len(page)

    return features


class ArcGISFeatureLayerClient:
    """Shared ``__init__``/``get_metadata``/paginated-query plumbing for one ArcGIS feature layer.

    `csnav.data.arcgis.streets.CSJStreetsClient` and
    `csnav.data.arcgis.intersections.CSJIntersectionsClient` mirrored each
    other's constructor and ``get_metadata``/``query`` bodies exactly - this
    is that shared shape, pulled up into a base class instead of two
    hand-kept-in-sync copies. A subclass sets ``error_cls`` (its own
    ``CSJStreetsError``/``CSJIntersectionsError``-style exception, so each
    layer keeps its own error identity) and implements its own ``query()``,
    which should call :meth:`_query_geojson` and parse the raw features into
    its own feature type (``StreetSegment``, ``StreetIntersection``, ...) -
    that parsing is genuinely dataset-specific and does not belong here.
    """

    #: Overridden by each subclass with its own exception type.
    error_cls: type[Exception] = RuntimeError

    def __init__(
        self,
        layer_url: str,
        session: requests.Session | None = None,
        timeout: float = 60.0,
        page_size: int = 2000,
    ) -> None:
        self.layer_url = layer_url.rstrip("/")
        self.session = session or requests.Session()
        self.timeout = timeout
        self.page_size = page_size

    def get_metadata(self) -> dict[str, Any]:
        """Raw layer metadata (fields, geometryType, name, ...) as returned by ArcGIS."""
        return fetch_layer_metadata(self.session, self.layer_url, self.timeout, self.error_cls)

    def _query_geojson(
        self,
        *,
        where: str,
        out_fields: str,
        bbox: Extent | None,
        extra_params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Every raw GeoJSON feature from this layer's ``/query`` endpoint, paginated. See :func:`query_layer_geojson`."""
        return query_layer_geojson(
            self.session, self.layer_url,
            where=where, out_fields=out_fields, bbox=bbox,
            timeout=self.timeout, page_size=self.page_size,
            error_cls=self.error_cls, extra_params=extra_params,
        )
