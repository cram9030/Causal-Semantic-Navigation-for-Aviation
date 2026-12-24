"""Vertical datum: NAVD88 orthometric heights -> heights above the WGS84 ellipsoid.

Every height this codebase stores or reasons with is **meters above the WGS84
ellipsoid** (`csnav.geometry.local_frame`, waypoints, simulated states). The
ground elevation source, USGS 3DEP (`csnav.data.lidar`), serves something
else: **NAVD88 orthometric heights** in meters, i.e. height above the geoid
("above sea level"). In San José the geoid lies ~32.6 m *below* the
ellipsoid, so subtracting a raw 3DEP value from an ellipsoidal aircraft
height understates AGL by ~33 m. Converting is two steps, both done by PROJ
through pyproj, never by a hand-written offset:

1. **Geoid** - NAVD88 height -> NAD83(2011) ellipsoidal height, with NGS's
   GEOID18 hybrid geoid grid (``us_noaa_g2018u0.tif``; EPSG operation
   "NAD83(2011) to NAVD88 height (3)"). ``h = H + N``, ``N`` ~ -32.6 m here.
2. **Frame** - NAD83(2011) -> the configured WGS84 realization (default
   WGS 84 (G2296), EPSG:10605), through PROJ's time-dependent 14-parameter
   Helmert chain via ITRF2020. Worth ~-0.5 m in height in San José. It needs
   a coordinate epoch (decimal year).

Why this module checks what PROJ picked: when a grid is missing, pyproj does
not fail - it quietly falls back to a "ballpark" vertical transformation that
returns the height **unchanged** (and the same happens with ``only_best`` /
``errcheck``). Each step here is therefore built with ``allow_ballpark=False``
and the geoid step must name the GEOID18 grid, or construction raises
`VerticalDatumError` with the command that installs the grid
(``uv run pyproj sync --file us_noaa_g2018u0``).

The frame step has the same trap one level up. ``EPSG:4979`` ("WGS 84") is
the WGS 84 *datum ensemble*, not a realization, and PROJ reaches it from
NAD83(2011) with "NAD83(2011) to WGS 84 (1)": a null transformation of 2 m
stated accuracy that silently drops the ~0.5 m shift. A datum-ensemble target
is therefore refused, and so is any frame step PROJ rates worse than
`MAX_FRAME_ACCURACY_M` (or does not rate at all).

Horizontal position: inputs are lon/lat in decimal degrees as stored here
(EPSG:4326). They are fed to both steps as NAD83(2011) coordinates; the
~1.5 m horizontal difference between the two frames changes the geoid value
by well under a millimetre. Only the converted *height* is returned.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from pyproj import CRS
from pyproj.exceptions import ProjError
from pyproj.transformer import Transformer, TransformerGroup

#: NAD83(2011) + NAVD88 height: the compound CRS 3DEP elevations are in.
NAVD88_COMPOUND_CRS = "EPSG:6318+5703"
#: NAD83(2011) geographic 3D: the result of the geoid step.
NAD83_2011_3D_CRS = "EPSG:6319"
#: NGS GEOID18 (CONUS) grid, as PROJ's grid catalogue names it.
GEOID18_GRID = "us_noaa_g2018u0.tif"
#: How to install the grid into PROJ's user data directory.
GEOID18_INSTALL_HINT = "uv run pyproj sync --file us_noaa_g2018u0"
#: Worst stated accuracy (m) accepted for the NAD83(2011) -> WGS84 step. The
#: Helmert chains to WGS 84 realizations are rated 0.01 m; a null transform is
#: rated 2 m, and a step of unknown accuracy is refused too.
MAX_FRAME_ACCURACY_M = 0.1


class VerticalDatumError(RuntimeError):
    """A vertical datum conversion cannot be built exactly (missing grid, wrong CRS)."""


@dataclass(frozen=True)
class VerticalDatumConfig:
    """Where ellipsoidal heights are expressed.

    ``target_crs`` must be a geographic 3D CRS of a WGS84 *realization*, e.g.
    ``EPSG:10605`` = WGS 84 (G2296); the datum ensemble ``EPSG:4979`` is
    refused (module docstring). ``epoch`` is the
    coordinate epoch in decimal years for the time-dependent NAD83(2011) ->
    WGS84 step (affects heights at the centimetre level over decades).
    """

    target_crs: str = "EPSG:10605"
    epoch: float = 2026.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> VerticalDatumConfig:
        """Build from the ``vertical_datum`` block of ``params.yaml``; unknown keys are rejected."""
        raw = dict(raw or {})
        unknown = set(raw) - {"target_crs", "epoch"}
        if unknown:
            raise ValueError(f"unknown vertical_datum keys: {sorted(unknown)}")
        return cls(**{k: (float(v) if k == "epoch" else str(v)) for k, v in raw.items()})


def _operation_grids(transformer: Transformer) -> set[str]:
    return {g.short_name for op in (transformer.operations or ()) for g in op.grids}


def _exact_transformer(
    source: str, target: str, *, required_grid: str | None = None, max_accuracy_m: float | None = None
) -> Transformer:
    """The best non-ballpark operation from ``source`` to ``target`` (lon/lat order), or raise.

    ``max_accuracy_m`` (meters), when given, also refuses an operation whose
    stated accuracy is worse than that or unknown (PROJ reports -1).
    """
    group = TransformerGroup(source, target, always_xy=True, allow_ballpark=False)
    missing = [op.name for op in group.unavailable_operations]
    if not group.transformers:
        hint = f" Install the grid: `{GEOID18_INSTALL_HINT}`." if required_grid else ""
        raise VerticalDatumError(
            f"no exact transformation {source} -> {target} is available (unavailable: {missing}).{hint}"
        )
    best = group.transformers[0]
    if required_grid is not None and required_grid not in _operation_grids(best):
        raise VerticalDatumError(
            f"{source} -> {target} would use {best.description!r}, not the {required_grid} grid "
            f"(unavailable: {missing}). Install the grid: `{GEOID18_INSTALL_HINT}`."
        )
    if max_accuracy_m is not None and not 0.0 <= best.accuracy <= max_accuracy_m:
        stated = "unknown" if best.accuracy < 0 else f"{best.accuracy} m"
        raise VerticalDatumError(
            f"{source} -> {target} would use {best.description!r}, of {stated} accuracy "
            f"(at most {max_accuracy_m} m accepted): the height would not be converted exactly"
        )
    return best


class Navd88ToWgs84:
    """Converts NAVD88 orthometric heights to heights above the WGS84 ellipsoid.

    Construction builds and checks both PROJ steps (see the module docstring)
    and raises `VerticalDatumError` if either is not exact. Instances are
    reusable and accept scalars or equal-length arrays.
    """

    def __init__(self, config: VerticalDatumConfig | None = None) -> None:
        self.config = config or VerticalDatumConfig()
        target = CRS(self.config.target_crs)
        if not target.is_geographic or len(target.axis_info) != 3:
            raise VerticalDatumError(f"{self.config.target_crs} ({target.name}) is not a geographic 3D CRS")
        if target.ellipsoid is None or target.ellipsoid.name != "WGS 84":
            raise VerticalDatumError(f"{self.config.target_crs} ({target.name}) is not on the WGS 84 ellipsoid")
        if target.datum is not None and target.datum.type_name == "Datum Ensemble":
            raise VerticalDatumError(
                f"{self.config.target_crs} ({target.name}) is the WGS 84 datum ensemble, not a realization: PROJ "
                "reaches it from NAD83(2011) with a null transformation that drops the ~0.5 m frame shift. "
                "Use a realization, e.g. EPSG:10605 = WGS 84 (G2296)."
            )
        self.target_name = target.name
        self._geoid = _exact_transformer(NAVD88_COMPOUND_CRS, NAD83_2011_3D_CRS, required_grid=GEOID18_GRID)
        self._frame = _exact_transformer(NAD83_2011_3D_CRS, self.config.target_crs, max_accuracy_m=MAX_FRAME_ACCURACY_M)

    def ellipsoidal_height(self, lon: Any, lat: Any, orthometric_m: Any) -> Any:
        """Height above the WGS84 ellipsoid (m) for NAVD88 height(s) ``orthometric_m`` (m).

        ``lon``/``lat`` in decimal degrees (EPSG:4326), scalars or arrays of one
        shape. Returns a float for scalar input, else an ndarray. Raises
        `VerticalDatumError` where the geoid grid has no coverage.
        """
        scalar = np.ndim(orthometric_m) == 0
        lon_a, lat_a, h_a = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (lon, lat, orthometric_m))
        epoch = np.full_like(h_a, self.config.epoch)
        try:
            x, y, h_nad83 = self._geoid.transform(lon_a, lat_a, h_a, errcheck=True)
            _, _, h_wgs84, _ = self._frame.transform(x, y, h_nad83, epoch, errcheck=True)
        except ProjError as exc:
            raise VerticalDatumError(f"NAVD88 -> {self.target_name} failed (outside GEOID18 coverage?): {exc}") from exc
        h_wgs84 = np.asarray(h_wgs84, dtype=float)
        return float(h_wgs84[0]) if scalar else h_wgs84


@runtime_checkable
class EllipsoidalGround(Protocol):
    """A ground surface that reports heights above the WGS84 ellipsoid.

    The only kind of ground model AGL and camera geometry accept, so an
    orthometric (NAVD88) lookup cannot be passed where an ellipsoidal one is
    meant: wrap it in `OrthometricGround` first.
    """

    def ellipsoidal_height_m(self, lon: float, lat: float) -> float | None:
        """Ground height above the WGS84 ellipsoid (m) at ``lon``/``lat`` (degrees), ``None`` if unknown."""
        ...


class OrthometricGround:
    """`EllipsoidalGround` over a NAVD88 point lookup (e.g. 3DEP), converted with `Navd88ToWgs84`.

    ``orthometric_at(lon, lat)`` returns NAVD88 height in meters or ``None``
    where its source has no data; ``None`` passes through unchanged.
    """

    def __init__(self, orthometric_at: Callable[[float, float], float | None], converter: Navd88ToWgs84) -> None:
        self._orthometric_at = orthometric_at
        self.converter = converter

    def ellipsoidal_height_m(self, lon: float, lat: float) -> float | None:
        """Ground height above the WGS84 ellipsoid (m) at ``lon``/``lat`` (degrees), ``None`` if unknown."""
        h = self._orthometric_at(lon, lat)
        return None if h is None else self.converter.ellipsoidal_height(lon, lat, h)
