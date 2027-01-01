"""Tests for the coverage-check / level-selection logic in the fetch script.

These exercise ``fetch_service`` (not just the underlying tile-math helpers)
against a synthetic service whose finest level has an astronomically large
tile grid but zero cached coverage - the same shape as the real
DPW_ImageryCached2025 failure this behavior was added to catch. The point
of these tests is to prove that rejecting that level stays cheap (bounded
sample requests, no full-grid materialization) rather than grinding through
millions of tiles as individual 404s.
"""

from __future__ import annotations

import io
import re
import sys
import threading
import time
from pathlib import Path

import pytest
import requests
import responses
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import fetch_historic_imagery as fhi  # noqa: E402
from csnav.data.arcgis.catalog import ArcGISCatalog  # noqa: E402
from csnav.data.arcgis.models import Extent, ServiceRef  # noqa: E402
from csnav.geometry.tile_grid import resolution_3857  # noqa: E402

BASE = "https://example.test/server/rest/services"
SERVICE_URL = f"{BASE}/Imagery/Fake/MapServer"
WMTS_URL = f"{SERVICE_URL}/WMTS/1.0.0/WMTSCapabilities.xml"

# AOI real-world-ish enough that level 23 below covers tens of millions
# of tiles - the exact scenario the coverage check exists to avoid grinding
# through tile-by-tile.
AOI = Extent(xmin=-122.1, ymin=37.2, xmax=-121.7, ymax=37.5, wkid=4326)


def _tile_info_json(*levels):
    return {
        "capabilities": "Map,Query,TilesOnly",
        "tileInfo": {
            "rows": 256, "cols": 256, "format": "PNG",
            "origin": {"x": -20037508.342787, "y": 20037508.342787},
            "spatialReference": {"wkid": 3857},
            "lods": [{"level": level, "resolution": resolution_3857(level), "scale": 1.0} for level in levels],
        },
    }


# Resolutions are the real ones: the fetch refuses a service on another grid,
# because a stored tile's position comes from its name alone.
# level 23: ~0.02 units/px -> tens of millions of tiles across AOI, none cached.
# level 3: ~20000 units/px -> a single tile across AOI, cached.
HUGE_REJECTED_LEVEL = 23
COVERED_LEVEL = 3
METADATA_HUGE_REJECT = _tile_info_json(COVERED_LEVEL, HUGE_REJECTED_LEVEL)

# level 11: ~76 units/px -> a handful of tiles across AOI, none cached - small
# enough to fully enumerate quickly, for the tests that deliberately bypass
# the coverage check and so *do* materialize the full grid for that level.
SMALL_REJECTED_LEVEL = 11
METADATA_SMALL_REJECT = _tile_info_json(COVERED_LEVEL, SMALL_REJECTED_LEVEL)


def _image_bytes(fmt: str = "PNG", size: int = 256) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (1, 2, 3)).save(buf, format=fmt)
    return buf.getvalue()


def _mock_common(metadata: dict) -> None:
    responses.add(responses.GET, SERVICE_URL, json=metadata)
    responses.add(responses.GET, WMTS_URL, status=404)


def _calls_for_level(level: int) -> list:
    prefix = f"{SERVICE_URL}/tile/{level}/"
    return [c for c in responses.calls if c.request.url.startswith(prefix)]


def _ref() -> ServiceRef:
    return ServiceRef(folder="Imagery", name="Fake", service_type="MapServer")


@responses.activate
def test_auto_detect_skips_huge_uncovered_level_without_full_scan(tmp_path):
    _mock_common(METADATA_HUGE_REJECT)
    responses.add(responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/{HUGE_REJECTED_LEVEL}/.*"), status=404)
    responses.add(
        responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/{COVERED_LEVEL}/.*"),
        body=_image_bytes(), status=200,
    )

    catalog = ArcGISCatalog(base_url=BASE)
    written = fhi.fetch_service(_ref(), catalog, AOI, tmp_path, level=None, coverage_sample_size=10)

    assert written == 1
    tiles = list(tmp_path.rglob(f"{COVERED_LEVEL}_*.png"))
    assert len(tiles) == 1

    # The rejected level's grid is far too large to enumerate - only the
    # bounded sample should ever have been requested.
    rejected_calls = _calls_for_level(HUGE_REJECTED_LEVEL)
    assert 0 < len(rejected_calls) <= 10


@responses.activate
def test_explicit_level_with_no_coverage_fails_fast(tmp_path):
    _mock_common(METADATA_HUGE_REJECT)
    responses.add(responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/{HUGE_REJECTED_LEVEL}/.*"), status=404)

    catalog = ArcGISCatalog(base_url=BASE)
    written = fhi.fetch_service(
        _ref(), catalog, AOI, tmp_path, level=HUGE_REJECTED_LEVEL, coverage_sample_size=10,
    )

    assert written == 0
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []
    rejected_calls = _calls_for_level(HUGE_REJECTED_LEVEL)
    assert 0 < len(rejected_calls) <= 10


@responses.activate
def test_skip_coverage_check_forces_explicit_level_through(tmp_path):
    _mock_common(METADATA_SMALL_REJECT)
    responses.add(responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/{SMALL_REJECTED_LEVEL}/.*"), status=404)

    catalog = ArcGISCatalog(base_url=BASE)
    written = fhi.fetch_service(
        _ref(), catalog, AOI, tmp_path, level=SMALL_REJECTED_LEVEL,
        coverage_sample_size=10, skip_coverage_check=True,
    )

    # Every tile in the (small) grid was actually attempted, not short-circuited.
    assert written == 0
    total_grid_calls = _calls_for_level(SMALL_REJECTED_LEVEL)
    assert len(total_grid_calls) >= 4


@responses.activate
def test_skip_coverage_check_without_level_uses_finest(tmp_path):
    _mock_common(METADATA_SMALL_REJECT)
    responses.add(responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/{SMALL_REJECTED_LEVEL}/.*"), status=404)

    catalog = ArcGISCatalog(base_url=BASE)
    written = fhi.fetch_service(
        _ref(), catalog, AOI, tmp_path, level=None,
        coverage_sample_size=10, skip_coverage_check=True,
    )

    assert written == 0
    # Landed on the finest level (11), not the coverage-having coarser one (3).
    assert _calls_for_level(SMALL_REJECTED_LEVEL)
    assert _calls_for_level(COVERED_LEVEL) == []


@responses.activate
def test_resume_skips_tiles_already_on_disk(tmp_path):
    # Pin to the covered level directly (rather than level=None) so this
    # test isn't entangled with the huge-level auto-detect scan - it's
    # testing resume behavior, not level selection.
    _mock_common(METADATA_HUGE_REJECT)
    responses.add(
        responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/{COVERED_LEVEL}/.*"),
        body=_image_bytes(), status=200,
    )

    catalog = ArcGISCatalog(base_url=BASE)
    first = fhi.fetch_service(_ref(), catalog, AOI, tmp_path, level=COVERED_LEVEL, coverage_sample_size=10)
    assert first == 1

    responses.calls.reset()
    second = fhi.fetch_service(_ref(), catalog, AOI, tmp_path, level=COVERED_LEVEL, coverage_sample_size=10)

    assert second == 0  # nothing new written - already on disk
    # The covered level's grid is a single tile here, so the preflight
    # coverage probe (which runs regardless of what's already on disk) is
    # the only request - the main download loop skips it before ever
    # calling fetch_tile_auto again.
    assert len(_calls_for_level(COVERED_LEVEL)) == 1


@responses.activate
def test_levels_map_pins_this_service_to_its_own_entry(tmp_path):
    # COVERED_LEVEL (3) is what `level=None` auto-detect would land on
    # anyway, since it's the only level with real coverage in
    # METADATA_SMALL_REJECT - pin the map to SMALL_REJECTED_LEVEL (11)
    # instead, with coverage mocked there too, so tiles written at 11 (not
    # 3) can only mean the map's value drove target_level, not the
    # auto-detect fallback.
    _mock_common(METADATA_SMALL_REJECT)
    responses.add(
        responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/{SMALL_REJECTED_LEVEL}/.*"),
        body=_image_bytes(), status=200,
    )

    catalog = ArcGISCatalog(base_url=BASE)
    written = fhi.fetch_service(
        _ref(), catalog, AOI, tmp_path, level=None,
        coverage_sample_size=10, levels_map={"Fake": SMALL_REJECTED_LEVEL},
    )

    tiles = list(tmp_path.rglob(f"{SMALL_REJECTED_LEVEL}_*.png"))
    assert written == len(tiles) > 0
    assert _calls_for_level(COVERED_LEVEL) == []  # never touched the auto-detect candidate


@responses.activate
def test_levels_map_falls_back_to_auto_detect_when_service_missing(tmp_path):
    _mock_common(METADATA_HUGE_REJECT)
    responses.add(responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/{HUGE_REJECTED_LEVEL}/.*"), status=404)
    responses.add(
        responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/{COVERED_LEVEL}/.*"),
        body=_image_bytes(), status=200,
    )

    catalog = ArcGISCatalog(base_url=BASE)
    written = fhi.fetch_service(
        _ref(), catalog, AOI, tmp_path, level=None, coverage_sample_size=10,
        levels_map={"SomeOtherService": 21},  # "Fake" (this service's ref.name) isn't in the map
    )

    assert written == 1
    tiles = list(tmp_path.rglob(f"{COVERED_LEVEL}_*.png"))
    assert len(tiles) == 1


# --- what is stored ------------------------------------------------------------------------------------------


@pytest.fixture
def waits(monkeypatch) -> list[float]:
    """The seconds the script would have waited between tries; nothing really sleeps."""
    seconds: list[float] = []
    monkeypatch.setattr(fhi.time, "sleep", seconds.append)
    return seconds


def _files(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in tmp_path.rglob("*") if p.is_file())


def _fetch_covered(tmp_path: Path, **kwargs) -> int:
    """Fetch the one tile of `COVERED_LEVEL`, without the probe so that every request is the download's own."""
    return fhi.fetch_service(_ref(), ArcGISCatalog(base_url=BASE), AOI, tmp_path, level=COVERED_LEVEL,
                             skip_coverage_check=True, **kwargs)  # fmt: skip


def _mock_tile(**reply) -> None:
    responses.add(responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/{COVERED_LEVEL}/.*"), **reply)


@responses.activate
@pytest.mark.parametrize(("fmt", "suffix"), [("JPEG", ".jpg"), ("PNG", ".png")])
def test_the_servers_bytes_are_stored_unchanged_under_the_suffix_of_their_content(tmp_path, fmt, suffix):
    _mock_common(METADATA_HUGE_REJECT)
    # The metadata says PNG and so does this header: neither decides.
    _mock_tile(body=_image_bytes(fmt), content_type="image/png")
    assert _fetch_covered(tmp_path) == 1
    (path,) = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert path.parent.name == "Fake" and re.fullmatch(rf"3_\d+_\d+\{suffix}", path.name)
    assert path.read_bytes() == _image_bytes(fmt)


@responses.activate
@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_resume_recognizes_either_format(tmp_path, fmt):
    _mock_common(METADATA_HUGE_REJECT)
    _mock_tile(body=_image_bytes(fmt))
    assert _fetch_covered(tmp_path) == 1
    assert _fetch_covered(tmp_path) == 0
    assert len(_calls_for_level(COVERED_LEVEL)) == 1


@responses.activate
def test_overwrite_leaves_one_file_when_the_format_changes(tmp_path):
    _mock_common(METADATA_HUGE_REJECT)
    _mock_tile(body=_image_bytes("JPEG"))
    _mock_tile(body=_image_bytes("PNG"))
    _fetch_covered(tmp_path)
    assert _fetch_covered(tmp_path, overwrite=True) == 1
    (name,) = _files(tmp_path)
    assert name.endswith(".png")


@responses.activate
def test_a_404_is_a_missing_tile_and_is_not_retried(tmp_path, waits):
    _mock_common(METADATA_HUGE_REJECT)
    _mock_tile(status=404)
    assert _fetch_covered(tmp_path) == 0
    assert _files(tmp_path) == [] and waits == []
    assert len(_calls_for_level(COVERED_LEVEL)) == 1


@responses.activate
def test_a_passing_error_is_retried_with_growing_waits(tmp_path, waits):
    _mock_common(METADATA_HUGE_REJECT)
    _mock_tile(status=503)
    _mock_tile(body=requests.ConnectionError("reset"))
    _mock_tile(status=429, headers={"Retry-After": "30"})
    _mock_tile(body=_image_bytes())
    assert _fetch_covered(tmp_path) == 1
    assert len(waits) == 3 and waits[0] < waits[1] < waits[2] and waits[2] == 30.0
    assert len(_files(tmp_path)) == 1


@responses.activate
@pytest.mark.parametrize(
    "reply",
    [
        {"status": 500},
        {"status": 403},
        {"body": requests.ConnectionError("reset")},
        {"json": {"error": {"code": 498, "message": "Invalid token"}}},  # ArcGIS sends errors with status 200
        {"body": _image_bytes()[:200]},
        {"body": _image_bytes(size=2)},
    ],
    ids=["500", "403", "connection", "error-page", "truncated", "wrong-size"],
)
def test_nothing_is_left_behind_by_a_tile_that_fails(tmp_path, waits, reply):
    _mock_common(METADATA_HUGE_REJECT)
    _mock_tile(**reply)
    assert _fetch_covered(tmp_path) == 0
    assert _files(tmp_path) == []
    assert len(_calls_for_level(COVERED_LEVEL)) <= fhi.MAX_ATTEMPTS


@responses.activate
def test_no_part_file_survives_a_failed_write(tmp_path, monkeypatch):
    _mock_common(METADATA_HUGE_REJECT)
    _mock_tile(body=_image_bytes())

    def full_disk(self, target):
        assert self.suffix == ".part" and self.exists()
        raise OSError("no space left on device")

    monkeypatch.setattr(Path, "replace", full_disk)
    with pytest.raises(OSError, match="no space"):
        _fetch_covered(tmp_path)
    assert _files(tmp_path) == []


@responses.activate
def test_a_service_on_another_grid_is_refused(tmp_path):
    metadata = _tile_info_json(COVERED_LEVEL)
    metadata["tileInfo"]["origin"]["x"] += 1000.0  # EPSG:3857 meters; 0.05 px at this level
    _mock_common(metadata)
    with pytest.raises(ValueError, match="px away"):
        _fetch_covered(tmp_path)


# --- parallel downloads --------------------------------------------------------------------------------------


@responses.activate
def test_workers_fetch_the_same_tiles_as_one(tmp_path):
    _mock_common(METADATA_SMALL_REJECT)
    responses.add(responses.GET, re.compile(rf"{re.escape(SERVICE_URL)}/tile/.*"), body=_image_bytes())
    for workers in (1, 4):
        fhi.fetch_service(_ref(), ArcGISCatalog(base_url=BASE), AOI, tmp_path / str(workers),
                          level=SMALL_REJECTED_LEVEL, workers=workers)  # fmt: skip
    assert _files(tmp_path / "1") == _files(tmp_path / "4")
    assert len(_files(tmp_path / "4")) >= 4


def test_downloads_in_flight_are_bounded_and_tiles_are_not_read_ahead():
    lock, running, most, taken = threading.Lock(), 0, 0, 0

    def tiles():
        nonlocal taken
        for k in range(200):
            taken += 1
            yield k

    def fetch(k):
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.001)
        with lock:
            running -= 1
        return k

    done = 0
    for _ in fhi._in_parallel(fetch, tiles(), workers=3):
        done += 1
        assert taken - done <= 6
    assert done == 200 and 1 < most <= 3


def test_a_pinned_archive_is_never_fetched_into(tmp_path, monkeypatch, capsys):
    (tmp_path / "dpw_imagery.dvc").write_text("outs: []\n")
    monkeypatch.setattr(sys, "argv", ["fetch", "--bbox", "0", "0", "1", "1", "--output-dir", str(tmp_path / "dpw_imagery")])
    with pytest.raises(SystemExit):
        fhi.main()
    assert "pinned archive" in capsys.readouterr().err
    assert not (tmp_path / "dpw_imagery").exists()
