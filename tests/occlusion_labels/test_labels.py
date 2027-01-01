"""Labels: covered shares on hand-computed shapes, files that survive a crash, and nothing leaking into training."""

from __future__ import annotations

import ast
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import requests
import responses
import yaml
from shapely.geometry import Polygon, box

from csnav.data.arcgis.client import ArcGISTileClient
from csnav.data.arcgis.streets import StreetSegment, segments_from_geojson
from csnav.data.street_topology import StreetRules
from csnav.geometry import shapes
from csnav.geometry.local_frame import LocalFrame
from csnav.occlusion_labels.config import OcclusionLabelConfig
from csnav.occlusion_labels.rows import StreetIndex, window_rows
from csnav.occlusion_labels.sampler import PlannedWindow, Sampler, plan_windows
from csnav.occlusion_labels.storage import LabeledWindow, LabelStore, WindowLabel, new_label
from csnav.occlusion_labels.tiles import LabelImagery
from csnav.segmentation.config import SplitConfig
from csnav.segmentation.windows import windows_in_aoi
from tests.occlusion_labels import san_jose

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "san_jose_imagery"
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
SPLIT = SplitConfig()
CUTOFFS = (0.15, 0.75)
AOI = tuple(san_jose.AOI.values())
SITE = windows_in_aoi(AOI, SPLIT, 1, 0)[0]


def config(**changes) -> OcclusionLabelConfig:
    base = replace(OcclusionLabelConfig.from_params(PARAMS["occlusion_labels"]), width_class_edges_m=(12.5, 18.5))
    return replace(base, **changes)


def frame_of(site) -> LocalFrame:
    xmin, ymin, xmax, ymax = site.bounds
    return LocalFrame(origin_lat=(ymin + ymax) / 2, origin_lon=(xmin + xmax) / 2)


def street(object_id, points_enu, width_m, site=SITE) -> StreetSegment:
    frame = frame_of(site)
    part = tuple((p.lon, p.lat) for p in (frame.to_wgs84(e, n) for e, n in points_enu))
    return StreetSegment(object_id, (part,), {"OBJECTID": object_id, "FOCWIDTH": width_m / 0.3048})


def ring(polygon, site=SITE):
    return [list(c) for c in shapes.to_wgs84(polygon, frame_of(site)).exterior.coords[:-1]]


def label_of(streets, polygons=(), site=SITE, vintage="v2026") -> WindowLabel:
    label = new_label(vintage, site, window_rows(streets, site.bounds, StreetRules()), (), "imagery")
    label.polygons = [ring(p, site) for p in polygons]
    return label


#: East-west road, 10 m wide, over the whole window; the window is about 150 m across.
ROAD = [(-200, 0), (200, 0)]


def share(label, key="1"):
    return next(r for r in label.states(CUTOFFS)[0] if r.key == key)


def test_covered_share_by_hand():
    road = [street(1, ROAD, 10.0)]
    half = frame_of(SITE).to_enu(SITE.bounds[3], SITE.bounds[2]).east  # window's half width, meters
    assert share(label_of(road)).share == 0.0
    # The northern 4 m of the 10 m band, along the whole window, and far beyond the road's edge.
    assert share(label_of(road, [box(-90, 1, 90, 30)])).share == pytest.approx(0.4, abs=0.002)
    # 20 m along the road, full width; a second polygon inside the first adds nothing.
    twice = label_of(road, [box(0, -9, 20, 9), box(5, -9, 10, 9)])
    assert share(twice).share == pytest.approx(20 / (2 * half), abs=0.002)
    assert share(label_of(road, [box(-90, -9, 90, 9)])).state == "hidden"
    # A ring that crosses itself still covers its two halves.
    bow = Polygon([(0, -5), (20, 5), (20, -5), (0, 5)])
    assert share(label_of(road, [bow])).share == pytest.approx(100 / (20 * half), abs=0.002)


def test_one_polygon_covers_two_roads_and_a_junction_apart():
    label = label_of([street(1, ROAD, 10.0), street(2, [(0, -200), (0, 200)], 10.0)], [box(-5, -5, 40, 40)])
    rows, junctions = label.states(CUTOFFS)
    assert {r.key for r in rows} == {"1", "2"} and all(0.1 < r.share < 0.5 for r in rows)
    assert [j.key for j in junctions] == ["1+2"]
    assert junctions[0].share == pytest.approx(1.0, abs=0.001)  # radius 5 m
    # Covering only the junction leaves the rows clear: the circle is not theirs.
    rows, _ = label_of([street(1, ROAD, 10.0), street(2, [(0, -200), (0, 200)], 10.0)], [box(-3, -3, 3, 3)]).states(CUTOFFS)
    assert all(r.share == pytest.approx(0.0, abs=1e-6) for r in rows)


def test_a_shifted_row_is_measured_where_the_road_really_is():
    label = label_of([street(1, ROAD, 10.0)], [box(-90, 5, 90, 15)])  # just north of the drawn band
    assert share(label).state == "clear"
    label.rows[0].mismatch, label.rows[0].shift_m = "shifted", 10.0  # digitized eastward: left is north
    assert share(label).share == pytest.approx(1.0, abs=0.002)
    label.rows[0].mismatch = "ok"
    with pytest.raises(ValueError, match="not marked shifted"):
        label.validate()


def test_states_follow_the_cutoffs_without_relabeling():
    label = label_of([street(1, ROAD, 10.0)], [box(-90, 1, 90, 30)])  # 40 % covered
    states = [label.states(c)[0][0].state for c in ((0.15, 0.75), (0.45, 0.75), (0.1, 0.35))]
    assert states == ["partial", "clear", "hidden"]


def test_labels_survive_a_crash_and_a_restart(tmp_path, monkeypatch):
    store = LabelStore(tmp_path)
    label = label_of([street(1, ROAD, 10.0)], [box(0, -9, 20, 9)])
    path = store.save(label)
    before = path.read_bytes()
    label.polygons.append(ring(box(40, -9, 60, 9)))
    with monkeypatch.context() as m:
        m.setattr(Path, "replace", lambda *_: (_ for _ in ()).throw(OSError("power cut")))
        with pytest.raises(OSError):
            store.save(label)
    assert path.read_bytes() == before
    assert len(LabelStore(tmp_path).load("v2026", SITE.block).polygons) == 1
    store.save(label)
    again = LabelStore(tmp_path).load("v2026", SITE.block)
    assert again == label and again.states(CUTOFFS) == label.states(CUTOFFS)
    assert [w.block for w in store.iter("v2026")] == [SITE.block]
    store.save(label, repeat=True)
    assert len(list(store.iter("v2026"))) == 1 and len(list(store.iter("v2026", repeat=True))) == 1


def test_real_window_round_trip_matches_the_street_file():
    streets = StreetIndex(segments_from_geojson(json.loads((FIXTURE / "streets.geojson").read_text()))).near(SITE.bounds)
    found = window_rows(streets, SITE.bounds, StreetRules())
    label = WindowLabel.from_dict(json.loads(json.dumps(new_label("v2026", SITE, found, (), "x").to_dict())))
    rebuilt = label.geometry()
    assert [r.object_id for r in rebuilt.rows] == [r.object_id for r in found.rows]
    assert [r.visible_m for r in rebuilt.rows] == pytest.approx([r.visible_m for r in found.rows], abs=0.01)
    assert len(rebuilt.whole_junctions) == len(found.whole_junctions) == 4
    assert "@" not in json.dumps(label.to_dict())


# ------------------------------------------------------------------------------ sampling with labels


class Fake:
    """A plan of windows with one road each, and labels for them kept in memory."""

    def __init__(self, classes: str) -> None:
        sites = windows_in_aoi((-121.95, 37.30, -121.85, 37.36), SPLIT, 1, 0)[: len(classes)]
        names = {"n": ("narrow", 10.0), "m": ("medium", 15.0), "w": ("wide", 22.0)}
        self.widths = {s.block: names[c][1] for s, c in zip(sites, classes)}
        self.windows = [PlannedWindow(s, Counter({names[c][0]: 1}), ()) for s, c in zip(sites, classes)]
        self.labels = {}

    def finish(self, i, vintage="v2026", **fields):
        site = self.windows[i].site
        label = label_of([street(1, ROAD, self.widths[site.block], site)], site=site, vintage=vintage)
        label.status = "done"
        for key, value in fields.items():
            setattr(label.rows[0] if hasattr(label.rows[0], key) else label, key, value)
        self.labels[vintage, site.block] = label

    def sampler(self, **changes):
        return Sampler(config(**changes), self.windows, ["v2026", "v2016"], self._load)

    def _load(self, vintage, block):
        label = self.labels.get((vintage, block))
        return label and LabeledWindow(label.status, None, *map(tuple, label.states(CUTOFFS)))


def test_a_sample_is_an_unbroken_run_and_unfinished_windows_are_not_clear():
    fake = Fake("nnwnn")
    for i in (0, 3):
        fake.finish(i)
    fake.finish(1, status="started")  # opened, nothing drawn yet
    group = fake.sampler().group("v2026", "narrow")
    assert group.counts == ((1, 0, 0),)  # window 3 waits behind window 1
    needed = fake.sampler().needed(fake.sampler().progress())
    assert [(v, fake.windows.index(w)) for v, w in needed[:3]] == [("v2026", 1), ("v2026", 2), ("v2026", 4)]
    # Missing imagery is passed over instead of blocking the queue.
    blocked = {"v2026": {fake.windows[1].site.block}}
    assert len(fake.sampler().group("v2026", "narrow", blocked["v2026"]).counts) == 2
    fake.finish(1)
    assert len(fake.sampler().group("v2026", "narrow").counts) == 3


def test_a_finished_group_ignores_later_windows():
    fake = Fake("n" * 40 + "w")
    for i in range(40):
        fake.finish(i)
    sampler = fake.sampler()
    group = sampler.group("v2026", "narrow")
    assert group.done and 8 <= len(group.counts) < 40 and group.forecast is None
    progress = sampler.progress()
    assert [fake.windows.index(w) for v, w in sampler.needed(progress) if v == "v2026"] == [40]


def test_unsure_and_missing_roads_are_counted_apart():
    fake = Fake("nnnn")
    fake.finish(0)
    fake.finish(1, unsure=True)
    fake.finish(2, mismatch="not there")
    group = fake.sampler().group("v2026", "narrow")
    assert (group.posterior.rows, group.unsure, group.map_errors) == ((1, 0, 0), 1, 1)
    assert group.unsure_share == 0.5


def test_planning_needs_the_width_cutoffs():
    index = StreetIndex(segments_from_geojson(json.loads((FIXTURE / "streets.geojson").read_text())))
    (window,) = plan_windows(config(aoi=AOI), SPLIT, index, StreetRules())
    assert window.rows_per_class == {"narrow": 2, "medium": 6, "wide": 1}
    with pytest.raises(ValueError, match="width_class_edges_m"):
        plan_windows(config(aoi=AOI, width_class_edges_m=None), SPLIT, index, StreetRules())


# ------------------------------------------------------------------------------ imagery


@responses.activate
def test_fetches_only_what_is_missing_and_never_into_the_pipeline(tmp_path):
    import io
    import re

    from PIL import Image

    def png(array):
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, "PNG")
        return buffer.getvalue()

    r0, r1, c0, c1 = SITE.cells
    existing, own = tmp_path / "raw", tmp_path / "own"
    existing.mkdir()
    for path in (FIXTURE / "v2026").glob("*.tif"):
        if f"_{r0}_" not in path.name:
            (existing / path.name).symlink_to(path)
    before = sorted(p.name for p in existing.iterdir())
    noise = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    base = "https://example.test/Imagery/X/MapServer"
    responses.add(responses.GET, f"{base}/tile/21/{r0}/{c0}", status=404)
    responses.add(responses.GET, f"{base}/tile/21/{r0}/{c0 + 1}", body=png(np.full_like(noise, 255)))
    responses.add(responses.GET, re.compile(rf"{base}/tile/21/{r0}/.*"), body=png(noise))

    imagery, client = LabelImagery(existing, own, 21), ArcGISTileClient(base)
    assert len(imagery.window(SITE).unfetched) == 10 and imagery.window(SITE).usable(0.98) is None
    assert imagery.fetch(client, SITE) > 0
    after = imagery.window(SITE)
    assert (len(after.paths), after.unfetched, after.absent) == (98, (), 2)
    assert after.usable(0.98) and after.usable(0.99) is False
    imagery.fetch(client, SITE)
    assert len(responses.calls) == 10
    assert sorted(p.name for p in existing.iterdir()) == before
    print_before = imagery.fingerprint(SITE)
    next(own.glob("*.tif")).write_bytes(b"changed")
    assert imagery.fingerprint(SITE) != print_before
    with pytest.raises(ValueError, match="fetch_imagery"):
        LabelImagery(existing, existing, 21)


@responses.activate
def test_a_server_error_is_not_mistaken_for_a_missing_tile(tmp_path):
    import re

    responses.add(responses.GET, re.compile(".*"), status=500)
    imagery = LabelImagery(tmp_path / "raw", tmp_path / "own", 21)
    with pytest.raises(requests.HTTPError):
        imagery.fetch(ArcGISTileClient("https://example.test/X/MapServer"), SITE)
    assert imagery.window(SITE).absent == 0


# ------------------------------------------------------------------------------ isolation


def test_labels_never_reach_training():
    """No code or DVC stage behind the ground truth, the split, training or evaluation can see the labels."""
    block = PARAMS["occlusion_labels"]
    package = ROOT / "src" / "csnav"
    for path in [*(package / "segmentation").rglob("*.py"), *(package / "data").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else (
                [a.name for a in node.names] if isinstance(node, ast.Import) else [])  # fmt: skip
            assert not any("occlusion_labels" in n for n in names), path
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    guarded = ("build_ground_truth", "check_ground_truth", "make_splits", "train_segmentation", "evaluate_segmentation",
               "build_noise_priors")  # fmt: skip
    for name in guarded:
        text = json.dumps(stages[name])
        assert "occlusion" not in text and block["labels_dir"] not in text, name
    # And the tool writes nowhere those stages read from.
    read = [PARAMS["imagery"]["output_dir"], PARAMS["ground_truth"]["output_dir"], "data/segmentation"]
    for key in ("labels_dir", "imagery_dir", "streets"):
        assert not any(Path(block[key]).is_relative_to(d) for d in read), key


def test_a_wide_roads_junction_reaches_in_from_far_outside():
    """The widest pilot-area road is 66.5 m, so its junction discs have a 33 m radius."""
    window = window_rows([], SITE.bounds, StreetRules()).window
    east = window.bounds[2]
    streets = [street(1, [(east + 30.0, -200.0), (east + 30.0, 200.0)], 66.5),
               street(2, [(east - 60.0, 0.0), (east + 90.0, 0.0)], 10.0)]  # fmt: skip
    found = window_rows(streets, SITE.bounds, StreetRules())
    assert [round(j.radius_m, 2) for j in found.junctions] == [33.25]
    (row,) = (r for r in found.rows if r.object_id == "2")
    assert row.visible_m == pytest.approx(60.0 - 3.25, abs=0.1)


# ------------------------------------------------------------------------------ fingerprints of saved labels

#: `LabelImagery.fingerprint` of the committed window, computed before imagery was stored natively (commit
#: 7f6c28d). A label drawn on these files is only valid while this does not change.
FINGERPRINTS = {
    "v2025": "05f1f5233504255f7718775a30088f16bb4355b31d344ee5feeca60b79d5e401",
    "v2026": "3a336dfa043a0b20b8f1260d855b92e2e4f750163c83061d280b290815f4c7a3",
}


@pytest.mark.parametrize("vintage", FINGERPRINTS)
def test_the_fingerprint_of_a_window_stored_as_geotiffs_never_changes(tmp_path, vintage):
    assert LabelImagery(FIXTURE / vintage, tmp_path, 21).fingerprint(SITE) == FINGERPRINTS[vintage]


def test_labeling_reads_the_geotiff_archive_and_not_the_pipelines_tiles(tmp_path):
    params = san_jose.write_project(tmp_path)
    raw = yaml.safe_load(params.read_text(encoding="utf-8"))
    archive = tmp_path / raw["occlusion_labels"]["geotiff_dir"] / "DPW_ImageryCached2026"
    archive.parent.mkdir(parents=True)
    (tmp_path / raw["occlusion_labels"]["imagery_dir"] / "DPW_ImageryCached2026").rename(archive)
    native = tmp_path / raw["ground_truth"]["vintages"]["v2026"]["imagery_dir"]
    native.mkdir(parents=True)
    for path in archive.glob("*.tif"):
        (native / f"{path.stem}.jpg").write_bytes(b"the same tile, stored another way")

    project = san_jose.LabelingProject.load(params)
    (block,) = project.windows
    tiles = project.imagery["v2026"].window(project.windows[block].site)
    assert {p.parent for p in tiles.paths} == {archive.resolve()} and not tiles.unfetched
    assert project.imagery["v2026"].fingerprint(project.windows[block].site) == FINGERPRINTS["v2026"]


def test_the_geotiff_archive_is_nothing_a_stage_writes():
    archive = Path(PARAMS["occlusion_labels"]["geotiff_dir"])
    assert archive == Path("data/raw/dpw_imagery")
    assert not Path(PARAMS["imagery"]["output_dir"]).is_relative_to(archive)
    assert not archive.is_relative_to(PARAMS["imagery"]["output_dir"])
