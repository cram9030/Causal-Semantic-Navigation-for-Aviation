"""The labeling server on the real San Jose window: saving, blind repeats, changed inputs and downloads."""

from __future__ import annotations

import dataclasses
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter

import numpy as np
import pytest
import responses
from PIL import Image

from csnav.occlusion_labels.project import LabelingProject
from csnav.occlusion_labels.sampler import INTERSECTIONS, Sampler, repeat_report, repeats_due
from csnav.occlusion_labels.server import LabelingApp, RequestError, make_server
from csnav.occlusion_labels.statistics import Forecast
from csnav.occlusion_labels.storage import LabeledWindow, RowState
from csnav.viz.window_imagery import encode_jpeg


@pytest.fixture()
def app(project) -> LabelingApp:
    return LabelingApp(project, encode_jpeg)


def body(win: dict, **edit) -> dict:
    """What the page sends for a window, with some decisions changed."""
    decisions = {
        "polygons": win["polygons"], "status": win["status"],
        "rows": {r["id"]: {k: r[k] for k in ("mismatch", "shift_m", "real_width_m", "unsure", "note")} for r in win["rows"]},
        "junctions": {j["id"]: {k: j[k] for k in ("map_error", "unsure", "note")} for j in win["junctions"]},
    }  # fmt: skip
    return {k: win[k] for k in ("vintage", "block", "repeat", "version")} | {"edit": decisions | edit}


def west(win: dict, share: float) -> list:
    """A rectangle over the western ``share`` of a window."""
    x0, y0, x1, y1 = win["bounds"]
    x = x0 + share * (x1 - x0)
    return [[x0, y0], [x, y0], [x, y1], [x0, y1]]


def test_save_measures_and_done_counts(app):
    (block,) = app.project.windows
    win = app.window("v2026", block)
    assert win["imagery"] == "ready" and win["version"] == ""
    assert not app.store.path("v2026", block).exists()

    saved = app.save(body(win, polygons=[west(win, 1.0)]))
    assert {r["state"] for r in saved["rows"]} == {"hidden"}
    before = app.overview()
    assert [w["status"] for w in before["windows"]] == ["started", "to do"]
    assert all(g["windows"] == 0 for g in before["groups"]), "an unfinished window counts for nothing"

    app.save(body(saved, status="done"))
    after = app.overview()
    medium = next(g for g in after["groups"] if (g["vintage"], g["width_class"]) == ("v2026", "medium"))
    assert medium["rows"] == {"clear": 0, "partial": 0, "hidden": 6}
    crossings = after["intersections"][0]
    assert crossings["width_class"] == INTERSECTIONS and crossings["rows"]["hidden"] == 4 and crossings["forecast"] is None
    assert after["next"] == [{"vintage": "v2016", "block": list(block), "repeat": False}]
    # A fresh process reads the same from disk.
    assert LabelingApp(app.project, encode_jpeg).overview()["groups"] == after["groups"]


def test_stale_version_and_bad_input_are_refused(app):
    (block,) = app.project.windows
    win = app.window("v2026", block)
    app.save(body(win))
    with pytest.raises(RequestError, match="somewhere else"):
        app.save(body(win))
    now = app.window("v2026", block)
    stored = app.store.path("v2026", block).read_bytes()
    for edit in ({"polygons": [[[0, 0], [1, 1]]]}, {"status": "finished"}, {"polygons": [[["a", 0]] * 3]}):
        with pytest.raises(RequestError):
            app.save(body(now, **edit))
    assert app.store.path("v2026", block).read_bytes() == stored
    with pytest.raises(RequestError, match="not on disk"):
        app.save(body(app.window("v2016", block)))
    with pytest.raises(RequestError):
        app.window("v2025", block)  # a training vintage


def test_shift_follows_the_handle(app):
    (block,) = app.project.windows
    win = app.window("v2026", block)
    rows = body(win)["edit"]["rows"]
    rows["29343"].update(mismatch="shifted", shift_m=4.0)
    moved = app.save(body(win, rows=rows))
    a, b = (next(r for r in w["rows"] if r["id"] == "29343") for w in (win, moved))
    mx, my = win["meters_per_degree"]
    step = np.array([(b["handle"]["lon"] - a["handle"]["lon"]) * mx, (b["handle"]["lat"] - a["handle"]["lat"]) * my])
    np.testing.assert_allclose(step, 4.0 * np.array(a["handle"]["left"]), atol=0.01)
    centers = [np.mean(r["outline"]["coordinates"][0], axis=0) * (mx, my) for r in (a, b)]
    assert (centers[1] - centers[0]) @ a["handle"]["left"] == pytest.approx(4.0, abs=0.5)


def test_repeats_hide_the_first_answer_and_are_not_samples(project):
    project.config = dataclasses.replace(project.config, repeat_share=1.0, repeat_after_windows=0)
    app = LabelingApp(project, encode_jpeg)
    (block,) = project.windows
    with pytest.raises(RequestError, match="finished"):
        app.window("v2026", block, repeat=True)
    win = app.window("v2026", block)
    app.save(body(win, polygons=[west(win, 1.0)], status="done"))
    groups = app.overview()["groups"]
    assert app.overview()["next"][0] == {"vintage": "v2026", "block": list(block), "repeat": True}

    again = app.window("v2026", block, repeat=True)
    assert again["polygons"] == [] and again["status"] == "started" and {r["share"] for r in again["rows"]} == {0.0}
    again = app.save(body(again, polygons=[west(win, 0.5)]))
    assert app.overview()["next"][0]["repeat"], "one that was begun is offered again"
    app.save(body(again, status="done"))
    overview = app.overview()
    assert overview["groups"] == groups
    assert overview["repeats"]["windows"] == 1 and 0 < overview["repeats"]["same"] < 1
    assert not any(n["repeat"] for n in overview["next"])


def test_repeats_wait_and_keep_to_their_share(project):
    config = dataclasses.replace(project.config, repeat_share=0.1, repeat_after_windows=5)
    done = {("v2026", (0, i)): f"2026-01-01T00:{i:02d}:00" for i in range(20)}
    due = repeats_due(done, [], config)
    assert len(due) == 2 and all(block[1] < 15 for _, block in due)
    assert due == repeats_due(dict(reversed(done.items())), [], config)
    assert len(repeats_due(done, due[:1], config)) == 1
    assert repeats_due(done, due, config) == []
    assert repeat_report([], 10.0).states.rows == 0


def test_changed_inputs_warn_and_can_be_taken_over(app):
    (block,) = app.project.windows
    win = app.window("v2026", block)
    app.save(body(win, polygons=[west(win, 0.5)], status="done"))
    streets = app.project.config.streets
    path = app.store.root.parents[1] / streets
    raw = json.loads(path.read_text())
    raw["features"] = [f for f in raw["features"] if str(f["properties"]["OBJECTID"]) != "29343"]
    path.write_text(json.dumps(raw))
    tile = next((path.parents[0] / "imagery/DPW_ImageryCached2026").glob("*.tif"))
    tile.write_bytes(tile.read_bytes() + b"x")

    later = LabelingApp(LabelingProject.load(path.parents[2] / "params.yaml"), encode_jpeg)
    later.check_saved_labels()
    assert len(later.overview()["windows"][0]["changed"]) == 2
    old = later.window("v2026", block)
    assert "29343" in {r["id"] for r in old["rows"]}, "the label keeps the streets it was drawn on"
    new = later.save(body(old) | {"refresh": True})
    assert "29343" not in {r["id"] for r in new["rows"]}
    assert new["polygons"] == win["polygons"] + [west(win, 0.5)] and new["status"] == "started"
    assert later.window("v2026", block)["changed"] == [] and later.overview()["windows"][0]["changed"] == []


@responses.activate
def test_download_only_on_request_and_skips_what_is_missing(app):
    (block,) = app.project.windows
    responses.add(responses.GET, re.compile(r".*/DPW_ImageryCached2016/.*"), status=404)
    offer = app.overview()["to_download"]
    assert offer == {"windows": [{"vintage": "v2016", "block": list(block)}], "tiles": 100, "mb": 9.0}
    assert app.window("v2016", block)["imagery"] == "not downloaded" and len(responses.calls) == 0
    with pytest.raises(RequestError):
        app.download([("v2016", block)] * 100)

    app.download([("v2016", block)])
    deadline = time.monotonic() + 30
    while app.download_status()["running"] and time.monotonic() < deadline:
        time.sleep(0.05)
    assert app.download_status() == {"running": False, "done": 1, "total": 1, "error": None}
    overview = app.overview()
    assert overview["windows"][1]["status"] == "skipped" and overview["skipped"]["v2016"] == 1
    assert app.window("v2016", block)["imagery"] == "missing"


def test_http(app, caplog):
    (block,) = app.project.windows
    server = make_server(app, "<html>page</html>", "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, data=None, kind="application/json"):
        request = urllib.request.Request(base + path, data=data, headers={"Content-Type": kind} if data else {})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    where = f"vintage=v2026&block={block[0]},{block[1]}"
    try:
        assert call("/") == (200, b"<html>page</html>")
        status, image = call(f"/api/image?{where}")
        assert status == 200 and Image.open(io.BytesIO(image)).size[0] > 2000
        assert call(f"/api/image?{where.replace('2026', '2016')}")[0] == 404
        win = json.loads(call(f"/api/window?{where}")[1])
        data = json.dumps(body(win)).encode()
        assert call("/api/window", data, "text/plain")[0] == 415, "what another site's page could send"
        assert not app.store.path("v2026", block).exists()
        assert call("/api/window", data)[0] == 200
        assert call("/api/window", data)[0] == 409
        assert call("/api/window", b"{}")[0] == 400
        assert call("/api/window?vintage=v2026&block=../../x")[0] == 400
        assert call("/etc/passwd")[0] == 404
        app.overview = lambda: 1 / 0
        assert call("/api/overview")[0] == 500
        assert "ZeroDivisionError" in caplog.text, "an unexpected error is logged, not only sent to the page"
        assert len(json.loads(call("/api/streets")[1])["junctions"]["features"]) >= 4
    finally:
        server.shutdown()
        server.server_close()


def test_remaining_counts_a_shared_window_once(project):
    (window,) = project.windows.values()
    windows = [dataclasses.replace(window, site=dataclasses.replace(window.site, block=(0, i)),
                                   rows_per_class=Counter(narrow=1, **({"wide": 1} if i % 2 else {})))
               for i in range(10)]  # fmt: skip
    sampler = Sampler(project.config, windows, ["v2026"], lambda v, b: None)
    blank = sampler.group("v2026", "medium")

    def group(name, low, high):
        return dataclasses.replace(blank, width_class=name, forecast=Forecast(low, high, 10, 1.0, 0.1))

    # The first 4 windows for narrow (0-3) and the first 3 wide ones (1, 3, 5) are 5 windows, not 7.
    assert sampler.remaining("v2026", [group("narrow", 2, 4), group("wide", 1, 3)]) == (2, 5)
    assert sampler.remaining("v2026", [group("narrow", 2, None), group("wide", 1, 3)]) == (2, None)
    assert sampler.remaining("v2016", [group("narrow", 2, 4)]) == (0, 0)


def test_map_errors_are_left_out_and_counted(app):
    (block,) = app.project.windows
    win = app.window("v2026", block)
    edit = body(win)["edit"]
    edit["rows"]["35357"]["mismatch"], edit["rows"]["35562"]["mismatch"] = "wrong width", "wrong shape"
    edit["junctions"]["29385+35562+35618"]["map_error"] = True
    saved = app.save(body(win, rows=edit["rows"], junctions=edit["junctions"], polygons=[west(win, 1.0)], status="done"))
    assert {r["id"] for r in saved["rows"] + saved["junctions"] if r["map_error"]} == {"35357", "35562", "29385+35562+35618"}
    after = app.overview()
    medium = next(g for g in after["groups"] if (g["vintage"], g["width_class"]) == ("v2026", "medium"))
    assert (medium["rows"]["hidden"], medium["map_errors"]) == (4, 2)
    assert (after["intersections"][0]["rows"]["hidden"], after["intersections"][0]["map_errors"]) == (3, 1)


def test_forecast_allows_for_rows_lost_to_map_errors(project):
    (window,) = project.windows.values()
    windows = [dataclasses.replace(window, site=dataclasses.replace(window.site, block=(0, i)),
                                   rows_per_class=Counter(narrow=4)) for i in range(150)]  # fmt: skip

    def left(errors):
        rows = [RowState(str(i), 0.0, "clear" if i else "hidden", False, i >= 4 - errors, False, 8.0, 50.0, None)
                for i in range(4)]  # fmt: skip
        done = LabeledWindow("done", "", tuple(rows), ())
        sampler = Sampler(project.config, windows, ["v2026"], lambda v, b: done if b[1] < 4 else None)
        return sampler.group("v2026", "narrow").forecast.high

    assert left(2) > left(0)


def test_real_width_replaces_the_outline_and_keeps_the_row(app):
    (block,) = app.project.windows
    win = app.window("v2026", block)
    # 29343 (an alley, 5.18 m wide on the map): cover exactly its mapped outline.
    old = next(r for r in win["rows"] if r["id"] == "29343")
    cover = old["outline"]["coordinates"][0]
    rows = body(win)["edit"]["rows"]
    rows["29343"]["mismatch"] = "wrong width"
    saved = app.save(body(win, rows=rows, polygons=[cover]))
    row = next(r for r in saved["rows"] if r["id"] == "29343")
    assert row["map_error"] and row["share"] == pytest.approx(1.0, abs=0.01)

    rows["29343"]["real_width_m"] = 2 * old["width_m"]
    saved = app.save(body(saved, rows=rows, polygons=[cover]))
    row = next(r for r in saved["rows"] if r["id"] == "29343")
    assert not row["map_error"] and row["share"] == pytest.approx(0.5, abs=0.02)
    assert row["width_class"] == "narrow", "the class stays that of the recorded width"

    for bad in ({"real_width_m": 500.0}, {"mismatch": "ok"}):
        with pytest.raises(RequestError, match="width"):
            app.save(body(saved, rows=rows | {"29343": rows["29343"] | bad}))
