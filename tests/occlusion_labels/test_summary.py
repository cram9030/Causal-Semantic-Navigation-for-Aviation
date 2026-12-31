"""The label summary: per vintage and pooled, on the real San Jose window and on made-up samples."""

from __future__ import annotations

import dataclasses
import json
import shutil
import sys
from collections import Counter

import pytest

from csnav.occlusion_labels.project import LabelingProject
from csnav.occlusion_labels.sampler import Sampler
from csnav.occlusion_labels.storage import LabeledWindow, RowState
from csnav.occlusion_labels.summary import _pooled, summarize
from tests.occlusion_labels.san_jose import ROOT, label_window, write_project

sys.path.insert(0, str(ROOT / "scripts"))

import summarize_occlusion as so  # noqa: E402


def test_summary_of_a_labeled_window(tmp_path):
    params = write_project(tmp_path)
    out = tmp_path / "out"
    argv = ["--params", str(params), "--out-dir", str(out)]
    assert so.main(argv) == 0
    assert json.loads((out / "occlusion_summary.json").read_text())["groups"] == {}

    project = LabelingProject.load(params)
    label_window(project, "v2026", share=1.0, mismatch={"35357": "wrong shape"})
    label_window(project, "v2026", share=0.5, repeat=True)
    assert so.main(argv) == 0
    summary = json.loads((out / "occlusion_summary.json").read_text())
    assert summary["scale"] == "native_6cm"
    assert summary["windows"]["v2026"] == {"done": 1, "started": 0, "no_imagery": 0, "done_but_not_used": 0,
                                           "streets_changed_since": 0}  # fmt: skip
    medium = summary["groups"]["v2026"]["medium"]
    assert (medium["rows"], medium["map_errors"], medium["target_reached"]) == (
        {"clear": 0, "partial": 0, "hidden": 5}, 1, False)  # fmt: skip
    assert medium["plain_shares"]["hidden"] == 1.0 and medium["rates"]["hidden"]["mean"] < 1.0
    assert summary["groups"]["v2016"]["medium"]["rates"] is None, "no rows, no rates: not the prior"
    assert summary["pooled"]["medium"]["vintages"] == ["v2026"]
    assert summary["pooled"]["medium"]["rates"] == medium["rates"]
    agreement = summary["agreement"]
    assert agreement["pooled"] == agreement["v2026"] and agreement["v2016"]["windows"] == 0
    assert agreement["v2026"]["windows"] == 1 and 0 < agreement["v2026"]["states"]["same"] < 1


def test_an_unfinished_window_is_neither_counted_nor_drawn(tmp_path):
    params = write_project(tmp_path)
    label_window(LabelingProject.load(params), "v2026", share=1.0, status="started")
    so.main(["--params", str(params), "--out-dir", str(tmp_path / "out")])
    summary = json.loads((tmp_path / "out/occlusion_summary.json").read_text())
    assert summary["windows"]["v2026"]["started"] == 1 and summary["pooled"]["medium"]["rates"] is None
    assert '"vintages": {}' in (tmp_path / "out/occlusion_layer.js").read_text()


def test_labels_without_their_street_snapshot_fail_clearly(tmp_path):
    params = write_project(tmp_path)
    project = LabelingProject.load(params)
    label_window(project, "v2026", share=1.0)
    project.streets_path.unlink()
    with pytest.raises(SystemExit, match="--fetch-streets"):
        so.main(["--params", str(params), "--out-dir", str(tmp_path / "out")])


def test_pooling_counts_one_place_once(project):
    (window,) = project.windows.values()
    windows = [dataclasses.replace(window, site=dataclasses.replace(window.site, block=(0, i)),
                                   rows_per_class=Counter(narrow=2)) for i in range(6)]  # fmt: skip
    rows = tuple(RowState(str(i), 0.0, "clear", False, False, False, 8.0, 50.0, None) for i in range(2))
    sampler = Sampler(project.config, windows, ["a", "b"], lambda v, b: LabeledWindow("done", "", rows, ()))
    groups = [sampler.group(v, "narrow") for v in ("a", "b")]
    pooled = _pooled(sampler, groups)
    assert groups[0].blocks == tuple((0, i) for i in range(6))
    assert (pooled["windows"], pooled["rows"]["clear"]) == (6, 24), "six places seen twice, not twelve"
    alone = sampler.model.posterior(groups[0].counts)
    # The second look at the same six places adds less than six new places would.
    twelve = sampler.model.posterior([(2, 0, 0)] * 12)
    assert twelve.half_width < pooled["half_width"] <= alone.half_width


def test_skipped_windows_are_remembered_with_the_labels(tmp_path):
    params = write_project(tmp_path)
    project = LabelingProject.load(params)
    (block,) = project.windows
    own = project.imagery["v2016"].own_dir
    own.mkdir()
    r0, r1, c0, c1 = project.windows[block].site.cells
    for col in range(c0, c1 + 1):
        (own / f"21_{r0}_{col}.tif.missing").touch()
    assert project.unavailable()["v2016"] == {block}
    project.store.record_unavailable(project.unavailable())
    shutil.rmtree(own)  # another machine
    elsewhere = LabelingProject.load(params)
    assert elsewhere.unavailable() == {"v2026": set(), "v2016": {block}}
    assert summarize(elsewhere)["windows"]["v2016"]["no_imagery"] == 1
    before = (project.store.root / "unavailable.json").stat().st_mtime_ns
    elsewhere.store.record_unavailable({"v2016": set()})
    assert (project.store.root / "unavailable.json").stat().st_mtime_ns == before, "nothing new, nothing written"
