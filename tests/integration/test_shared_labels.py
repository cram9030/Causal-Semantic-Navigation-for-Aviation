"""One label set for every vintage gives what per-vintage labels gave.

``labels_before_sharing/`` holds the output of the code before labels were
shared (commit 7f6c28d, where ``build_ground_truth.py`` opened each imagery
GeoTIFF for its grid), on the ``real_project`` fixture: the labels, which were
identical for both vintages, and the split records. It is a record of that
code, so it cannot be regenerated from this version.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml

from csnav.data.ground_truth.labels import PanopticLabel
from csnav.segmentation.config import load_params
from csnav.segmentation.splits import iter_tile_records
from tests.integration.conftest import IMAGERY, LABEL_SET, ROOT

pytestmark = pytest.mark.xdist_group("real_imagery")
BEFORE = Path(__file__).with_name("labels_before_sharing")


@pytest.fixture(scope="module")
def before() -> dict:
    return json.loads(gzip.decompress((BEFORE / "meta.json.gz").read_bytes()))


def test_labels_built_without_imagery_equal_the_old_ones(real_project, before):
    labels_dir = real_project / "data/ground_truth" / LABEL_SET
    assert {p.stem for p in labels_dir.glob("*.tif")} == before["labels"].keys()
    with np.load(BEFORE / "labels.npz") as arrays:
        for stem, old in before["labels"].items():
            new = PanopticLabel.load(labels_dir / f"{stem}.tif")
            sidecar = json.loads((labels_dir / f"{stem}.json").read_text(encoding="utf-8"))
            np.testing.assert_array_equal(new.semantic, arrays[f"{stem}/semantic"], err_msg=stem)
            np.testing.assert_array_equal(new.instance, arrays[f"{stem}/instance"], err_msg=stem)
            assert list(new.transform)[:6] == old["transform"], stem
            assert sidecar["segments"] == old["segments"], stem
            assert sidecar["tile"] == old["tile"], stem


def test_labels_line_up_with_every_vintage(real_project):
    labels_dir = real_project / "data/ground_truth" / LABEL_SET
    for image in IMAGERY.glob("v20*/*.tif"):
        with rasterio.open(image) as a, rasterio.open(labels_dir / image.name) as b:
            assert (a.shape, a.transform, a.crs) == (b.shape, b.transform, b.crs), image


def test_split_records_are_the_same_apart_from_order(real_project, before):
    records = [r.to_dict() for r in iter_tile_records(load_params(real_project / "params.yaml"))]
    records.sort(key=lambda r: (r["vintage"], r["stem"]))
    assert json.loads(json.dumps(records)) == before["split_records"]


def test_every_vintage_has_a_label_set_at_its_own_level():
    """``params.yaml``: a set at another level has no label for any of the vintage's tiles."""
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    sets = params["ground_truth"]["label_sets"]
    for key, vintage in params["ground_truth"]["vintages"].items():
        # A vintage the last discovery run did not know (2026) has no pinned level; it is level 21 like the rest.
        level = params["imagery"]["levels"].get(Path(vintage["imagery_dir"]).name, 21)
        assert sets[vintage["label_set"]]["level"] == level, key
