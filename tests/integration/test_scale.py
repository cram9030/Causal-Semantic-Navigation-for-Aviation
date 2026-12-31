"""Per-tile stages stay in bounded memory at thousands of tiles (on request; ``uv run pytest -m slow``)."""

from __future__ import annotations

import os
import tracemalloc
from dataclasses import replace
from pathlib import Path

import pytest

from csnav.segmentation.config import load_params
from csnav.segmentation.splits import SplitStats, iter_tile_records, write_split_manifest
from tests.integration.conftest import LABEL_SET

pytestmark = pytest.mark.slow


def _peak_bytes(params, labels_dir: Path, out: Path, n: int) -> int:
    key = params.plan.train[0]
    params = replace(params, vintages={**params.vintages, key: replace(params.vintages[key], labels_dir=labels_dir)},
                     plan=replace(params.plan, holdout=()))  # fmt: skip
    stats = SplitStats(params.split, params.plan)
    tracemalloc.start()
    count = write_split_manifest(iter_tile_records(params), out, stats)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert count == n
    return peak


def test_split_manifest_memory_does_not_grow_with_the_tile_count(real_project, tmp_path):
    source = real_project / "data/ground_truth" / LABEL_SET
    files = sorted(p for p in source.iterdir() if p.is_file())
    params = load_params(real_project / "params.yaml")
    peaks = {}
    for copies in (3, 60):  # 300 and 6000 labels: hard links to the 100 real ones under new column numbers
        labels = tmp_path / str(copies)
        labels.mkdir()
        for path in files:
            level, row, rest = path.name.split("_", 2)
            col, suffix = rest.split(".", 1)
            for k in range(copies):
                os.link(path, labels / f"{level}_{row}_{int(col) + 1000 * k}.{suffix}")
        peaks[copies] = _peak_bytes(params, labels, tmp_path / f"{copies}.jsonl", 100 * copies)
    assert peaks[60] < 2 * peaks[3], peaks
