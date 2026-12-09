"""End-to-end: make_splits -> train (tiny) -> evaluate -> noise priors -> visualize, on synthetic tiles.

The same order `dvc repro` runs the segmentation stages in. Uses `--tiny` (random-init, no download).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import build_noise_priors  # noqa: E402
import evaluate_segmentation  # noqa: E402
import make_splits  # noqa: E402
import train_mask2former  # noqa: E402
import visualize_segmentation  # noqa: E402

from csnav.segmentation.noise_priors import NoisePriors  # noqa: E402
from tests.segmentation.conftest import make_dataset  # noqa: E402


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    params = make_dataset(root, n=8)
    p = str(params)
    manifest = root / "splits.jsonl"
    make_splits.main(["--params", p, "--manifest", str(manifest), "--stats", str(root / "split_stats.json"),
                      "--metrics", str(root / "split_metrics.json")])
    train_mask2former.main(["--params", p, "--manifest", str(manifest), "--checkpoint-dir", str(root / "models"),
                            "--out-dir", str(root / "train"), "--tensorboard-dir", str(root / "tb"),
                            "--preview", str(root / "train" / "preview.png"), "--preview-count", "4",
                            "--tiny", "--epochs", "1", "--max-steps-per-epoch", "2", "--device", "cpu"])
    evaluate_segmentation.main(["--params", p, "--manifest", str(manifest), "--checkpoint", str(root / "models" / "best.pt"),
                                "--out-dir", str(root / "eval"), "--device", "cpu"])
    build_noise_priors.main(["--params", p, "--confusion-dir", str(root / "eval" / "confusion"),
                             "--checkpoint", str(root / "models" / "best.pt"), "--output", str(root / "priors.json")])
    visualize_segmentation.main(["--params", p, "--manifest", str(manifest), "--out-dir", str(root / "viz"),
                                 "--split-stats", str(root / "split_stats.json"), "--train-dir", str(root / "train"),
                                 "--eval-dir", str(root / "eval"), "--checkpoint", str(root / "models" / "best.pt"),
                                 "--priors", str(root / "priors.json"), "--worst", "3", "--intersections", "2",
                                 "--sample", "3", "--device", "cpu"])
    return root


def test_split_outputs(pipeline):
    stats = json.loads((pipeline / "split_stats.json").read_text())
    assert stats["gates_passed"]
    metrics = json.loads((pipeline / "split_metrics.json").read_text())
    assert metrics["train/tiles"] > 0


def test_training_outputs(pipeline):
    assert (pipeline / "models" / "best.pt").exists() and (pipeline / "models" / "last.pt").exists()
    assert (pipeline / "train" / "preview.png").stat().st_size > 0
    rows = list(csv.DictReader((pipeline / "train" / "train_log.csv").open()))
    assert len(rows) == 1
    json.loads((pipeline / "train" / "train_metrics.json").read_text())  # valid JSON (no NaN)


def test_evaluation_outputs(pipeline):
    metrics = json.loads((pipeline / "eval" / "eval_metrics.json").read_text())
    assert {"strict", "edge"} <= set(metrics)
    assert {"val", "test_id", "holdout/v2026", "holdout_strict/pooled"} <= set(metrics["strict"])
    summary = json.loads((pipeline / "eval" / "eval_summary.json").read_text())
    assert "strict/holdout_strict/pooled/pq/things" in summary
    rows = list(csv.DictReader((pipeline / "eval" / "per_tile.csv").open()))
    assert rows and all(r["strata"] for r in rows)
    assert (pipeline / "eval" / "confusion" / "strict__holdout_strict__pooled.json").exists()


def test_noise_priors(pipeline):
    priors = NoisePriors.load(pipeline / "priors.json")
    assert priors.default_stratum == "holdout_strict/pooled"
    assert {"holdout_strict/pooled", "holdout_strict/v2026", "edge:holdout_strict/pooled"} <= set(priors.strata)
    road = priors.strata["holdout_strict/pooled"]["road"]
    assert road.detected + road.missed > 0  # every synthetic tile has a road
    assert priors.provenance["holdout_vintages"][0]["key"] == "v2026"
    assert "sha256" in priors.provenance["checkpoint"]
    assert priors.scale_stratum == "native_6cm"


def test_visual_outputs(pipeline):
    viz = pipeline / "viz"
    for name in ("split_map.html", "block_iou_map.html", "report.html", "gallery/index.html"):
        assert (viz / name).stat().st_size > 0, name
    for name in ("split_map.html", "block_iou_map.html"):
        page = (viz / name).read_text()
        # Keyless basemap (CARTO now answers "API KEY REQUIRED"), and the view starts on the data, not a guess.
        assert "cartocdn" not in page.lower() and "arcgisonline.com" in page, name
        assert "fitBounds" in page, name
    images = list((viz / "gallery" / "images").glob("*.png"))
    assert 1 <= len(images) <= 3 + 2 + 3  # bounded selection, de-duplicated
    report = (viz / "report.html").read_text()
    for section in ("Split", "Training", "Evaluation - strict", "Evaluation - edge", "Confusion", "Calibration", "Noise priors"):
        assert section in report


def test_make_splits_gate_failure_exits_nonzero(tmp_path):
    import yaml

    params = make_dataset(tmp_path, n=4)
    raw = yaml.safe_load(params.read_text())
    raw["segmentation"]["split"]["min_intersections"] = 10_000
    params.write_text(yaml.safe_dump(raw))
    with pytest.raises(SystemExit):
        make_splits.main(["--params", str(params), "--manifest", str(tmp_path / "m.jsonl"), "--stats", str(tmp_path / "s.json")])
    make_splits.main(["--params", str(params), "--manifest", str(tmp_path / "m.jsonl"), "--stats", str(tmp_path / "s.json"),
                      "--allow-gate-failures"])
