"""Tiny random-init Mask2Former: inference contract, checkpoint round trip, training loop + resume, evaluation."""

from __future__ import annotations

import csv
import json
import tracemalloc

import numpy as np
import pytest
import torch

from csnav.data.ground_truth.labels import PanopticClass
from csnav.segmentation import evaluate as evaluate_mod
from csnav.segmentation.config import EvalConfig, TrainConfig, load_params
from csnav.segmentation.dataset import EvalSample
from csnav.segmentation.evaluate import evaluate
from csnav.segmentation.model import Mask2FormerModel, PanopticResult, tiny_config
from csnav.segmentation.splits import TileRecord, iter_tile_records
from csnav.segmentation.train import bounded_subset, select_canaries, train


@pytest.fixture()
def tiny_model():
    torch.manual_seed(0)
    return Mask2FormerModel.from_config(tiny_config(64), 64, "cpu")


def test_infer_returns_native_resolution(tiny_model):
    images = [np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)] * 2
    results = tiny_model.infer(images, score_thresh=0.0)
    assert len(results) == 2
    for r in results:
        assert isinstance(r, PanopticResult)
        assert r.semantic.shape == (32, 32) and r.instance.shape == (32, 32)
        ids = set(np.unique(r.instance).tolist()) - {0}
        assert ids == {i.instance_id for i in r.instances}
        assert all(i.class_id in (1, 2) for i in r.instances)
        assert ((r.instance == 0) == (r.semantic == 0)).all()


def test_checkpoint_round_trip_offline(tiny_model, tmp_path):
    image = np.random.default_rng(1).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    tiny_model.save(tmp_path / "m.pt", epoch=3)
    again, ckpt = Mask2FormerModel.load(tmp_path / "m.pt", "cpu")
    assert ckpt["epoch"] == 3 and again.input_size == 64
    a = tiny_model.infer(image, score_thresh=0.0)[0]
    b = again.infer(image, score_thresh=0.0)[0]
    assert np.array_equal(a.semantic, b.semantic)


def test_helpers_are_deterministic():
    records = [TileRecord(f"v{i % 2}", 2020, f"21_{i}_{i}", (0, 0, 1, 1), "val", "val", (i // 4, 0),
                          intersection_instances=i % 5) for i in range(40)]
    assert bounded_subset(records, 10) == bounded_subset(list(reversed(records)), 10)
    assert len(bounded_subset(records, 10)) == 10
    canaries = select_canaries(records, 4)
    assert canaries[0].intersection_instances == 4 and len(canaries) == 4


def test_train_writes_tracking_and_resumes(synthetic_project, tmp_path, tiny_model):
    params = load_params(synthetic_project)
    records = list(iter_tile_records(params, pixel_stats=False))
    train_records = [r for r in records if r.role == "train"]
    val_records = [r for r in records if r.role == "val"]
    cfg = TrainConfig(epochs=2, batch_size=4, num_workers=0, val_max_tiles=6, canary_tiles=2, canary_every=1, patience=0)
    eval_cfg = EvalConfig(score_thresh=0.0, batch_size=4)
    panels = []
    out = train(tiny_model, train_records, val_records, params.vintages, cfg, eval_cfg,
                tmp_path / "ckpt", tmp_path / "out", tmp_path / "tb", max_steps_per_epoch=2,
                render_canary=lambda *arrays: panels.append(arrays) or arrays[0])
    assert out["epochs_run"] == 2 and out["val_tiles"] == 6
    assert (tmp_path / "ckpt" / "best.pt").exists() and (tmp_path / "ckpt" / "last.pt").exists()
    rows = list(csv.DictReader((tmp_path / "out" / "train_log.csv").open()))
    assert [int(r["epoch"]) for r in rows] == [0, 1]
    metrics = json.loads((tmp_path / "out" / "train_metrics.json").read_text())
    assert metrics["epochs_run"] == 2
    assert any((tmp_path / "tb").iterdir())  # TensorBoard event file written
    assert len(panels) == 4 and all(len(p) == 3 for p in panels)  # 2 canaries x 2 epochs

    # Resume: asking for 3 epochs continues at epoch 2 instead of restarting.
    model2, _ = Mask2FormerModel.load(tmp_path / "ckpt" / "last.pt", "cpu")
    cfg3 = TrainConfig(**{**cfg.__dict__, "epochs": 3})
    out3 = train(model2, train_records, val_records, params.vintages, cfg3, eval_cfg,
                 tmp_path / "ckpt", tmp_path / "out", None, max_steps_per_epoch=1)
    assert out3["epochs_run"] == 3
    rows = list(csv.DictReader((tmp_path / "out" / "train_log.csv").open()))
    assert [int(r["epoch"]) for r in rows] == [0, 1, 2]


class GroundTruthModel:
    """A stand-in model that predicts each tile's ground truth exactly (keyed by image identity)."""

    def __init__(self):
        self.lookup = {}

    def infer(self, images, **_):
        return [self.lookup.pop(id(im)) for im in images]


def test_evaluate_streams_in_bounded_memory(monkeypatch):
    """Thousands of tiles through `evaluate`, single pass, without memory growing with tile count."""
    n = 3000
    model = GroundTruthModel()
    sem = np.zeros((32, 32), np.uint32)
    inst = np.zeros((32, 32), np.uint32)
    sem[12:20] = int(PanopticClass.ROAD)
    inst[12:20] = 1

    class Label:
        semantic, instance = sem, inst

    def fake_samples(records, vintages):
        for record in records:
            image = np.zeros((32, 32, 3), np.uint8)
            model.lookup[id(image)] = PanopticResult(sem.astype(np.uint8), inst.astype(np.int32),
                                                     (), np.zeros((32, 32), np.float32))
            yield EvalSample(record, image, Label)

    monkeypatch.setattr(evaluate_mod, "iter_eval_samples", fake_samples)
    consumed = {"n": 0}

    def records():
        for i in range(n):
            consumed["n"] += 1
            yield TileRecord("v2026", 2026, f"21_{i}_0", (-121.89, 37.338, -121.8898, 37.3382),
                             "holdout", "test", (i // 50, 0), road_instances=1)

    tracemalloc.start()
    ev = evaluate(model, records(), {}, EvalConfig(batch_size=16, edge_ignore_px=1))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert consumed["n"] == n
    m = ev.metrics()
    assert m["strict"]["holdout_strict/pooled"]["tiles"] == n
    assert m["strict"]["holdout_strict/pooled"]["pq/road"] == pytest.approx(1.0)
    assert m["edge"]["holdout/v2026"]["p_detect/road"] == pytest.approx(1.0)
    assert peak < 20 * 1024 * 1024


def test_changed_config_starts_fresh_instead_of_resuming(synthetic_project, tmp_path, tiny_model):
    from csnav.segmentation.train import run_fingerprint

    params = load_params(synthetic_project)
    records = list(iter_tile_records(params, pixel_stats=False))
    tr = [r for r in records if r.role == "train"]
    va = [r for r in records if r.role == "val"][:2]
    cfg = TrainConfig(epochs=2, batch_size=4, num_workers=0, val_max_tiles=2, patience=0)
    ev = EvalConfig(score_thresh=0.0, batch_size=4)
    fp1 = run_fingerprint({"m": 1}, cfg, None)
    train(tiny_model, tr, va, params.vintages, cfg, ev, tmp_path / "c", tmp_path / "o", None, max_steps_per_epoch=1, fingerprint=fp1)
    # Extending epochs keeps the fingerprint -> resumes.
    longer = TrainConfig(**{**cfg.__dict__, "epochs": 3})
    assert run_fingerprint({"m": 1}, longer, None) == fp1
    out = train(tiny_model, tr, va, params.vintages, longer, ev, tmp_path / "c", tmp_path / "o", None, max_steps_per_epoch=1, fingerprint=fp1)
    assert out["epochs_run"] == 3
    # A different learning rate is a different run -> starts over at epoch 0.
    other = TrainConfig(**{**longer.__dict__, "lr": 5e-4})
    fp2 = run_fingerprint({"m": 1}, other, None)
    assert fp2 != fp1
    out = train(tiny_model, tr, va, params.vintages, other, ev, tmp_path / "c", tmp_path / "o", None, max_steps_per_epoch=1, fingerprint=fp2)
    assert out["epochs_run"] == 3
    rows = list(csv.DictReader((tmp_path / "o" / "train_log.csv").open()))
    assert [int(r["epoch"]) for r in rows] == [0, 1, 2]  # fresh history, not 0..5


def test_vintage_weight_multipliers(synthetic_project):
    from csnav.segmentation.dataset import TileDataset

    params = load_params(synthetic_project)
    records = [r for r in iter_tile_records(params, pixel_stats=False) if r.role == "train"]
    w = TileDataset(records, params.vintages, 64).balanced_weights({"v2024": 0.5})
    totals = {}
    for r, x in zip(records, w.tolist()):
        totals[r.vintage] = totals.get(r.vintage, 0) + x
    assert totals["v2024"] == pytest.approx(0.5) and totals["v2025"] == pytest.approx(1.0)


def test_effective_num_workers_falls_back_when_shm_is_small(monkeypatch, caplog):
    import shutil
    from collections import namedtuple

    from csnav.segmentation import train as train_mod

    usage = namedtuple("usage", "total used free")
    batch = 40 * 2**20  # ~40 MB per batch
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage(64 * 2**20, 0, 64 * 2**20))
    with caplog.at_level("WARNING"):
        assert train_mod.effective_num_workers(4, batch) == 0
    assert "num_workers=0" in caplog.text

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage(8 * 2**30, 0, 8 * 2**30))
    assert train_mod.effective_num_workers(4, batch) == 4
    assert train_mod.effective_num_workers(0, batch) == 0

    def missing(_p):
        raise FileNotFoundError(_p)

    monkeypatch.setattr(shutil, "disk_usage", missing)
    assert train_mod.effective_num_workers(2, batch) == 2
