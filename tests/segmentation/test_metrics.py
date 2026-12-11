"""Hand-checked matching, Panoptic Quality and pixel confusion on tiny synthetic tiles."""

from __future__ import annotations

import numpy as np
import pytest

from csnav.segmentation.metrics import PanopticQualityAccumulator, edge_ignore_mask, match_tile

ROAD, INT = 1, 2


def blank(n=10):
    return np.zeros((n, n), dtype=np.uint32), np.zeros((n, n), dtype=np.uint32)


def put(sem, inst, rows, cols, cls, iid):
    sem[rows, cols] = cls
    inst[rows, cols] = iid


def test_perfect_prediction():
    sem, inst = blank()
    put(sem, inst, slice(4, 6), slice(None), ROAD, 1)
    put(sem, inst, slice(0, 2), slice(0, 2), INT, 2)
    m = match_tile(sem, inst, sem.copy(), inst.copy(), {1: 0.9, 2: 0.8})
    assert list(m.pq_tp) == [1, 1, 1] and m.pq_fp.sum() == 0 and m.pq_fn.sum() == 0
    assert np.allclose(m.pq_iou_sum, [1, 1, 1])
    assert sorted((p.gt_class, p.pred_class) for p in m.pairs) == [(1, 1), (2, 2)]
    assert m.missed == [] and m.false_positives == []
    assert m.thing_iou() == 1.0
    assert m.pixel.trace() == 100


def test_partial_overlap_iou_is_exact():
    gt_sem, gt_inst = blank()
    put(gt_sem, gt_inst, slice(0, 4), slice(0, 5), ROAD, 1)  # 20 px
    pr_sem, pr_inst = blank()
    put(pr_sem, pr_inst, slice(0, 4), slice(1, 6), ROAD, 7)  # 20 px, overlap 16
    m = match_tile(gt_sem, gt_inst, pr_sem, pr_inst)
    expected = 16 / 24
    assert m.pq_tp[ROAD] == 1 and m.pq_iou_sum[ROAD] == pytest.approx(expected)
    assert m.pairs[0].iou == pytest.approx(expected)


def test_class_swap_is_a_pair_not_a_miss():
    sem, inst = blank()
    put(sem, inst, slice(4, 6), slice(None), ROAD, 1)
    pr_sem = sem.copy()
    pr_sem[pr_sem == ROAD] = INT
    m = match_tile(sem, inst, pr_sem, inst.copy(), {1: 0.7})
    assert [(p.gt_class, p.pred_class) for p in m.pairs] == [(ROAD, INT)]
    assert m.missed == [] and m.false_positives == []
    # PQ is same-class only: the road is an FN and the intersection an FP.
    assert m.pq_fn[ROAD] == 1 and m.pq_fp[INT] == 1
    assert m.pixel[ROAD, INT] == 20


def test_miss_and_false_positive():
    gt_sem, gt_inst = blank()
    put(gt_sem, gt_inst, slice(0, 2), slice(None), ROAD, 1)
    pr_sem, pr_inst = blank()
    put(pr_sem, pr_inst, slice(8, 10), slice(0, 3), INT, 3)
    m = match_tile(gt_sem, gt_inst, pr_sem, pr_inst, {3: 0.4})
    assert m.missed == [ROAD]
    assert m.false_positives == [(INT, 0.4)]
    assert m.pairs == []
    assert m.thing_iou() == 0.0


def test_below_threshold_overlap_is_miss_plus_fp():
    gt_sem, gt_inst = blank()
    put(gt_sem, gt_inst, slice(0, 4), slice(0, 4), ROAD, 1)
    pr_sem, pr_inst = blank()
    put(pr_sem, pr_inst, slice(2, 6), slice(2, 6), ROAD, 1)  # IoU 4/28
    m = match_tile(gt_sem, gt_inst, pr_sem, pr_inst)
    assert m.missed == [ROAD] and len(m.false_positives) == 1
    with pytest.raises(ValueError):
        match_tile(gt_sem, gt_inst, pr_sem, pr_inst, iou_thresh=0.3)


def test_ignored_false_positive_is_not_counted():
    gt_sem, gt_inst = blank()
    pr_sem, pr_inst = blank()
    put(pr_sem, pr_inst, slice(0, 2), slice(0, 2), ROAD, 1)
    ignore = np.zeros((10, 10), dtype=bool)
    ignore[0:2, 0:2] = True
    assert match_tile(gt_sem, gt_inst, pr_sem, pr_inst).false_positives
    m = match_tile(gt_sem, gt_inst, pr_sem, pr_inst, ignore=ignore)
    assert m.false_positives == [] and m.pq_fp.sum() == 0


def test_edge_ignore_mask_width():
    sem, inst = blank(12)
    put(sem, inst, slice(5, 7), slice(None), ROAD, 1)
    one = edge_ignore_mask(sem, inst, 1)
    assert one[4].all() and one[5].all() and one[6].all() and one[7].all() and not one[3].any() and not one[8].any()
    two = edge_ignore_mask(sem, inst, 2)
    assert two[3].all() and two[8].all() and not two[2].any()
    assert not edge_ignore_mask(sem, inst, 0).any()


def test_pq_accumulator_formula():
    acc = PanopticQualityAccumulator()
    sem, inst = blank()
    put(sem, inst, slice(0, 4), slice(0, 5), ROAD, 1)
    pr_sem, pr_inst = blank()
    put(pr_sem, pr_inst, slice(0, 4), slice(1, 6), ROAD, 1)
    acc.update(match_tile(sem, inst, pr_sem, pr_inst))  # TP iou 2/3
    sem2, inst2 = blank()
    put(sem2, inst2, slice(0, 2), slice(None), ROAD, 1)
    acc.update(match_tile(sem2, inst2, *blank()))  # FN
    out = acc.compute()
    assert out["pq/road"] == pytest.approx((2 / 3) / (1 + 0.5))
    assert out["sq/road"] == pytest.approx(2 / 3)
    assert out["rq/road"] == pytest.approx(1 / 1.5)
    assert out["tiles"] == 2
