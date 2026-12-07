"""Phase 2 segmentation: Mask2Former fine-tuning, evaluation, and noise priors.

`docs/INTEGRATION_PLAN.md` §5, Phase 2 step 2: "Fine-tune Mask2Former; build
the confusion matrix -> exogenous noise priors". See
`docs/phase2_segmentation.md` for the design (spatial x vintage hold-out,
instance-level confusion, the `NoisePriors` schema) and how to run it.

Module map:

* `config`            - typed view of ``params.yaml``'s ``segmentation:`` /
                        ``ground_truth.vintages`` blocks.
* `splits`            - spatial block split (canonical level-21 cells) plus
                        vintage roles; a pure function of location.
* `dataset`           - lazy per-tile torch dataset over the split manifest.
* `model`             - `Mask2FormerModel` / `PanopticResult` (UML §7).
* `metrics`           - per-tile segment matching, Panoptic Quality,
                        pixel confusion accumulators.
* `confusion_matrix`  - `ConfusionMatrix`: streaming, per-block instance and
                        pixel counts (UML §7).
* `noise_priors`      - `NoisePriors`: the schema-versioned JSON Phase 3's
                        GCM mechanisms consume, and its sampling kernels.
* `evaluate`          - the single-pass evaluation loop shared by training
                        validation and the evaluation stage.
* `train`             - the fine-tuning loop.

Torch/transformers are only imported by `dataset`, `model`, `evaluate` and
`train` (the ``ml`` extra), so `splits`, `metrics`, `confusion_matrix` and
`noise_priors` stay usable without a deep-learning stack.
"""
