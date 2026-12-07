# Phase 2, step 2: Mask2Former fine-tuning and the confusion matrix → exogenous noise priors

`docs/INTEGRATION_PLAN.md` §5, Phase 2: *"Fine-tune Mask2Former; build the
confusion matrix → exogenous noise priors."* This step trains the segmentation
model behind the slice DAG's **Mask2Former match** node (§3.4). It then measures
how that model is wrong on imagery it never trained on, and turns the errors into
the noise distributions Phase 3's DoWhy-GCM mechanisms consume (§3.5).

**The priors are the deliverable; the checkpoint is a means to them.**

- [What got built](#what-got-built)
- [Status: what is done and what needs your GPU machine](#status-what-is-done-and-what-needs-your-gpu-machine)
- [Running it](#running-it)
- [Data management: train / val / test across space *and* vintage](#data-management-train--val--test-across-space-and-vintage)
- [Training](#training)
- [Evaluation](#evaluation)
- [Noise priors](#noise-priors)
- [Tracking progress](#tracking-progress)
- [Visualization for spot checks](#visualization-for-spot-checks)
- [Memory: everything streams](#memory-everything-streams)
- [Risks and open items](#risks-and-open-items)
- [Tests](#tests)
- [References](#references)

## What got built

```
src/csnav/segmentation/
├── config.py            # typed view of params.yaml's segmentation: / ground_truth.vintages blocks
├── splits.py            # spatial block split (canonical level-21 cells) x vintage roles; TileRecord; SplitStats + gates
├── dataset.py           # lazy TileDataset (one tile per __getitem__), label -> Mask2Former targets, augmentations
├── model.py             # Mask2FormerModel / PanopticResult (UML §7): HF wrapper, offline checkpoint I/O, native-res inference
├── metrics.py           # per-tile segment matching, Panoptic Quality, pixel confusion, edge-ignore band
├── confusion_matrix.py  # ConfusionMatrix (UML §7): per-block instance + pixel counts, block bootstrap
├── noise_priors.py      # NoisePriors: Beta/Dirichlet/Gamma posteriors, provenance, caveats, DetectionKernel sampler
├── evaluate.py          # single-pass stratified evaluation (shared by training validation and the eval stage)
└── train.py             # fine-tuning loop: AdamW, poly LR, bf16, resumable + fingerprinted, early stopping
src/csnav/viz/segmentation_view.py   # split map, block IoU map, dataset preview, prediction gallery, report
scripts/{make_splits, train_mask2former, evaluate_segmentation, build_noise_priors, visualize_segmentation}.py
```

Five DVC stages run in order (`uv run dvc dag`). Every value comes from
`params.yaml`'s `segmentation:` block.

| Stage | Produces |
|---|---|
| `make_splits` | `data/segmentation/splits.jsonl`, `split_stats.json`; fails on a gate |
| `train_segmentation` | `models/mask2former/{best,last}.pt`, `out/segmentation/train/*`, TensorBoard logs |
| `evaluate_segmentation` | `out/segmentation/eval/{eval_metrics.json, eval_summary.json, per_tile.csv, confusion/}` |
| `build_noise_priors` | **`data/segmentation/noise_priors.json`** |
| `visualize_segmentation` | `out/segmentation/viz/{report.html, split_map.html, block_iou_map.html, gallery/}` |

## Status: what is done and what needs your GPU machine

Done and tested offline (synthetic tiles, CPU, tiny random-init model):
- all code, all five stages, and the `params.yaml` / `dvc.yaml` wiring;
- 47 tests;
- an end-to-end pipeline test;
- a CPU overfit check with the tiny model. Validation PQ rose from 0 to 0.49 in 60 steps on 4 tiles, which shows that label conversion, the loss and panoptic post-processing agree with each other.

Needs your machine (data and/or GPU), in this order. These are milestones M0–M4 of the plan.

**M0 — data**
1. Merge/pull this branch.
2. `uv sync --extra dev --extra viz --extra ml --extra dvc` (adds `tensorboard`).
3. Refresh imagery levels so **2026** is included:
   `uv run python scripts/discover_imagery_levels.py --bbox -121.895 37.335 -121.885 37.342`.
   This rewrites `imagery.levels`. If it reports 2026 as having *no coverage* in the dev AOI, that is
   why it was missing before: pick a different second hold-out or change the AOI, and tell me.
4. Check whether CSJ Streets supports historic queries:
   `CSJStreetsClient(...).get_metadata()["archivingInfo"]` — see
   [the ground-truth doc](phase2_ground_truth_rasterization.md#pairing-imagery-vintages-with-a-matching-street-network).
5. `uv run dvc repro check_ground_truth` builds and checks labels for every vintage
   (~3,068 tiles each; 2011 differs because it is level 19).

**M1 — split**
`uv run dvc repro make_splits`, then open `out/segmentation/viz/split_map.html`
(`uv run dvc repro visualize_segmentation` also works once training exists).

**M2 — overfit gate**
```bash
uv run python scripts/train_mask2former.py --params params.yaml \
  --manifest data/segmentation/splits.jsonl --overfit 8 \
  --checkpoint-dir /tmp/overfit/models --out-dir /tmp/overfit/train --tensorboard-dir /tmp/overfit/tb
```
Loss should approach zero and val PQ approach its maximum. If not, stop and debug before M3.

**M3 — training**
`uv run dvc repro train_segmentation`, watching
`uv run tensorboard --logdir out/segmentation/tb`.

**M4 — evaluation, priors, review**
1. `uv run dvc repro`
2. `uv run dvc metrics show`
3. Open `out/segmentation/viz/report.html` and the gallery.
4. Commit `dvc.lock`, per CLAUDE.md.

## Running it

```bash
uv sync --extra dev --extra viz --extra ml --extra dvc
uv run dvc repro                    # everything stale, in order
uv run dvc repro make_splits        # or one stage (plus unmet upstream)
uv run dvc metrics show             # split / train / eval headline numbers
uv run dvc plots show               # per-epoch curves -> dvc_plots/index.html
uv run tensorboard --logdir out/segmentation/tb
```

**Changing scope or an experiment.** Per CLAUDE.md, edit `params.yaml` and run
`uv run dvc repro`. That covers hold-out vintages, block size, learning rate and
the rest. Don't route around it with `dvc exp run --set-param` or a direct script
call unless you specifically want a side-by-side or disposable run.

**Direct script calls** for development or the overfit check: every script has
an example in its docstring and `--help`. `--tiny` swaps in a tiny random-init
model for CPU smoke runs (no download).

## Data management: train / val / test across space *and* vintage

Two independent axes are held out.

- **Space.** Adjacent tiles share road continuations and visual context, so a
  random per-tile split leaks. It inflates every metric and would make the
  noise priors optimistically narrow, which is the wrong direction for an
  integrity-risk argument.
- **Vintage.** A flight sees a capture the model never trained on. The priors
  must therefore come from whole vintages held out of training.

### Vintage roles

Configured in `params.yaml` → `segmentation.train_vintages` / `holdout_vintages`.

| Role | Default vintages | Used for |
|---|---|---|
| train | 2001, 2006, 2017–2025 (`current` = 2025) | gradient updates, on spatial-train blocks |
| val | the same train vintages, spatial-val blocks | early stopping and best-checkpoint choice **only** |
| test (`test_id`) | train vintages, spatial-test blocks | "new place, known capture style" |
| **holdout** | **2026** (newest) + **2016** (oldest full-resolution) — every tile | "new capture"; the source of the **noise priors** |
| excluded | 2011 (level 19 only — a coarser scale regime); train-vintage buffer tiles | nothing |

To include 2011, add `v2011` to `train_vintages` as an explicit ablation and
compare the per-vintage numbers.

### Evaluation strata

Every val/test/hold-out tile is scored into one or more strata
(`csnav.segmentation.splits.eval_strata`):

| Stratum | Tiles | Question it answers |
|---|---|---|
| `val` | train vintages × spatial-val | checkpoint selection |
| `test_id` | train vintages × spatial-test | does it generalise to new *places*? |
| `holdout/<v>`, `holdout/pooled` | every tile of a hold-out vintage | does it generalise to a new *capture*? (temporal shift alone) |
| `holdout_strict/<v>`, `holdout_strict/pooled` | hold-out vintage × spatial-test | neither place nor capture seen: **the deployment-like number, and the default prior source** |

### The spatial block split

`csnav.segmentation.splits`:

- **Canonical grid.** Blocks are `split.block_tiles` × `block_tiles` cells of the
  **canonical level-21 web-mercator grid** (~15 m cells at San José). They are
  computed from each tile's own WGS84 bounds, *not* its fetched
  `level/row/col`, because vintages are pinned to different levels (2011 is
  level 19). Every vintage of the same place must land in the same block, or the
  same road leaks from train into test through a different year. Each tile's
  bounds are inset by 10 % before finding its cells, since reprojection grows a
  tile's bounds slightly into its neighbours.
- **Block assignment.** Each block goes to train/val/test by a seeded SHA-256
  hash cut at `split.fractions`.
- **Coarse tiles.** A coarse tile spanning blocks of different splits is `buffer`.
- **Buffer.** A train tile whose cells come within `split.buffer_tiles` cells of a
  val/test block is dropped (`buffer`). Val/test tiles are never trimmed.
- **A pure function of location.** Growing the AOI from the dev block to the
  full pilot AOI never moves an existing tile between splits, so dev results
  stay comparable. No list of the whole tile set is ever needed (CLAUDE.md
  "never materialize").

### Gates

`make_splits` exits non-zero on any of these failures:

- val, `test_id`, or any `holdout_strict/<v>` stratum is empty or has fewer than
  `split.min_intersections` intersection instances. Intersections are the rare
  class; a stratum without them cannot yield an intersection prior;
- no training tiles;
- the same block got different splits in different vintages. This cannot happen
  by construction, but it is checked anyway.

`split_stats.json` also reports, per vintage × role and per stratum:
- tile and instance counts;
- class pixel fractions;
- the fraction of instances rasterized with `default_width_m`. How much of each
  stratum rests on a guessed road width matters for how far to trust its priors.

### Storage and versioning

| Artifact | Path | Tracked by |
|---|---|---|
| Labels, per vintage | `data/ground_truth/<vintage>/` | DVC (`build_ground_truth@<vintage>`) |
| Split manifest (JSON lines, one `TileRecord` per tile) | `data/segmentation/splits.jsonl` | DVC out |
| Split stats | `data/segmentation/split_stats.json` | DVC out |
| Checkpoints | `models/mask2former/{best,last}.pt` | DVC out, `persist: true` |
| Per-epoch log, train metrics, preview | `out/segmentation/train/` | DVC plots / metrics |
| TensorBoard | `out/segmentation/tb/` | DVC out (`persist`, uncached) |
| Evaluation | `out/segmentation/eval/` | DVC outs / metrics |
| **Noise priors** | `data/segmentation/noise_priors.json` | DVC out |

### Label pairing across vintages

This caveat is central to the cross-vintage work. Every vintage is currently
labelled from **today's** CSJ Streets pull. That is fine for 2025/2026; for an
older year, a road that has since been built, moved or widened is mislabelled.
Handling:

- per-vintage metrics are reported separately, so label drift shows up as a
  vintage-dependent gap instead of hiding in an average;
- `segmentation.train.vintage_weights` can down-weight old vintages, and editing
  `train_vintages` restricts training to recent ones. Both are ablations;
- a 2016 hold-out error is a **mix of model shift and label drift**. 2026's is
  much less affected. The priors JSON records each hold-out vintage's streets
  source;
- the M0 archiving check may remove the problem
  (`scripts/fetch_csj_streets.py --historic-moment`).

## Training

`csnav.segmentation.train` / `scripts/train_mask2former.py`:

- **Initialisation.** Hugging Face `facebook/mask2former-swin-tiny-coco-panoptic`
  at `segmentation.model.revision`. Pin a commit hash for exact reproducibility.
  The classifier head is re-initialised for 3 classes: background (stuff), road
  and intersection, with road and intersection as instance classes. This is the
  only network access in the whole stage.
- **Inputs.**
  - Native 256 px tiles (~6 cm/px), normalised with ImageNet statistics and
    resized to `model.input_size` (default 512).
  - Targets are built on the fly from the label's semantic + instance bands:
    one binary mask per instance plus one background mask. There is no COCO
    export step.
  - Augmentations are rot90 × flip (nadir imagery has no preferred orientation)
    plus photometric jitter. Nothing resamples geometry, so labels stay exact.
- **Sampling.** Vintage-balanced (`WeightedRandomSampler`), so every vintage is
  equally likely per draw regardless of tile count, optionally scaled by
  `train.vintage_weights`.
- **Optimisation.**
  - AdamW, with the backbone at `lr × backbone_lr_mult`;
  - polynomial (0.9) decay;
  - bf16 autocast on GPU and gradient clipping;
  - early stopping on val PQ (road + intersection) after `patience` epochs.
- **Validation.** Each epoch scores at most `train.val_max_tiles` val tiles,
  chosen deterministically, so per-epoch cost stays bounded as the AOI grows.
- **Resuming.**
  - `last.pt` carries weights, optimizer, scheduler, history and early-stopping
    state; re-running continues from it.
  - Resume is **fingerprinted** (`run_fingerprint`: model config +
    run-defining train config + split-manifest bytes). A `last.pt` written
    under a different learning rate, split or model is discarded with a
    warning, never silently continued.
  - Raising `epochs` keeps the fingerprint, so extending a finished run
    resumes it.
- **Overfit gate (`--overfit N`).** Train and validate on the same N
  intersection-rich training tiles, without augmentation. Run this before the
  real run.

## Evaluation

`csnav.segmentation.evaluate` / `scripts/evaluate_segmentation.py`. Every tile
in a stratum is predicted once at native resolution and matched against its
label (`csnav.segmentation.metrics.match_tile`).

**Panoptic Quality** (PQ/SQ/RQ per class; Kirillov et al.). Same-class segments
match at IoU > 0.5. Background is one stuff segment per tile.

**Instance outcomes.** This is what the SCM uses, because the match step
compares *instances* with manifest landmarks.
- Thing instances are matched *class-agnostically* at IoU ≥ `eval.iou_thresh`
  (≥ 0.5, so matches are unique). A road predicted as an intersection is
  recorded as a **class swap**, not as a miss plus a false positive.
- Per true class: detected-as-road, detected-as-intersection, missed.
- Per predicted class: unmatched (false-positive) instances.
- The IoU histogram of matches, and score histograms for correct matches vs.
  false positives and swaps (for calibration).

**Pixel confusion.** A 3×3 matrix, kept as a diagnostic.

**Strict and edge-tolerant variants.** CSJ-derived road edges are
approximate, so every tile is scored twice:
- *strict*: every pixel counts;
- *edge*: a band of `eval.edge_ignore_px` native pixels around every label
  boundary is ignored. Per the PQ convention, an unmatched prediction that is
  mostly ignored pixels is not counted as a false positive.

Both are reported, labelled. The gap between them tells you how much of the
error is boundary noise in the labels rather than the model.

Outputs:
- `eval_metrics.json` — `{strict|edge: {stratum: metrics}}`;
- `eval_summary.json` — flat headline numbers for `dvc metrics`;
- `per_tile.csv` — one row per tile, written as it goes;
- `confusion/<variant>__<stratum>.json` — per-block counts.

## Noise priors

`csnav.segmentation.noise_priors` / `scripts/build_noise_priors.py` →
`data/segmentation/noise_priors.json` (`schema_version` 1).

For each stratum and each true thing class (road, intersection), stored as
**posteriors with their counts**, so uncertainty about the noise itself can
propagate into integrity risk:

| Field | Distribution | Meaning |
|---|---|---|
| `p_detect` | Beta(1 + detected, 1 + missed) | P(a true instance is detected) |
| `class_given_detected` | Dirichlet(1 + counts) over {road, intersection} | road ↔ intersection swaps |
| `fp_rate` | Gamma(0.5 + count, area_km²) (Jeffreys) | false-positive instances per km² of ground |
| `iou_hist`, `score_*_hist` | empirical | localisation quality, calibration |

Ground area comes from each tile's bounds in a local ENU frame
(`confusion_matrix.tile_area_m2`), per CLAUDE.md's "metric math in ENU" rule.

**Strata.**
- `holdout_strict/pooled` is the default the SCM uses.
- `holdout_strict/<vintage>` is per hold-out vintage.
- `edge:`-prefixed strata are the edge-tolerant counterparts.
- `segmentation.priors_from: holdout` switches the family to every hold-out tile.

**Intervals.** Every rate gets a **spatial block-bootstrap** interval
(`segmentation.bootstrap`). Whole blocks are resampled, not tiles, because
neighbouring tiles are correlated; resampling tiles would understate the
uncertainty.

**Observed rate vs. posterior mean.** The report shows the observed rate, its
bootstrap interval, *and* the posterior mean. With little data the posterior
mean is pulled toward the prior and can sit outside the bootstrap interval of
the raw rate. That is expected: the posterior is what the SCM samples from.

**Caveats travel with the file** (`caveats`, and in the report):
1. These are rates of disagreement with **CSJ-derived proxy labels**
   (centerline × recorded/default width, current streets for every vintage),
   not true perception error.
2. **Scale.** `scale_stratum: native_6cm` — native tiles, not a camera at
   200–4000 ft AGL. Do **not** feed these to the SCM as final. The planned
   mosaic/resample-to-flight-GSD follow-up adds altitude-band strata without a
   schema change.

**Consumer interface (Phase 3).** `NoisePriors.kernel(class, stratum)` returns a
`DetectionKernel`:
- `parameters(rng)` — one posterior draw, or the posterior means with
  `propagate_uncertainty=False`;
- `observe_instance(rng)` → the predicted class, or `None` if missed;
- `sample(rng, n_true, area_km2)` → counts.

This is the sampler a GCM stochastic mechanism wraps. A test already asserts
that sampling reproduces the stored rates (CLAUDE.md testing priority 4); the
real GCM-fitting test lands with Phase 3.

## Tracking progress

- **DVC metrics** (`uv run dvc metrics show` / `dvc metrics diff`):
  - `out/segmentation/split_metrics.json` — tiles and intersections per stratum, gate status;
  - `out/segmentation/train/train_metrics.json` — best epoch and its val metrics;
  - `out/segmentation/eval/eval_summary.json` — PQ / mIoU / p_detect / FP rate per
    headline stratum, strict and edge.

  `dvc params diff` explains any change.
- **DVC plots** (`uv run dvc plots show`). Two single-axis views from
  `train_log.csv`: training loss, and validation quality (PQ things/road/
  intersection, mIoU).
- **TensorBoard.** Live per-step loss, per-epoch curves, and **canary tiles**: a
  fixed, deterministic set of `train.canary_tiles` intersection-rich val tiles
  from distinct blocks. Their imagery | label | prediction | error panels are
  logged every `canary_every` epochs, so you watch the model learn the *same*
  tiles.
- **One-page report.** `out/segmentation/viz/report.html` covers params, split
  stats and gates, curves, evaluation tables (strict and edge), instance/pixel
  confusion heatmaps, calibration, and the priors with intervals.
- **Milestones M0–M4** above. Each has a pass/fail gate.

## Visualization for spot checks

All of these are bounded and streaming (`csnav.viz.segmentation_view`,
`scripts/visualize_segmentation.py`):

1. **Split map** (`split_map.html`). Spatial blocks coloured train/val/test,
   with buffer tiles in gray, for one vintage (they all share geometry). Look at
   this first: are the blocks really separated?
2. **Dataset preview** (`out/segmentation/train/dataset_preview.png`, written
   before training). Augmented samples with their target masks exactly as the
   loss sees them. It catches a label/augmentation misalignment before any GPU
   time is spent.
3. **Prediction gallery** (`gallery/index.html`). Imagery | ground truth |
   prediction | errors, where missed = blue, false positive = orange and class
   swap = aqua. It shows a **bounded** selection from `--stratum` (default
   `holdout_strict/pooled`): the `--worst` K lowest-IoU tiles, the
   `--intersections` K most intersection-rich, and a seeded `--sample`. Each
   tile shows its metadata, a flag checkbox that persists in the browser, and
   an "export flagged keys" button. It re-runs inference on only those tiles.
4. **Block IoU map** (`block_iou_map.html`). Mean per-tile foreground IoU per
   spatial block, on a sequential blue scale: where it fails geographically.
5. **Report charts.** Confusion heatmaps (row-normalised, with counts), score
   histograms and a reliability curve, and training curves.

The split map and block IoU map aggregate to *blocks*, so they scale with area,
not tile count. The gallery's selection keeps only bounded heaps while streaming
`per_tile.csv`.

Colours are the validated first three slots of the data-viz reference palette
(blue `#257de0`, orange `#f47230`, aqua `#00b894`), which pass all-pairs
colour-vision-deficiency checks. Two of them sit below 3:1 contrast on white,
so every view also carries a legend, labels or a table. Road and intersection
label colours match `csnav.viz.style` and the ground-truth gallery.

## Memory: everything streams

Per CLAUDE.md, no stage holds the per-tile dataset in memory:

- `make_splits` streams sidecars with `os.scandir` and writes JSON lines as it
  goes.
- `TileDataset` holds manifest records only (keys, bounds, counts — no pixels)
  and loads one tile per `__getitem__`.
- Evaluation streams in batches of `eval.batch_size`. Every cross-tile
  accumulator is fixed-size: PQ counts, and per-block count arrays with IoU and
  score *histograms*, not sample lists. Per-tile rows go straight to CSV.
- Tests prove this with a single-use iterable that raises if consumed twice, and
  synthetic runs of 3,000 tiles through `evaluate` and 20,000 through
  `ConfusionMatrix` under a `tracemalloc` ceiling.

Known scaling note: the training/validation record *lists* (a few hundred bytes
per tile) are fine for the dev AOI and tolerable at full-AOI × vintages
(~millions of records → ~1 GB). Move them to a memory-mapped index before the
full pilot AOI if that becomes tight.

## Risks and open items

- **Label noise is baked into the priors.** See "Label pairing across vintages"
  and the edge-tolerant variant.
- **Scale mismatch.** Native-tile priors are not flight-altitude priors. Next
  step: stitch tiles into mosaics, resample to flight GSDs from the scenario
  camera, and add altitude-band strata.
- **Small geography.** About 3,000 places in the dev AOI. Pretrained
  initialisation is essential, intersections are the weak class, and expect wide
  intervals on `holdout_strict`. The full pilot AOI fixes this.
- **2026 coverage** in the dev AOI is unconfirmed until M0 step 3.
- **2011** (level 19) is excluded by default; including it is an ablation.

## Troubleshooting

**`RuntimeError: unable to allocate shared memory(shm) ... No space left on device (28)`**
(raised from `torch/multiprocessing/reductions.py`, usually right after the first epoch's
validation). This is not GPU or host RAM running out: DataLoader worker processes
(`segmentation.train.num_workers`) hand each batch to the trainer through `/dev/shm`, and
Docker caps that at 64 MB per container by default - far less than a few in-flight 512 px
batches. Check with `df -h /dev/shm`.

- **Fix:** `.devcontainer/devcontainer.json` sets `"runArgs": ["--shm-size=8g"]`; rebuild the
  container (VS Code: *Dev Containers: Rebuild Container*) for it to apply. Outside the dev
  container, pass `--shm-size=8g` (or `--ipc=host`) to `docker run`.
- **Guard:** `csnav.segmentation.train.effective_num_workers` checks `/dev/shm` before building
  the DataLoader and, if it is too small, logs a warning and falls back to `num_workers=0`
  (single-process loading: slower, but the run completes instead of crashing).
- **Stopgap:** set `segmentation.train.num_workers: 0` in `params.yaml`. `num_workers` is not
  part of the run fingerprint, so this does not discard a resumable checkpoint.

## Tests

```bash
uv sync --extra dev --extra viz --extra ml
uv run pytest tests/segmentation tests/scripts/test_segmentation_pipeline.py
```

All 47 run offline on synthetic multi-vintage tiles written to real GeoTIFFs
(`tests/segmentation/conftest.py`). They use a ~0.35 M-parameter random-init
model (`model.tiny_config`), so nothing is downloaded. Coverage:

- **Splits.** Determinism; AOI-growth invariance; the buffer property;
  untrimmed val/test; level-19 vs. level-21 consistency and coarse straddlers;
  hold-outs never in train/val; gates; missing imagery.
- **Metrics.** Hand-computed IoU, class swaps, misses/FPs, the ignore rule, the
  PQ formula.
- **Confusion and priors.** ENU area, block bootstrap (seeded, and wider for
  spatially clustered errors), round trips, kernel sampling reproducing the
  stored rates.
- **Dataset.** Target conversion, augmentation alignment, laziness.
- **Model and training.** Native-resolution inference contract, offline
  checkpoint round trip, tracking outputs, resume, fingerprint-guarded fresh
  start, vintage weights, bounded-memory evaluation.
- **End to end.** All five scripts in DVC order, plus the gate's non-zero exit.

## References

- Mask2Former: Cheng et al., *Masked-attention Mask Transformer for Universal Image Segmentation*, https://arxiv.org/abs/2112.01527
- Hugging Face Mask2Former docs: https://huggingface.co/docs/transformers/model_doc/mask2former
- Pretrained checkpoint: https://huggingface.co/facebook/mask2former-swin-tiny-coco-panoptic
- Panoptic Quality: Kirillov et al., *Panoptic Segmentation*, https://arxiv.org/abs/1801.00868
- Spatial cross-validation: Roberts et al. 2017, *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*, https://doi.org/10.1111/ecog.02881
- DVC metrics: https://dvc.org/doc/command-reference/metrics, plots: https://dvc.org/doc/command-reference/plots
- TensorBoard with PyTorch: https://pytorch.org/docs/stable/tensorboard.html
- DoWhy-GCM: https://www.pywhy.org/dowhy/main/user_guide/modeling_gcm/index.html
