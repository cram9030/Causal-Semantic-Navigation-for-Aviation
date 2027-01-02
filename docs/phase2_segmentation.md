# Phase 2: Mask2Former segmentation and the exogenous noise priors

This document is the reference for the project's segmentation component:
- what it is for;
- how its data is split;
- how the model is trained and evaluated;
- what it produces and how to read it;
- the decisions behind each of those.

It assumes no knowledge of how the code was developed. Read
[`INTEGRATION_PLAN.md`](INTEGRATION_PLAN.md) for the project as a whole, and
[`phase2_ground_truth_rasterization.md`](phase2_ground_truth_rasterization.md)
for how the training labels are made.

- [Purpose](#purpose)
- [Pipeline at a glance](#pipeline-at-a-glance)
- [Requirements](#requirements)
- [Running it](#running-it)
- [Train / val / test: holding out space *and* vintage](#train--val--test-holding-out-space-and-vintage)
- [Training](#training)
- [Evaluation](#evaluation)
- [Noise priors](#noise-priors)
- [Tracking progress](#tracking-progress)
- [Visualization for spot checks](#visualization-for-spot-checks)
- [Memory: everything streams](#memory-everything-streams)
- [Configuration reference](#configuration-reference)
- [Risks and open items](#risks-and-open-items)
- [Troubleshooting](#troubleshooting)
- [Tests](#tests)
- [Code layout](#code-layout)
- [References](#references)

## Purpose

The system estimates an aircraft's state `x_t = (lat, lon, height)` with a
chain of per-time-slice causal models (`INTEGRATION_PLAN.md` §3). In each slice:
1. a prediction of `x_t` selects the candidate roads and intersections that
   could be in view, from a precomputed manifest;
2. a segmentation model finds roads and intersections in the camera image;
3. the two are matched, and the match is evidence for `x_t`.

This component provides step 2, the **Mask2Former match** node (§3.4). The way
it is used shapes the design.

- **The output that matters is the noise model, not the checkpoint.** The
  causal model needs to know *how* the segmenter is wrong:
  - how often it misses a real road or intersection;
  - how often it confuses one for the other;
  - how often it reports one that isn't there.

  Those rates become the exogenous noise distributions of the slice DAG's
  DoWhy-GCM mechanisms (§3.5). The artifact other phases consume is
  **`data/segmentation/noise_priors.json`**.
- **Errors are measured per instance, not per pixel**, because the match step
  compares instances (one road segment, one intersection) against manifest
  landmarks.
- **The noise must describe conditions the model has not seen**: new places
  *and* new captures. That is why both are held out (see
  [Train / val / test](#train--val--test-holding-out-space-and-vintage)).

Classes are panoptic:
- `background` is the single "stuff" class;
- `road` and `intersection` are "thing" (instance) classes.

The labels come from City of San José street centerlines, buffered by their
recorded widths over the city's aerial imagery.

## Pipeline at a glance

Five DVC stages, in order (`uv run dvc dag`). Every setting comes from the
`segmentation:` block of `params.yaml`, and from `ground_truth.vintages` for
the catalogue of labelled imagery years.

| Stage | Does | Produces |
|---|---|---|
| `make_splits` | assigns every labelled tile a spatial split and a vintage role; checks the result | `data/segmentation/splits.jsonl`, `split_stats.json`, `out/segmentation/split_metrics.json` |
| `train_segmentation` | fine-tunes Mask2Former on the training tiles, validating each epoch | `models/mask2former/{best,last}.pt`, `out/segmentation/train/`, `out/segmentation/tb/` |
| `evaluate_segmentation` | predicts every evaluation tile once and scores it per stratum | `out/segmentation/eval/{eval_metrics.json, eval_summary.json, per_tile.csv, confusion/}` |
| `build_noise_priors` | turns the hold-out confusion counts into posteriors with intervals | **`data/segmentation/noise_priors.json`** |
| `visualize_segmentation` | review views | `out/segmentation/viz/{report.html, split_map.html, block_iou_map.html, gallery/}` |

Upstream, the ground-truth stages (`fetch_imagery`, `fetch_streets`,
`build_ground_truth@<label set>`, `check_ground_truth@<label set>`) produce one
label directory per street snapshot and tile level under
`data/ground_truth/<label set>/`. Vintages with the same streets and level share
it: `ground_truth.vintages.<vintage>.label_set` in `params.yaml` names it.
Labels cover the whole AOI, so a tile a vintage has no imagery for appears in
the split manifest as `excluded` / `no_imagery`.

## Requirements

- **Python extras:** `uv sync --extra dev --extra viz --extra ml --extra dvc`.
  The `ml` extra brings PyTorch, transformers and TensorBoard.
- **GPU:** an NVIDIA GPU for real training. CPU runs only work with the tiny
  test model (`--tiny`).
- **Shared memory:** at least a few GB of `/dev/shm` for DataLoader workers. The
  repo's dev container sets 8 GB (`.devcontainer/devcontainer.json`,
  `runArgs: --shm-size=8g`). See [Troubleshooting](#troubleshooting).
- **Network:** once, to download the pretrained weights from Hugging Face. This
  is the only network access in these stages. Setting `HF_TOKEN` avoids
  anonymous rate limits, but isn't required.
- **Data:** fetched imagery and built labels for every vintage the
  `segmentation:` block names. A hold-out vintage must cover the AOI, or
  `make_splits` fails its gates.

## Running it

```bash
uv run dvc repro                    # every stale stage, in order
uv run dvc repro make_splits        # one stage (plus any stale upstream)
uv run dvc metrics show             # split / train / eval headline numbers
uv run dvc plots show               # per-epoch curves -> dvc_plots/index.html
uv run tensorboard --logdir out/segmentation/tb
```

**Changing an experiment.** Edit `params.yaml` (hold-out vintages, block size,
learning rate, ...) and run `uv run dvc repro`; this is the project convention
in `CLAUDE.md`. Use `dvc exp run --set-param`, `--temp` or a direct script call
only for a deliberate side-by-side or throwaway run.

**Recommended order for a new dataset or configuration.** Each step is a
cheap check on the next, more expensive one.

1. **Labels.** `uv run dvc repro check_ground_truth` for each vintage. It should
   report no error-severity issues.
2. **Split.** `uv run dvc repro make_splits`. It fails if a gate fails (see
   [Gates](#gates)). Then open `out/segmentation/viz/split_map.html` and check
   the blocks; the stage can be run on its own with `--allow-gate-failures` to
   inspect a failing split.
3. **Overfit check.** Train and validate on the same few tiles. Loss should
   head toward 0 and validation PQ toward its maximum. If it doesn't, the bug is
   in label conversion or loss wiring, not generalisation, and a full run would
   waste GPU time.

   ```bash
   uv run python scripts/train_mask2former.py --params params.yaml \
     --manifest data/segmentation/splits.jsonl --overfit 8 \
     --checkpoint-dir /tmp/overfit/models --out-dir /tmp/overfit/train \
     --tensorboard-dir /tmp/overfit/tb
   ```

   Point it at scratch directories so it can't touch the real checkpoint.
4. **Train.** `uv run dvc repro train_segmentation`, watching TensorBoard.
5. **Evaluate, build priors, review.** `uv run dvc repro`, then the report,
   maps and gallery (see [Visualization](#visualization-for-spot-checks)).
   Commit `dvc.lock` so the run can be reproduced.

Every script also runs directly: each has an example in its module docstring
and `--help`. `--tiny` swaps in a small random-init model for CPU smoke runs
with no download.

## Train / val / test: holding out space *and* vintage

Two independent axes are held out.

- **Space.** Neighbouring tiles share road continuations and visual context.
  A random per-tile split leaks across that boundary, inflates every metric and
  makes the noise priors optimistically narrow. For an integrity-risk argument
  that is the wrong direction to err in.
- **Vintage (capture).** In flight, the camera sees imagery the model never
  trained on: a different season, sensor, sun angle and year. Whole imagery
  vintages are therefore held out, and the priors come from them.

### Vintage roles

`segmentation.train_vintages` and `segmentation.holdout_vintages` (keys of
`ground_truth.vintages`) assign each vintage a role:

| Role | Default vintages | Used for |
|---|---|---|
| train | 2001, 2006, 2017–2025 (`current` = 2025) | gradient updates, on spatial-train blocks |
| val | the train vintages, on spatial-val blocks | early stopping and best-checkpoint choice **only** |
| test (`test_id`) | the train vintages, on spatial-test blocks | "new place, known capture style" |
| **holdout** | **2026** (newest) and **2016** (oldest at full resolution), every tile | "new capture"; the source of the **noise priors** |
| excluded | any vintage in neither list. By default this is 2011, whose imagery only reaches web-mercator level 19 (a coarser scale) | nothing |

The two hold-outs bracket the training years: one newer, one older. A
hold-out never contributes to training or checkpoint selection. To include
2011 as an experiment, add `v2011` to `train_vintages` and compare the
per-vintage numbers.

### Evaluation strata

Each evaluation tile is scored into one or more strata
(`csnav.segmentation.splits.eval_strata`):

| Stratum | Tiles | Question it answers |
|---|---|---|
| `val` | train vintages × spatial-val | checkpoint selection |
| `test_id` | train vintages × spatial-test | does it generalise to new *places*? |
| `holdout/<v>`, `holdout/pooled` | every tile of a hold-out vintage | does it generalise to a new *capture*? |
| `holdout_strict/<v>`, `holdout_strict/pooled` | hold-out vintage × spatial-test | neither place nor capture seen: **the deployment-like number and the default prior source** |

### The spatial block split

`csnav.segmentation.splits`:

- **Canonical grid.** A block is `split.block_tiles` × `block_tiles` cells of
  the **canonical level-21 web-mercator grid** (~15 m cells at San José). A
  tile's cells are computed from its own WGS84 bounds, inset by 10 %, not from
  the `level/row/col` it was fetched at.
  - Vintages can be fetched at different levels; 2011 is level 19.
  - Every vintage of one place must land in the same block, or the same road
    leaks from train into test through a different year.
  - The inset absorbs the slight growth of tile bounds into neighbouring cells
    caused by reprojection.
- **Block assignment.** Each block goes to train, val or test by a seeded
  SHA-256 hash cut at `split.fractions`.
- **Buffer.** A train tile within `split.buffer_tiles` cells of a val/test
  block is dropped, and recorded as `buffer`. Val/test tiles are never
  trimmed.
- **Coarse tiles.** A coarse tile that straddles blocks with different splits
  is also `buffer`.
- **A pure function of location.**
  - Growing the AOI never moves an existing tile to another split, so results
    stay comparable as data grows.
  - The split never needs a list of the whole tile set.

### Gates

`make_splits` exits non-zero on any of these:
- val, `test_id`, or any `holdout_strict/<v>` stratum is empty, or has fewer
  than `split.min_intersections` intersection instances. Intersections are the
  rare class, and a stratum without them cannot produce an intersection prior.
- There are no training tiles.
- The same block was given different splits in different vintages. This
  cannot happen by construction, but it is checked.

If a gate fails on a small AOI, change `block_tiles` or `seed` or grow the AOI
rather than lowering `min_intersections`.

`split_stats.json` also reports, per vintage × role and per stratum:
- tile and instance counts;
- class pixel fractions;
- the fraction of instances rasterized with `default_width_m` (a guessed road
  width), which bounds how far that stratum's priors can be trusted.

### Label pairing across vintages

Every vintage is labelled from the **current** CSJ Streets pull, because CSJ
has not been shown to serve historic street networks. That is accurate for
recent imagery. For an older year, a road that has since been built, moved or
widened is mislabelled. How this is handled:

- metrics are reported per vintage, so label drift shows up as a
  vintage-dependent gap rather than hiding in an average;
- `segmentation.train.vintage_weights` can down-weight old vintages, and
  `train_vintages` can be restricted to recent ones;
- the 2016 hold-out's error is a **mix of model shift and label drift**, while
  2026's is much less affected. The priors file records each hold-out
  vintage's streets source;
- if the streets layer supports archiving (`archivingInfo`),
  `scripts/fetch_csj_streets.py --historic-moment` can fetch a matching
  network; add it to `ground_truth.label_sets` and point that vintage's
  `label_set` at it. See
  [the ground-truth doc](phase2_ground_truth_rasterization.md#pairing-imagery-vintages-with-a-matching-street-network).

### Storage and versioning

Imagery is read through `csnav.data.imagery`: native JPEG/PNG tiles are
reprojected on load, onto the grid the labels were built on. That costs about
13 ms of CPU per tile, in the DataLoader workers, against 1.2 ms for a stored
GeoTIFF ([measured](phase0_arcgis_tile_client.md#stored-as-served-reprojected-on-read)).

| Artifact | Path | Tracked by |
|---|---|---|
| Imagery, as served | `data/raw/dpw_imagery_native/<service>/` | DVC (`fetch_imagery`) |
| Labels, per street snapshot and level | `data/ground_truth/<label set>/` | DVC (`build_ground_truth@<label set>`) |
| Split manifest (JSON lines, one `TileRecord` per tile) | `data/segmentation/splits.jsonl` | DVC out |
| Split stats | `data/segmentation/split_stats.json` | DVC out |
| Checkpoints | `models/mask2former/{best,last}.pt` | DVC out, `persist: true` |
| Per-epoch log, train metrics | `out/segmentation/train/` | git (DVC plots / metrics) |
| Dataset preview | `out/segmentation/train/dataset_preview.png` | DVC out |
| TensorBoard | `out/segmentation/tb/` | DVC out (persisted) |
| Evaluation | `out/segmentation/eval/` | DVC outs / metrics |
| **Noise priors** | `data/segmentation/noise_priors.json` | DVC out |

## Training

`csnav.segmentation.train` / `scripts/train_mask2former.py`.

### Initialisation

Training starts from Hugging Face `facebook/mask2former-swin-tiny-coco-panoptic`
at `segmentation.model.revision`. Pin that to a commit hash for an exactly
reproducible start.

Loading prints a transformers load report. This is the expected content:

| Report entry | Why | Effect |
|---|---|---|
| `class_predictor.{weight,bias}` MISMATCH (134 → 4) | COCO has 133 classes + "no object"; this model has 3 + "no object" | re-initialised; the only learned weights that start from scratch |
| `criterion.empty_weight` MISMATCH | per-class loss weights, a buffer built from the config | rebuilt at the new size; nothing learned is lost |
| `swin.layernorm.{weight,bias}` MISSING | Swin's final classification-only LayerNorm. Mask2Former takes per-stage features through its own `hidden_states_norms`, which load normally | unused; transformers' `SwinBackbone` lists it in `_keys_to_ignore_on_load_missing` |
| `relative_position_index` UNEXPECTED | fixed lookup tables derived from the window size, now rebuilt at init instead of read from the checkpoint | none; the learned `relative_position_bias_table` loads |

Anything else reported as MISSING or MISMATCH means the wrong checkpoint or
revision.

The first epoch's numbers reflect the fresh head: a high loss and validation
PQ ≈ 0 are normal.

### Inputs

- Native 256 px tiles (~6 cm/px), normalised with ImageNet statistics and
  resized to `model.input_size` (default 512).
- Targets are built on the fly from each label's semantic and instance bands:
  one binary mask per instance plus one background mask. There is no
  intermediate export.
- Augmentation is rot90 × flip, because nadir imagery has no preferred
  orientation, plus photometric jitter. Nothing resamples geometry, so labels
  stay exact.

### Sampling

Sampling is vintage-balanced (`WeightedRandomSampler`): every vintage is
equally likely per draw regardless of its tile count. Each vintage's weight can
be scaled further by `train.vintage_weights`.

### Optimisation

- AdamW, with the backbone at `lr × backbone_lr_mult`;
- polynomial (0.9) learning-rate decay;
- bf16 autocast on GPU, and gradient clipping;
- early stopping on validation PQ (road + intersection) after `patience`
  epochs without improvement. `best.pt` is the best epoch.

### Validation

Each epoch scores at most `train.val_max_tiles` val tiles, chosen
deterministically, so per-epoch cost stays bounded as the AOI grows.

### Resuming

- `last.pt` carries the weights, optimizer, scheduler, epoch history and
  early-stopping state. Re-running continues from it, which is why the
  checkpoint directory is a `persist: true` DVC out.
- Resuming is **fingerprinted** (`run_fingerprint`). The fingerprint covers the
  model config, every run-defining train setting and the split manifest's
  bytes. A `last.pt` written under a different learning rate, split or model
  is discarded with a warning, never silently continued.
- `epochs`, `patience`, `num_workers` and the canary cadence are outside the
  fingerprint. Raising `epochs` extends a finished run.

### Overfit mode

`--overfit N` trains and validates on the same N intersection-rich training
tiles, with no augmentation. It is the sanity check from
[Running it](#running-it).

## Evaluation

`csnav.segmentation.evaluate` / `scripts/evaluate_segmentation.py`. Every tile
in a stratum is predicted once at native resolution and matched against its
label (`csnav.segmentation.metrics.match_tile`).

- **Panoptic Quality** (PQ, with SQ and RQ per class; Kirillov et al.).
  Same-class segments match at IoU > 0.5, and background is one stuff segment
  per tile. All three range over 0–1.
- **Instance outcomes.** This is what the causal model uses.
  - Thing instances are matched *class-agnostically* at IoU ≥
    `eval.iou_thresh`. A threshold of at least 0.5 keeps matches unique.
  - A road predicted as an intersection is a **class swap**, not a miss plus a
    false positive.
  - Per true class, outcomes are counted as detected-as-road,
    detected-as-intersection or missed.
  - Per predicted class, unmatched instances are false positives.
  - Histograms are kept of match IoU and of confidence scores, for correct
    matches versus false positives and swaps (for calibration).
- **Pixel confusion.** A 3×3 matrix, kept as a diagnostic.

**Strict and edge-tolerant variants.** CSJ-derived road edges are approximate,
so every tile is scored twice:
- *strict*: every pixel counts;
- *edge*: a band of `eval.edge_ignore_px` native pixels around every label
  boundary is ignored. An unmatched prediction made mostly of ignored pixels is
  not a false positive (the PQ convention).

The gap between the two shows how much of the error is label-boundary noise
rather than the model.

**Outputs:**
- `eval_metrics.json` — `{strict|edge: {stratum: metrics}}`;
- `eval_summary.json` — flat headline numbers for `dvc metrics`;
- `per_tile.csv` — one row per tile, written as it goes;
- `confusion/<variant>__<stratum>.json` — per-block counts.

## Noise priors

`csnav.segmentation.noise_priors` / `scripts/build_noise_priors.py` →
`data/segmentation/noise_priors.json` (`schema_version` 1).

For each stratum and each true thing class (road, intersection), the rates are
stored as **posteriors with their counts**, so uncertainty about the noise
itself can propagate into integrity risk:

| Field | Distribution | Meaning |
|---|---|---|
| `p_detect` | Beta(1 + detected, 1 + missed) | P(a true instance is detected) |
| `class_given_detected` | Dirichlet(1 + counts) over {road, intersection} | road ↔ intersection swaps |
| `fp_rate` | Gamma(0.5 + count, area_km²) (Jeffreys) | false-positive instances per km² of ground |
| `iou_hist`, `score_*_hist` | empirical | localisation quality, calibration |

Ground area comes from each tile's bounds, measured in a local ENU frame
(`confusion_matrix.tile_area_m2`), never in raw degrees.

### Strata

- `holdout_strict/pooled` is the default the causal model uses.
- `holdout_strict/<vintage>` gives each hold-out vintage separately.
- `edge:`-prefixed strata are the edge-tolerant counterparts.
- `segmentation.priors_from: holdout` switches the source to every hold-out
  tile, not only the spatial-test ones.

### Intervals

Every rate gets a **spatial block-bootstrap** interval
(`segmentation.bootstrap`). Whole blocks are resampled, not tiles, because
neighbouring tiles are correlated and resampling tiles would understate the
uncertainty. An interval is `null` where the rate is undefined, for example a
stratum with no true intersections.

### Observed rate vs. posterior mean

The report shows the observed rate, its bootstrap interval *and* the posterior
mean. With little data, the posterior mean is pulled toward the prior and can
sit outside the raw rate's bootstrap interval. That is expected: the posterior
is what the causal model samples from.

### Caveats

These caveats travel with the file (`caveats`) and are repeated in the report:
1. **Proxy labels.** The rates measure disagreement with **CSJ-derived proxy
   labels** (centerline × recorded or default width, with current streets for
   every vintage), not true perception error.
2. **Scale.** `scale_stratum: native_6cm` means native tiles, not a camera at
   200–4000 ft AGL. These are **not flight-altitude priors**. The planned
   mosaic/resample-to-flight-GSD step adds altitude-band strata without a
   schema change.

### Consumer interface

`NoisePriors.kernel(class, stratum)` returns a `DetectionKernel`:
- `parameters(rng)` returns one posterior draw, or the posterior means with
  `propagate_uncertainty=False`;
- `observe_instance(rng)` returns the predicted class, or `None` if the
  instance was missed;
- `sample(rng, n_true, area_km2)` returns counts.

This is the sampler a GCM stochastic mechanism wraps. A test asserts that
sampling reproduces the stored rates.

## Tracking progress

- **DVC metrics** (`uv run dvc metrics show` / `dvc metrics diff`):
  - `out/segmentation/split_metrics.json` — tiles and intersections per
    stratum, and gate status;
  - `out/segmentation/train/train_metrics.json` — the best epoch and its
    validation metrics;
  - `out/segmentation/eval/eval_summary.json` — PQ, mIoU, `p_detect` and
    false-positive rate per headline stratum, strict and edge.

  Use `dvc params diff` to see which settings explain a change.
- **DVC plots** (`uv run dvc plots show`). Two views from `train_log.csv`:
  training loss, and validation quality (PQ things/road/intersection, mIoU).
- **TensorBoard** (`out/segmentation/tb`):
  - live per-step loss and per-epoch curves;
  - **canary tiles**: a fixed set of `train.canary_tiles` intersection-rich val
    tiles from distinct blocks. Their imagery | label | prediction | error
    panels are logged every `canary_every` epochs, so you watch the model learn
    the same tiles.
- **Report.** `out/segmentation/viz/report.html` puts one run on one page:
  - parameters, split stats and gates;
  - training curves;
  - evaluation tables (strict and edge);
  - instance and pixel confusion heatmaps, and calibration;
  - the priors with their intervals.

## Visualization for spot checks

`csnav.viz.segmentation_view` / `scripts/visualize_segmentation.py`. Every view
is bounded, so none of them grows with the full tile count.

1. **Split map** (`split_map.html`). Spatial blocks, outlined and tinted
   train / val / test, with buffer tiles dissolved into one gray band. It shows
   one vintage (`--map-vintage`), since all vintages share the geometry. What
   to check:
   - val and test blocks are scattered, not clumped;
   - each val/test block has a buffer ring on its train-facing sides;
   - hovering a block shows its tile and intersection counts;
   - each split is a layer you can toggle.
2. **Dataset preview** (`out/segmentation/train/dataset_preview.png`, written
   before training). Augmented samples with their target masks, exactly as the
   loss sees them. It catches a label/augmentation misalignment before any GPU
   time is spent.
3. **Prediction gallery** (`gallery/index.html`). Imagery | ground truth |
   prediction | errors, with missed = blue, false positive = orange and class
   swap = aqua.
   - It shows a **bounded** selection from `--stratum` (default
     `holdout_strict/pooled`): the `--worst` K lowest-IoU tiles, the
     `--intersections` K most intersection-rich, and a seeded `--sample`.
   - Each tile has its metadata and a flag checkbox that persists in the
     browser; "export flagged keys" collects the flagged tiles.
   - Inference is re-run on only the selected tiles.
4. **Block IoU map** (`block_iou_map.html`). Mean per-tile foreground IoU per
   spatial block for one stratum, on a sequential blue scale (darker =
   better). It shows where the model fails geographically.
5. **Report charts.** Confusion heatmaps (row-normalised, with counts), score
   histograms and a reliability curve, and training curves.

**Basemaps.** Both maps use the project's shared basemaps (`csnav.viz.map_view.base_map`):
- San José's own DPW imagery cache is on by default;
- Esri World Imagery is the selectable fallback. OpenStreetMap is not offered:
  its tile servers block these pages.

The maps need network access to those tile servers and to the Leaflet CDN
when opened. Without it the overlays still draw, on a blank background.

**Colours.** The colours are the first three slots of the data-viz reference
palette (blue `#257de0`, orange `#f47230`, aqua `#00b894`), validated for
colour-vision deficiency. Every view also carries a legend or labels. Road and
intersection label colours match `csnav.viz.style` and the ground-truth
gallery.

## Memory: everything streams

The per-tile dataset is never held in memory (a project-wide rule; see
`CLAUDE.md`):

- `make_splits` streams label sidecars with `os.scandir` and writes JSON lines
  as it goes.
- `TileDataset` holds manifest records only (keys, bounds, counts, no pixels)
  and loads one tile per `__getitem__`.
- Evaluation streams in batches of `eval.batch_size`. Every cross-tile
  accumulator is fixed-size:
  - PQ counts;
  - per-block count arrays, with IoU and score *histograms* rather than sample
    lists.

  Per-tile rows go straight to CSV.
- The maps aggregate to blocks; the gallery keeps bounded heaps while
  streaming `per_tile.csv`.
- Tests prove this in two ways:
  - a single-use iterable that raises if consumed twice;
  - synthetic runs of thousands of tiles under a `tracemalloc` ceiling.

**Scaling note.** The training and validation record *lists* cost a few
hundred bytes per tile. That is fine for a district-sized AOI, and about 1 GB
at full-city scale × all vintages. Move them to a memory-mapped index if that
becomes tight.

## Configuration reference

`params.yaml` → `segmentation:` (typed in `csnav.segmentation.config`):

| Key | Meaning |
|---|---|
| `train_vintages`, `holdout_vintages` | vintage roles (keys of `ground_truth.vintages`, each with a `year`) |
| `split.block_tiles`, `buffer_tiles`, `fractions`, `seed`, `canonical_level`, `min_intersections` | spatial split and its gates |
| `model.hf_id`, `revision`, `input_size` | pretrained checkpoint and network input size (px) |
| `train.*` | epochs, batch size, learning rates, weight decay, gradient clip, patience, workers, seed, `val_max_tiles`, canary settings, `vintage_balanced`, `vintage_weights`, `augment` |
| `eval.*` | score/mask/overlap thresholds, instance-match `iou_thresh`, `edge_ignore_px`, batch size |
| `bootstrap.n`, `seed`, `ci` | block-bootstrap intervals |
| `gsd_m`, `stratum` | nominal ground sample distance (m/px) and the scale tag recorded in the priors |
| `priors_from` | `holdout_strict` (default) or `holdout` |
| `output.*` | artifact paths used by `dvc.yaml` |

## Risks and open items

- **Label noise is baked into the priors.** See
  [Label pairing across vintages](#label-pairing-across-vintages) and the
  edge-tolerant variant.
- **Scale mismatch.** Native-tile priors are not flight-altitude priors. Next
  step: stitch tiles into mosaics, resample them to flight ground sample
  distances (GSDs) from the scenario camera, and add altitude-band strata.
- **Small geography.** A district-sized AOI has a few thousand places.
  Pretrained initialisation is essential, intersections are the weak class,
  and `holdout_strict` intervals will be wide. A larger AOI narrows them.
- **Coverage.** A hold-out vintage that does not cover the AOI leaves its
  strata empty, and `make_splits` fails. Check coverage with
  `scripts/discover_imagery_levels.py --bbox ...` when changing the AOI or the
  hold-outs.
- **2011** (level 19) is excluded by default; including it is an experiment.

## Troubleshooting

**`RuntimeError: unable to allocate shared memory(shm) ... No space left on device (28)`**,
raised from `torch/multiprocessing/reductions.py`, usually right after the
first epoch's validation. This is not GPU or host RAM running out:
- DataLoader worker processes (`segmentation.train.num_workers`) hand each
  batch to the trainer through `/dev/shm`;
- Docker caps `/dev/shm` at 64 MB per container by default, far less than a few
  in-flight 512 px batches.

Check with `df -h /dev/shm`.

- **Fix.** `.devcontainer/devcontainer.json` sets `"runArgs": ["--shm-size=8g"]`;
  rebuild the container for it to apply. Outside the dev container, pass
  `--shm-size=8g` (or `--ipc=host`) to `docker run`.
- **Guard.** `csnav.segmentation.train.effective_num_workers` checks
  `/dev/shm` before building the DataLoader. If it is too small, it logs a
  warning and falls back to `num_workers=0`: slower, but the run completes.
- **Stopgap.** Set `segmentation.train.num_workers: 0` in `params.yaml`.
  `num_workers` is not part of the run fingerprint, so this keeps a resumable
  checkpoint.

**The maps show "API KEY REQUIRED" tiles or an empty view.** These are maps
generated before the basemap change; regenerate them with
`uv run dvc repro visualize_segmentation`. A gray background with the overlays
drawn means the tile servers can't be reached from the machine viewing the
file.

**The load report lists missing or mismatched weights.** Compare it with the
[expected entries](#initialisation).

**Validation PQ stays at 0 after several epochs.** Run the overfit check. If
it also fails, inspect `dataset_preview.png` for misaligned masks.

## Tests

```bash
uv run pytest tests/segmentation tests/scripts/test_segmentation_pipeline.py
```

These run offline on synthetic multi-vintage tiles written as real GeoTIFFs
(`tests/segmentation/conftest.py`). They use a ~0.35 M-parameter random-init
model (`model.tiny_config`), so nothing is downloaded. Coverage:

- **Splits.** Determinism; invariance as the AOI grows; the buffer property;
  untrimmed val/test; level-19 vs. level-21 consistency and coarse
  straddlers; hold-outs never in train/val; gates; missing imagery.
- **Metrics.** Hand-computed IoU, class swaps, misses and false positives, the
  ignore rule, the PQ formula.
- **Confusion and priors.** ENU area; the block bootstrap (seeded, and wider
  for spatially clustered errors); JSON round trips; kernel sampling
  reproducing the stored rates.
- **Dataset.** Target conversion, augmentation alignment, laziness.
- **Model and training.** The native-resolution inference contract; offline
  checkpoint round trip; tracking outputs; resume and the fingerprint-guarded
  fresh start; vintage weights; the shared-memory worker guard;
  bounded-memory evaluation.
- **End to end.** All five scripts in DVC order, the gate's non-zero exit, and
  the map outputs (keyless basemap, fitted view).

## Code layout

```
src/csnav/segmentation/
├── config.py            # typed view of params.yaml's segmentation: / ground_truth.vintages blocks
├── splits.py            # spatial block split (canonical level-21 cells) x vintage roles; TileRecord; SplitStats + gates
├── dataset.py           # lazy TileDataset (one tile per __getitem__), label -> Mask2Former targets, augmentations
├── model.py             # Mask2FormerModel / PanopticResult: HF wrapper, offline checkpoint I/O, native-resolution inference
├── metrics.py           # per-tile segment matching, Panoptic Quality, pixel confusion, edge-ignore band
├── confusion_matrix.py  # ConfusionMatrix: per-block instance + pixel counts, block bootstrap
├── noise_priors.py      # NoisePriors: Beta/Dirichlet/Gamma posteriors, provenance, caveats, DetectionKernel sampler
├── evaluate.py          # single-pass stratified evaluation (shared by in-loop validation and the eval stage)
└── train.py             # fine-tuning loop: AdamW, poly LR, bf16, resumable + fingerprinted, early stopping
src/csnav/viz/segmentation_view.py   # split map, block IoU map, dataset preview, prediction gallery, report
scripts/{make_splits, train_mask2former, evaluate_segmentation, build_noise_priors, visualize_segmentation}.py
```

The classes match the UML in `INTEGRATION_PLAN.md` §7 (`Mask2FormerModel`,
`PanopticResult`, `ConfusionMatrix`, `NoisePriors`, `SplitManifest`).

## References

- Mask2Former: Cheng et al., *Masked-attention Mask Transformer for Universal Image Segmentation*, https://arxiv.org/abs/2112.01527
- Hugging Face Mask2Former docs: https://huggingface.co/docs/transformers/model_doc/mask2former
- Pretrained checkpoint: https://huggingface.co/facebook/mask2former-swin-tiny-coco-panoptic
- Panoptic Quality: Kirillov et al., *Panoptic Segmentation*, https://arxiv.org/abs/1801.00868
- Spatial cross-validation: Roberts et al. 2017, *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*, https://doi.org/10.1111/ecog.02881
- DVC metrics: https://dvc.org/doc/command-reference/metrics, plots: https://dvc.org/doc/command-reference/plots
- TensorBoard with PyTorch: https://pytorch.org/docs/stable/tensorboard.html
- DoWhy-GCM: https://www.pywhy.org/dowhy/main/user_guide/modeling_gcm/index.html
