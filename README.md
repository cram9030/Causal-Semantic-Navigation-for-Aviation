# Causal Semantic Navigation for Aviation

A research prototype exploring whether Structural Causal Models can improve
the robustness and explainability of place-recognition-based visual
localization for low-altitude autonomous aircraft, using San Jose, CA as the
pilot AOI. See [`docs/INTEGRATION_PLAN.md`](docs/INTEGRATION_PLAN.md) for
the full architecture and rationale.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) — installs
resolve against the committed `uv.lock`, so every contributor and the dev
container get the identical, reproducible dependency graph rather than
whatever pip's resolver picks for a loose `>=` bound that day (torch in
particular moves fast enough that an unpinned install can silently jump to
a much larger/newer CUDA stack between one setup and the next).

```bash
uv sync --extra dev --extra viz --extra dvc --extra causal --extra scm
uv run pyproj sync --file us_noaa_g2018u0   # GEOID18 grid, see below
```

The second line downloads NGS's GEOID18 grid (~16 MB) into PROJ's user data
directory. USGS 3DEP elevations are NAVD88 (height above the geoid, ~32.6 m
above the WGS84 ellipsoid in San José), and everything in this repo works in
heights above the WGS84 ellipsoid; `csnav.geometry.vertical` converts between
them and refuses to run without the grid rather than let PROJ silently skip the
conversion. The devcontainer does this step for you.

This creates `.venv` and installs the project into it editable, matching
`pip install -e ".[dev]"`. Activate it as usual (`source .venv/bin/activate`)
or prefix commands with `uv run` (e.g. `uv run pytest`) to skip activation.
`--extra viz` is folium/Plotly for the review maps and QA gallery;
`--extra dvc` is DVC itself, for the pipeline below; add `--extra ml`
(torch, torchvision, transformers, scikit-learn, tensorboard) for Phase 2's
Mask2Former fine-tuning, or `--all-extras` for everything.

Don't have `uv` installed? See the
[installation docs](https://docs.astral.sh/uv/getting-started/installation/)
— it's a single static binary, no Python bootstrap required. The project's
dependency metadata is still standard `pyproject.toml`, so `pip install
-e ".[dev]"` in a regular venv continues to work if you'd rather not adopt
uv; you just lose the lockfile's pinned, reproducible versions.

### Dev container (GPU-ready)

`.devcontainer/` defines a CUDA 12.4 dev container (VS Code Dev Containers /
GitHub Codespaces / any [Dev Containers spec](https://containers.dev/)
tool), with [uv](https://docs.astral.sh/uv/) and the
[Claude Code CLI](https://code.claude.com/docs/en/devcontainer) preinstalled.
It picks up a host GPU automatically when one is present
(`hostRequirements.gpu: "optional"`) and installs the `ml` extra needed for
fine-tuning Mask2Former in Phase 2 — see `docs/INTEGRATION_PLAN.md` §5. No
GPU is required for Phase 0/1 work; the container just runs CPU-only in
that case.

Open the repo in VS Code and choose **Dev Containers: Reopen in Container**,
or run `devcontainer up` from the [Dev Containers CLI](https://github.com/devcontainers/cli).
On first build, `.devcontainer/post-create.sh` installs the project
(`uv sync --extra dev --extra viz --extra ml --extra dvc --extra causal --extra scm`, from `uv.lock`)
and prints whether a GPU is visible.
It also raises `/dev/shm` to 8 GB (`runArgs: --shm-size=8g`): Docker's 64 MB
default is too small for PyTorch DataLoader workers and crashes training with
"unable to allocate shared memory" (see `docs/phase2_segmentation.md`,
"Troubleshooting"). An existing container needs a rebuild to pick this up.

### Tests

```bash
uv run pytest -n 4 --dist loadgroup   # the whole suite, in parallel
uv run pytest -m live                 # queries the San José and USGS servers
uv run pytest -m slow                 # thousands of tiles
uv run pre-commit install             # git hooks, once per clone (the dev container does it)
```

`tests/integration/` runs the pipeline on real imagery: a 200-tile, 3 MB window
of downtown San José from 2025 and 2026, in `tests/fixtures/san_jose_imagery/`.
Its segmentation model is tiny and random, so those tests cover the plumbing and
the geometry, not segmentation accuracy.

| When | What runs |
|---|---|
| `git commit` | ruff on the changed files; YAML/JSON/TOML syntax; new files over 1 MB; private keys and AWS credentials |
| `git push` | architecture, DVC dependency, geometry and trajectory tests; refuses a push to `main` |
| Every push and pull request (`ci.yml`) | the commit checks on all files, `uv lock --check`, `dvc.yaml` parsing, the whole suite. A skipped test fails the run |
| Pull requests only | coverage summary; review pages as an artifact; reminders about a stale `dvc.lock` or a module missing from the integration plan |
| On request (`manual.yml`: Actions tab, "Manual checks", "Run workflow") | the `live` and `slow` tests, and the suite on Python 3.13 |

CI installs the versions in `uv.lock` with the CPU build of torch
(`.github/actions/setup`), and Playwright with Chromium for the labeling page and
feature-map tests, which skip locally when `node` cannot load `playwright`. It has no access to the DVC remote or the trained checkpoint.

## Running the pipeline

[DVC](https://dvc.org) (`dvc.yaml` + `params.yaml`) is the default way to
run this project's data pipeline - every stage below wraps one of
`scripts/*.py` as-is, with its inputs coming from `params.yaml` rather than
hardcoded, so a change to the AOI, a service URL, a CONOPS parameter, or the
CSJ Streets filter reproduces exactly the stages it affects and nothing
else. Reach for a direct `scripts/*.py` invocation only for a one-off run
outside the pinned AOI/config, or while developing a script itself - each
phase doc linked below documents that path too.

```bash
uv sync --extra dev --extra dvc --extra viz --extra causal --extra scm
uv run dvc repro          # (re)run every stage whose script/deps/params changed
uv run dvc dag             # show the pipeline graph
uv run dvc repro <stage>   # (re)run just one stage and its unmet dependencies
```

**`params.yaml`'s committed `aoi.*`/`imagery.name_contains` are currently
scoped to a small (~1km x 0.8km) downtown San Jose block, not the full
pilot AOI** - cheap enough that a bare `dvc repro` is safe to run as your
first command, pulling every historic imagery vintage for that small area
in well under an hour rather than the hundreds-of-GB/hours-long full
archive. See "Running the full pilot AOI" below for the deliberate,
conscious step of switching to the real study area.

### Running the full pilot AOI

The real pilot AOI (full downtown San Jose, ~9km x 7km) is recorded as a
comment directly above `aoi:` in `params.yaml` - swap it in (and comment
out the dev-scoped values) when you actually want a production run, not as
something `dvc repro` does by default. **This pulls San Jose's entire
historic imagery archive for that full AOI - every vintage the live
catalog currently serves, not just one year - which is hundreds of GB and
can take hours.** Don't make that edit casually; it's a real resource
commitment, not a config tweak.

**The gotcha that caused a real multi-hour incident, worth understanding
before you run `fetch_imagery` at that scale**: per "Why `dvc repro`
doesn't go stale" below, DVC reconciles a stage's output directory to
*exactly* what that run produced - every time. `fetch_imagery` treats
`data/raw/dpw_imagery_native` as one output it fully owns; if a run discovers
fewer vintages than a previous run did (a narrower `--name-contains`, a
vintage the live catalog stopped serving, or simply killing the run before
it reaches every vintage), the next time DVC checks out that stage's
outputs, anything from the earlier, more complete run that this run didn't
rewrite is removed - not merged with it. **Commit
`dvc.lock` after any `fetch_imagery` run whose output you want to be able
to get back to** (`git add dvc.lock && git commit`) - DVC's run-cache
(`.dvc/cache/runs`) can sometimes substitute for this after the fact, but
it only reliably works when nothing dvc.yaml declares as that stage's
`deps`/`params` has changed since, which a committed `dvc.lock` doesn't
require.

```
fetch_lidar    visualize_trajectories

fetch_streets -+-> build_manifests
               +-> build_ground_truth@<label set> -+-> check_ground_truth@<label set>
                                                   +-> visualize_ground_truth@<vintage>
fetch_imagery -------------------------------------+

build_ground_truth, fetch_imagery -> make_splits -> train_segmentation -> evaluate_segmentation
                                                                       -> build_noise_priors -> visualize_segmentation

train_segmentation -+-> calibrate_features
                    +-> predict_labeled_windows -> measure_noise -> fit_noise -+
                    +-> predict_flight_masks ----------------------------------+-> solve_slices
simulate_flights, build_sim_manifests -+---------------------------------------+
                                       +-> visualize_slices
```

**Disk footprint.** Three settings keep the pilot AOI from needing several
TB (they cut it from ~3.5 TB to roughly 0.5 TB, as estimated from the dev
AOI's measured per-tile sizes):

- **The DVC cache is hardlinked** (`cache.type = hardlink` in
  `.dvc/config`), so each tracked file exists on disk once instead of once
  in the workspace and once in `.dvc/cache`. The consequence: tracked
  outputs are **read-only** links into the cache. Code that rewrites a
  tracked file must replace it (write a new file / unlink first), never
  open it for writing in place - that would corrupt the cache copy. The
  GeoTIFF writers and checkpoint saver already do this. To hand-edit a
  tracked file, run `uv run dvc unprotect <path>` first. After cloning or
  changing `cache.type`, `uv run dvc checkout --relink` converts existing
  copies to links.
- **Imagery is stored as the server's own JPEG/PNG bytes** and reprojected
  when read (`csnav.data.imagery`), smaller than the GeoTIFFs used before.
  Those stay in `data/raw/dpw_imagery` as a frozen archive for
  the occlusion labels; see
  [`docs/phase0_arcgis_tile_client.md`](docs/phase0_arcgis_tile_client.md).
- **Labels are built once per street snapshot and tile level**, not per
  vintage, as lossless DEFLATE-compressed GeoTIFFs (~140x smaller than
  uncompressed).
- **`visualize_ground_truth` renders a bounded sample**
  (`ground_truth.viz_sample`, default 500 tiles per vintage) rather than
  every tile - unbounded, its gallery alone is ~35 GB and ~770k files per
  vintage at the pilot AOI. `check_ground_truth` still checks every tile.

| Stage | What it does | Details |
| --- | --- | --- |
| `fetch_imagery` | Pull historic San Jose aerial imagery tiles for the AOI, stored as the server sends them. | [`docs/phase0_arcgis_tile_client.md`](docs/phase0_arcgis_tile_client.md) |
| `fetch_streets` | Pull CSJ Streets centerlines for the AOI. | [`docs/phase0_csj_streets_lidar.md`](docs/phase0_csj_streets_lidar.md) |
| `fetch_lidar` | Pull a ground-elevation raster for the AOI (USGS 3DEP). | [`docs/phase0_csj_streets_lidar.md`](docs/phase0_csj_streets_lidar.md) |
| `visualize_trajectories` | Render the trajectory set's structural/spatial review maps. | [`docs/phase1_trajectory_manifests.md`](docs/phase1_trajectory_manifests.md) |
| `build_manifests` | Build and pin the per-window landmark manifests. | [`docs/phase1_trajectory_manifests.md`](docs/phase1_trajectory_manifests.md) |
| `build_ground_truth@<label set>` | Rasterize panoptic ground-truth labels from one street snapshot at one tile level. Reads no imagery: vintages with the same streets and level share the set. | [`docs/phase2_ground_truth_rasterization.md`](docs/phase2_ground_truth_rasterization.md) |
| `check_ground_truth@<label set>` | Run automated structural/statistical checks over that label set. | [`docs/phase2_ground_truth_rasterization.md`](docs/phase2_ground_truth_rasterization.md) |
| `visualize_ground_truth@<vintage>` | Render a review map and QA gallery over a bounded sample (`ground_truth.viz_sample`) of one vintage's imagery and its label set. | [`docs/phase2_ground_truth_rasterization.md`](docs/phase2_ground_truth_rasterization.md) |
| `make_splits` | Assign every labeled tile to train, val, test or hold-out, by place and vintage. | [`docs/phase2_segmentation.md`](docs/phase2_segmentation.md) |
| `train_segmentation` | Fine-tune Mask2Former (GPU). | [`docs/phase2_segmentation.md`](docs/phase2_segmentation.md) |
| `evaluate_segmentation`, `build_noise_priors`, `visualize_segmentation` | Score the model on the hold-outs, fit the noise priors, render the report and gallery. | [`docs/phase2_segmentation.md`](docs/phase2_segmentation.md) |
| `calibrate_features` | Measure road features on held-out windows against CSJ geometry; writes `feature_map.html`. | [`docs/phase3_feature_extraction_plan.md`](docs/phase3_feature_extraction_plan.md) |
| `predict_labeled_windows` | Run the segmenter over the hand-labeled windows and save its masks. Needs a GPU. | [`docs/phase3_n4_design.md`](docs/phase3_n4_design.md) §4.4 |
| `measure_noise` | Measure those masks against CSJ geometry and the labels, for the slice model's noise values. No GPU; git tracks `out/phase3/noise/`. | [`docs/phase3_n4_design.md`](docs/phase3_n4_design.md) §4.4 |
| `fit_noise` | Turn those measurements into the `measured` noise set, to compare with `expert`. | [`docs/phase3_n4_design.md`](docs/phase3_n4_design.md) §4.5 |
| `predict_flight_masks` | Run the segmenter over the ground the simulated flights see. Best on a GPU. | [`docs/phase3_n4_design.md`](docs/phase3_n4_design.md) §6 |
| `solve_slices` | Solve the simulated slices with the causal model; writes the slice inspector. | [`docs/phase3_n4_design.md`](docs/phase3_n4_design.md) §6 |
| `summarize_occlusion` | Rates from the hand-made occlusion labels, and their layer for `feature_map.html`. | [`docs/occlusion_labeling.md`](docs/occlusion_labeling.md) |
| `check_causal_solvers` | Time, memory and agreement of the causal solvers on the fullest slice (needs `--extra scm`). | [`docs/phase3_scm_plan.md`](docs/phase3_scm_plan.md) §5 |
| `simulate_flights`, `build_sim_manifests`, `visualize_slices` | Simulated flights, their manifests, and the review page of their slices. | [`docs/phase3_feature_extraction_plan.md`](docs/phase3_feature_extraction_plan.md) |

### Why `dvc repro` doesn't go stale the way a manual script sequence can

Every stage's script file, input files, and `params.yaml` values it reads
are declared as that stage's `deps`/`params`; every file/directory it
writes is declared as its `outs`. That gives `dvc repro` two guarantees a
sequence of manual `scripts/*.py` invocations doesn't have:

1. **A stage reruns when anything it declared a dependency on changes** -
   not just a `params.yaml` edit, but a code change to the script itself
   (`fetch_streets`'s `deps` include `scripts/fetch_csj_streets.py`), and
   the change cascades: `dvc repro` with no stage name walks the whole DAG
   and reruns every stage downstream of whatever changed, in dependency
   order, in one call - there's no "did I remember to also rebuild the
   labels, then the gallery" to get wrong.
2. **A stage's `outs` are reconciled to exactly what that stage last
   produced, on every `dvc repro` call - including one where nothing
   changed and the stage is just "cached, checking out outputs".** A file
   left in a DVC-tracked output directory that isn't part of what the
   stage actually wrote gets removed the next time DVC touches it, and a
   stage that reruns starts from an empty directory, not whatever was
   already there. `--overwrite`-style "skip if it already exists" logic in
   the scripts themselves is what direct invocation needs instead, since it
   has neither guarantee.

Both of these were verified directly (not assumed): a minimal two-stage DVC
pipeline, editing only the upstream script's source and running plain
`dvc repro`, reran that stage *and* the downstream one automatically and
rebuilt from the new output; and a file manually dropped into a tracked
output directory was removed by the very next `dvc repro`, even one where
the stage itself was reported as cached.

**The caveat**: both guarantees are properties of `dvc repro` itself, not
of the underlying scripts - a direct `scripts/*.py` invocation (see each
phase doc) gets neither one. That's why the scripts also pin their own
correct defaults independently of `params.yaml`, and why
`visualize_ground_truth.py` warns at runtime when it's about to reuse a
stale output directory outside of DVC - two different workflows, each
needing its own protection.

`build_manifests` depends on `fetch_streets`' pinned output (not the live
CSJ Streets layer) so the manifest it builds is reproducible from the exact
street geometry it was built against - the live layer refreshes weekly and
would not reproduce it (see `docs/INTEGRATION_PLAN.md` §3.3 "Pinning").
`visualize_trajectories` only needs the scenario config, so it has no such
dependency and can run standalone. `build_ground_truth` and
`check_ground_truth` are a `foreach` over `params.yaml`'s
`ground_truth.label_sets` map, one entry per (street-network snapshot, tile
level). `visualize_ground_truth` is a `foreach` over `ground_truth.vintages`,
which pairs each imagery directory with the label set for it - adding another
vintage or street snapshot is a `params.yaml` edit, not a new stage.

Stage parameters (AOI bbox, service URLs and the pinned CSJ Streets
layer/filter, output paths, and - the swept CONOPS/altitude parameter
CLAUDE.md rule 4 calls for - `manifest.tube_radius_m`) live in
`params.yaml`, not hardcoded in the scripts - edit a value and `dvc repro`
reruns only the affected stage(s). For a one-off run without touching the
file, use `uv run dvc exp run --set-param manifest.tube_radius_m=500 ...`
(or `aoi.min_lon=-121.90`, etc.) to sweep a value without a code change.

`data/raw/`, `data/manifests/`, most of `out/`, and `*.tif` are gitignored:
DVC tracks the actual bytes via its own content-addressed cache, referenced
from git only through `dvc.yaml`/`dvc.lock`.

The exception is the small result files marked `cache: false` in `dvc.yaml`
(metrics, the training log). DVC stores only their hash, so **commit them
together with `dvc.lock`**. Without them a clone sees the stage as changed, and
`dvc repro` would run it again - retraining the model, for `train_segmentation`.
`.gitignore` lets exactly these files through; `tests/test_dvc_deps.py` checks it.

```bash
uv run dvc push / uv run dvc pull   # sync tracked data with the configured remote
```

The `.dvc/config` checked in here points the default remote at a **local
placeholder directory** (`data/dvc-storage/`, gitignored - not one of the
DVC-tracked working outputs like `data/raw/` or `data/manifests/`, just
where the "remote" cache lives locally) so a solo checkout works with zero
setup. It's kept inside the repo tree rather than a sibling directory so it
survives a devcontainer rebuild: `.devcontainer/devcontainer.json`
bind-mounts only the repo folder itself, so anything written outside it
(e.g. a sibling of the checkout under `/workspaces/`) lives in the
container's throwaway layer and is silently lost on rebuild. Before this is
used by more than one machine/collaborator, or at San Jose-imagery scale,
swap it for real object storage, e.g.:

```bash
uv run dvc remote add -d storage s3://<bucket>/csnav-dvc     # or gs://, azure://, etc.
```

(and add the matching extra - `dvc[s3]`, `dvc[gs]`, `dvc[azure]` - to
`pyproject.toml`'s `dvc` group in place of the plain `dvc` pin.)

Not there yet (see `docs/INTEGRATION_PLAN.md` §6): once `eval/` lands, `dvc.yaml` `metrics:`/`plots:` entries for the Phase 4
Integrity Risk / Time-to-Alert / Availability comparison, so a
`manifest.tube_radius_m` sweep produces a directly comparable leaderboard
across radii via `dvc exp show`.

## Phases

### Phase 0: data pipeline

Builds the ArcGIS clients used to collect San Jose's data sources from
`geo.sanjoseca.gov`'s ArcGIS Server, and the local ENU tangent-plane
conversion utilities every downstream metric geometry step builds on:

- Aerial imagery (`DPW_ImageryCached` and its historic vintages) - see
  [`docs/phase0_arcgis_tile_client.md`](docs/phase0_arcgis_tile_client.md).
- CSJ `Streets` centerlines and ground elevation (USGS 3DEP) - see
  [`docs/phase0_csj_streets_lidar.md`](docs/phase0_csj_streets_lidar.md).
- WGS84 <-> local ENU conversion - see
  [`docs/phase0_local_frame.md`](docs/phase0_local_frame.md).

### Phase 1: trajectory set, transitions, tubes, and precomputed manifests

Defines the candidate trajectory set `T`, the primary trajectory `t_p`, the
known start state `x_0`, the transitions permitted between routes, and the
RNP-style containment tube; builds the offline per-window landmark
manifests from those; and provides the visualization tools for reviewing
all of it. The pilot trajectory set and its CONOPS parameters live in
[`configs/scenarios/san_jose_downtown.yaml`](configs/scenarios/san_jose_downtown.yaml).
See [`docs/phase1_trajectory_manifests.md`](docs/phase1_trajectory_manifests.md).

### Phase 2: ground-truth panoptic label rasterization

Rasterizes CSJ street geometry/widths into panoptic ground-truth labels
over imagery tiles - the training data for Mask2Former fine-tuning below -
plus the tooling to actually trust a large label set: automated structural
checks, a geographic review map, and a static QA gallery for paging through
tiles by eye. See
[`docs/phase2_ground_truth_rasterization.md`](docs/phase2_ground_truth_rasterization.md).

### Phase 2: Mask2Former fine-tuning and exogenous noise priors

Fine-tunes Mask2Former (Swin-T, panoptic: road and intersection instances)
across imagery vintages with whole vintages (2026, 2016) and spatial blocks
held out, then turns its held-out errors into the noise priors Phase 3's
causal model consumes (`data/segmentation/noise_priors.json`). Five DVC
stages after `build_ground_truth`; training needs a GPU and a one-time
pretrained-weights download:

```bash
uv sync --extra dev --extra viz --extra ml --extra dvc --extra causal --extra scm
uv run dvc repro visualize_segmentation   # splits -> train -> evaluate -> priors -> report
uv run dvc metrics show                   # split / train / eval headline numbers
uv run dvc plots show                     # per-epoch training curves
uv run tensorboard --logdir out/segmentation/tb   # live curves + canary-tile predictions
```

Open `out/segmentation/viz/report.html` for the one-page run summary and
`out/segmentation/viz/gallery/index.html` for flaggable prediction spot
checks. See [`docs/phase2_segmentation.md`](docs/phase2_segmentation.md) -
including its "Status" section for the run order on a GPU machine.

### Phase 3: the slice causal model (in progress)

Each camera frame is one time slice. The model below says how the true position,
the mapped roads and what hides them cause what the segmenter shows; solving it
gives the CSJ rows in view, how occluded each one is, and the updated position.
Each box has one copy of its nodes per street, per CSJ row or per intersection; rows reach
each other through the street they are part of and the intersections where they meet. The formulas are in
[`docs/phase3_n4_math.md`](docs/phase3_n4_math.md).

<!-- slice-dag -->
```mermaid
flowchart TD
  prev(["x̂<sub>t-1|t-1</sub><br>Updated State"])
  pred(["x̂<sub>t|t-1</sub><br>Predicted State"])
  noise_x["w<sub>t</sub><br>Motion Noise"]
  xprev("x<sub>t-1</sub><br>True State")
  x("x<sub>t</sub><br>True State")
  attitude("a<sub>t</sub><br>Attitude, ground")
  FoV("F<sub>t</sub><br>FoV")
  Image("Image")
  noise_L["ε<sub>L,t</sub><br>Label Noise"]
  Label(["D<sub>t</sub><br>Label"])
  hat_FoV(["F̂<sub>t</sub><br>FoV Estimate"])
  upd(["x̂<sub>t|t</sub><br>Updated State"])
  subgraph plate_street["for each street g"]
  street("g<br>Street")
  street_state("V<sub>g</sub><br>Street Condition")
  street_hat_prev(["V̂<sub>g,t-1</sub><br>Street State"])
  street_hat(["V̂<sub>g,t</sub><br>Street State"])
  end
  subgraph plate_row["for each CSJ row k"]
  segment("k<br>CSJ Row")
  occ_prev("O<sub>k,t-1</sub><br>Row Occlusion")
  noise_O["c<sub>k,t</sub><br>Occlusion Change"]
  occ("O<sub>k,t</sub><br>Row Occlusion")
  occ_hat_prev(["Ô<sub>k,t-1</sub><br>Row State"])
  occ_hat(["Ô<sub>k,t</sub><br>Row State"])
  presence(["κ<sub>k,t</sub><br>Object Presence"])
  loc("C<sub>k</sub><br>Centerline")
  FoC("W<sub>k</sub><br>Face of Curb Distance")
  bearing("β<sub>k</sub><br>Bearing")
  noise_loc["ε<sub>o,k</sub><br>Localization Noise"]
  noise_FoC["ε<sub>W,k</sub><br>FoC Noise"]
  noise_bearing["ε<sub>β,k</sub><br>Bearing Noise"]
  loc_hat(["Ĉ<sub>k,t</sub><br>Centerline Estimate"])
  FoC_hat(["Ŵ<sub>k,t</sub><br>FoC Estimate"])
  bearing_hat(["β̂<sub>k,t</sub><br>Bearing Estimate"])
  end
  subgraph plate_junction["for each intersection j"]
  inter("j<br>Intersection")
  occ_j("O<sub>j,t</sub><br>Intersection Occlusion")
  occ_j_hat(["Ô<sub>j,t</sub><br>Intersection State"])
  presence_j(["κ<sub>j,t</sub><br>Intersection Presence"])
  center("q<sub>j</sub><br>Center")
  legs("L<sub>j</sub><br>Number of Legs")
  radius("r<sub>j</sub><br>Radius")
  noise_center["ε<sub>q,j</sub><br>Center Noise"]
  noise_legs["ε<sub>L,j</sub><br>Legs Noise"]
  noise_radius["ε<sub>r,j</sub><br>Radius Noise"]
  center_hat(["q̂<sub>j,t</sub><br>Center Estimate"])
  legs_hat(["L̂<sub>j,t</sub><br>Legs Estimate"])
  radius_hat(["r̂<sub>j,t</sub><br>Radius Estimate"])
  end
  prev --> pred
  xprev --> x
  noise_x --> x
  x --> FoV
  attitude --> FoV
  FoV --> Image
  segment --> Image
  inter --> Image
  street --> segment
  street --> street_state
  street_state --> occ
  street_hat_prev --> street_hat
  street --> street_hat
  street_hat --> occ_hat
  occ_prev --> occ
  noise_O --> occ
  segment --> occ
  occ --> Image
  segment --> inter
  occ --> occ_j
  inter --> occ_j
  occ_j --> Image
  Image --> Label
  noise_L --> Label
  pred --> hat_FoV
  attitude --> hat_FoV
  occ_hat_prev --> occ_hat
  segment --> occ_hat
  hat_FoV --> occ_hat
  occ_hat --> occ_j_hat
  inter --> occ_j_hat
  hat_FoV --> occ_j_hat
  hat_FoV --> presence
  segment --> presence
  Label --> presence
  occ_hat --> presence
  hat_FoV --> presence_j
  inter --> presence_j
  Label --> presence_j
  occ_j_hat --> presence_j
  presence_j --> presence
  segment --> loc
  segment --> FoC
  segment --> bearing
  FoC --> radius
  inter --> radius
  inter --> legs
  inter --> center
  loc --> loc_hat
  FoC --> FoC_hat
  bearing --> bearing_hat
  center --> center_hat
  radius --> radius_hat
  legs --> legs_hat
  noise_loc --> loc_hat
  noise_FoC --> FoC_hat
  noise_bearing --> bearing_hat
  noise_center --> center_hat
  noise_radius --> radius_hat
  noise_legs --> legs_hat
  loc_hat --> upd
  center_hat --> upd
  FoC_hat --> upd
  presence --> upd
  presence_j --> upd
  pred --> upd
  meas0{{"for each estimate: Label, Object Presence, Predicted State"}}
  Label & presence & pred --> meas0
  meas0 --> loc_hat & FoC_hat & bearing_hat
  meas1{{"for each estimate: Label, Intersection Presence, Predicted State"}}
  Label & presence_j & pred --> meas1
  meas1 --> center_hat & legs_hat & radius_hat
  classDef noise fill:#eeeeee,stroke:#777777,color:#000
  class noise_x,noise_L,noise_O,noise_loc,noise_FoC,noise_bearing,noise_center,noise_legs,noise_radius noise
  classDef state fill:#dff0d8,stroke:#3c763d,color:#000
  class prev,pred,upd state
  classDef hidden fill:#fff3cd,stroke:#997404,color:#000
  class x,street_state,occ,occ_j hidden
```

The diagram is generated from `csnav.causal_model.slice_dag_spec`. To see it filled
in with the values of real or simulated slices:

```bash
uv run dvc repro solve_slices   # then open out/phase3/slices/inspector.html
```

This first runs the trained network over the ground the camera sees (`predict_flight_masks`, best on a
GPU), on hold-out imagery (2026). Changing the solver or its noise values afterwards does not rerun
the network.

The page shows the distribution of the position error before and after the update,
for each set of noise values. The slices form a chain, each starting from the previous
answer, and the page lets you follow it from slice to slice. Pick a slice, street, CSJ row or
intersection from the lists above the frame to see the frame, the slices around it, how its rows are
connected through streets and intersections, and its causal diagram with every node's value. Clicking a node
shows its conditional probability tables. Below are what each partial detection changed and the
competing sets of CSJ rows.
`causal_model.solve_slices` in `params.yaml` picks the slices and the masks: `mask2former`, or `oracle`
for synthetic masks drawn from the street map, which test the solver on its own; `causal_model.noise_sets` holds the noise values, `expert` (by hand) and
`measured`, and which of them to compare. Design: `docs/phase3_n4_design.md`.

### Phase 3: causal questions on a toy slice

`scripts/toy_causal_models.py` needs no data. It solves a small made-up slice with every solver
(`multi_hypothesis`, `chirho`, `bnlearn`), compares graph files from `configs/slice_graphs/`, shows how uncertain each CSJ ID is, and asks causal
questions: what if the last estimate was 50 m off, or CSJ ID X is not there or covered.

```
uv run python scripts/toy_causal_models.py
```

To see the graph files themselves, and how each differs from the base, draw them and open `out/phase3/graphs.html`:

```
uv run python scripts/preview_graphs.py
```

See [`docs/phase3_scm_plan.md`](docs/phase3_scm_plan.md) §3-§4.

### Phase 3: hand-labeled road occlusion

`scripts/count_occlusion_groups.py --fetch-streets` reports how many held-out windows and street rows
are available to label, per road width class; `scripts/fetch_occlusion_imagery.py` then downloads their
imagery in batches (the page can do that too). Set `occlusion_labels.width_class_edges_m` in
`params.yaml`, then start the labeling page and open the address it prints:

```
uv run python scripts/label_occlusion.py --params params.yaml
```

Commit `annotations/occlusion/`: labels cannot be regenerated. The street snapshot they were drawn on
(`data/occlusion_labels/streets.geojson`) decides which windows count, so DVC tracks it as a file, not as a stage
output: `dvc repro` never downloads it again. On a new clone get it with `uv run dvc pull`, not `--fetch-streets`.
After downloading it for the first time:

```
uv run dvc add data/occlusion_labels/streets.geojson
git add data/occlusion_labels/streets.geojson.dvc data/occlusion_labels/streets.source.json
uv run dvc push data/occlusion_labels/streets.geojson.dvc
```

`uv run dvc repro summarize_occlusion` writes the
rates to `out/phase3/features/occlusion_summary.json` and adds the labels to `feature_map.html`.

See [`docs/occlusion_labeling.md`](docs/occlusion_labeling.md).
