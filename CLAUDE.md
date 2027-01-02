# CLAUDE.md

Guidance for Claude Code (or any agentic coding session) working in this repository.

## Project

Causal Semantic Navigation for Aviation — a research prototype exploring whether Structural
Causal Models can improve the robustness and explainability of place-recognition-based visual
localization for low-altitude (200–4000 ft AGL) autonomous aircraft, compared to standard
landmark-based / SLAM approaches.

Full architecture and rationale: see `docs/INTEGRATION_PLAN.md` in this repo — it is the source
of truth for design decisions and should be read before making structural changes. It includes
the status of each phase and the UML class diagrams. Phase 3 (the slice SCM, in progress) is
specified in `docs/phase3_feature_extraction_plan.md`: node equations, build order, and the choices
still pending confirmation (§12). Update both when a step is finished. The formulas the solver
evaluates today are in `docs/phase3_n4_math.md`; a change to the solver changes them in the same commit.
The UML (§7) is kept in step with the code: a new class or module, a new shared rule (a row in
§7.0 and an arrow from each user to the `<<module>>` that owns it) or a moved responsibility
updates it in the same commit.

**Read the integration plan before changing module boundaries, DAG structure, or the filter
loop.** Most "why is it built this way" questions are answered there, not in code comments.

## Core design decisions (do not silently relitigate these)

**A departure from a planned method needs the user's explicit decision.** If a planned library, model or
algorithm does not fit, stop and say so: what was planned, why it does not fit, the alternatives (other
libraries included) and a recommendation. Do not build a substitute and mention it in a design note. Never
add a front end (a diagram, a setting, a config file) that the code behind it does not use.

**What the causal model is for:** to allocate the protection level, and any loss of integrity, to causes (features or systems), so
that the output shows which one is growing and how fast. It gives each landmark's uncertainty in existence, ID and location; the factor
graph propagates that into the position's uncertainty and protection level; an alert is raised above the alert limit. Judge every
design choice and library against this (`docs/phase3_scm_plan.md` §4.1). If only localization is wanted, the
multi-hypothesis solver is enough.

**Assumptions are explicit in the graph,** noise inputs included. Removing an edge leaves a node its remaining inputs.

**Words:** a road and a street are the same thing. One mapped piece of it is a *CSJ ID* ("row" in the code). In text for the user, say CSJ ID.

1. **Estimation target:** the causal model estimates the aircraft's current state
   `x_t = (lat_t, lon_t, height_t)`. Roads and intersections are **evidence/measurement-model
   nodes**, not the thing being estimated. If a change starts treating segmentation output as
   the final answer rather than an input to a state estimate, stop and re-read §3.1 of the
   integration plan.
2. **Coordinates:** WGS84 (EPSG:4326) for all storage, interop, and reported values. Metric
   operations (buffers, tube containment, FOV projection) happen in a local ENU tangent-plane
   frame (`geometry/local_frame.py`) and convert back to WGS84 before being stored or returned.
   Never do distance/area math directly on raw lat/lon degrees.
3. **Trajectory-conditioned DAG:** the causal graph is chain-structured across time slices, not
   one global graph solved end to end. Each slice's Markov blanket is `x(t-1)` and `x(t+1)`.
   Landmark manifests are precomputed offline per trajectory window and **pinned** for the
   flight-planning cycle — the runtime "possible roads" step is a lookup, never a live spatial
   query against the full street network.
4. **Tube radius is a configurable input, not a constant.** It will be swept across CONOPS/
   altitude scenarios. Never hardcode a radius value inside the manifest builder or containment
   check — it must be a parameter passed in from trajectory/CONOPS configuration.
5. **`Predict x(t)` is a deterministic mechanism**, not a fitted/statistical one. It is
   simple kinematics: the previous estimate plus the velocity planned on the active trajectory (or
   transition path) times the elapsed time. Its purpose is to let the direction we should be flying
   inform where the FoV is projected. Any point inside the tube is a valid state, so an offset from
   the route is kept: the prediction moves parallel to the route, and is never snapped onto it or
   aimed at the next waypoint. Track arc-length progress along the trajectory as an explicit value (not just
   derived from lat/lon) — it's what decides which trajectory window's precomputed manifest applies
   next.
6. **DoWhy-GCM fits mechanisms within a slice; it does not chain slices itself.** The
   slice-to-slice filter loop (`causal_model/filter_loop.py`) is custom code that feeds the
   previous posterior (position, and the state of each street and row) in as evidence and reads the new one
   back out. Don't try to make
   GCM hold the whole flight's DAG at once. Within a slice (N1 Predict, N2 Possible roads,
   N3 Features, N4 Match, N5 Posterior) only N4, landmark identity, is fitted; N5 computes the MAP
   state and the integrity outputs deterministically from N4's hypotheses.
   **The library is open; the structural causal model is not.** A causal solver is built from the graph
   file (`configs/slice_graphs/`) and nothing else: remove an edge and its answers change. ChiRho and bnlearn
   are candidates for solving it (`docs/phase3_scm_plan.md`). `solve_slices` still runs the multi-hypothesis
   solver, which stays as the localization-only comparison and must never be presented as the causal model.
7. **Transitions are generated, never authored.** A transition is not known before flight: it may
   initiate at any arc length along the route being flown, not only at a waypoint. A scenario
   declares a `TransitionRule` (which hand-offs are permitted, and optionally where they may
   begin); `trajectory/transition.py` generates the family of Hermite paths it admits. The family
   — and the region it sweeps — is the object of interest, not any single path: any point between
   two trajectories is a valid state mid-transition. A return to `x_0` is an ordinary candidate
   route ending at `x_0`, not a special edge, and composite routes are paths through the
   transition graph rather than separate declarations.
8. **Segmentation is held out on space *and* vintage, and the priors come from the hold-outs.**
   Splits are by spatial block on a canonical level-21 grid derived from each tile's WGS84
   bounds (never per tile, never by fetched `level/row/col`), shared by every vintage, and a
   pure function of location. Whole imagery vintages (2026, 2016 by default) are held out of
   training; the noise priors are fitted on hold-out-vintage x spatial-test tiles. Don't
   introduce a random per-tile split, fit priors on val/train data, or report a pooled number
   without the per-vintage breakdown. The priors are instance-level (detect / class-swap / FP
   rate) and tagged with their scale (`native_6cm`) - they are not flight-altitude priors yet.
   See `docs/phase2_segmentation.md`.

## Repository layout

Everything importable is in `src/csnav/`; `scripts/` holds thin entry points, run by the stages in
`dvc.yaml` with values from `params.yaml`. *(planned)* means it does not exist yet. The module-level
tree, class diagrams and current status are in `docs/INTEGRATION_PLAN.md` §6-§7.

```
src/csnav/
  data/arcgis/          San Jose imagery tiles, CSJ Streets and intersections clients - output in EPSG:4326
  data/imagery.py       the one reader of imagery pixels, native tiles or GeoTIFFs (training, evaluation, simulation,
                        review pages)
  data/lidar.py         USGS 3DEP elevation (NAVD88); convert with geometry/vertical.py before use
  data/street_topology.py  junctions, disc radius and legs between CSJ centerlines; StreetRules (their settings)
  data/ground_truth/    CSJ street geometry + widths -> panoptic training labels, built without imagery: one set
                        per street snapshot and tile level, shared by vintages (params.yaml label_sets)
  geometry/             the only place for frame conversions: WGS84 <-> local ENU, camera and raster
                        pixels -> ground, tile address -> pixel grid, NAVD88 -> WGS84 ellipsoidal heights
  trajectory/           trajectories, tube model, generated transitions, scenario config, offline manifests
  segmentation/         Mask2Former training and evaluation, noise priors; feature extraction from masks
                        (N3 Stage A) and its scoring against CSJ geometry
  occlusion_labels/     hand-labeled road occlusion on held-out windows; evaluation data, never training
                        data (docs/occlusion_labeling.md; page: scripts/label_occlusion.py)
  sim/                  offline only: simulated tracks, camera frames, the trained network's masks over a flight
                        (held-out imagery only), synthetic masks, scoring of solved slices; toy_slice.py, a small made-up slice
  scene_graph/          per-slice evidence: N1 predict, N2 lookup, N3 Stage B, expected candidate features
  causal_model/         N4 CSJ IDs and the hidden states of streets and rows, N5 position (a one-slice stand-in; a
                        factor graph is next); association.py solve_slice, jointly or in two stages
                        (params.yaml causal_model.solver). filter_loop.py chains slices;
                        scm/ the causal model built from a graph file, and its engines (ChiRho, bnlearn); solvers.py
                        one interface over every solver (not yet used by solve_slices);
                        noise values come in named sets (noise_sets). (planned) DoWhy-GCM fits, integrity
  viz/                  folium maps, Plotly figures, review pages
  baseline_slam/        (planned) modified SLAM baseline, RANSAC removed
  eval/                 (planned) Integrity Risk / Time-to-Alert / Availability comparison
annotations/occlusion/  hand-made occlusion labels, one JSON file per window; tracked by git, not DVC
configs/slice_graphs/   the slice's causal graph and its variants, read by the causal solvers
configs/scenarios/      versioned trajectory sets and CONOPS (tube radius, camera, integrity limits)
docs/                   integration plan, Phase 3 plan, one design note per phase
tests/                  mirrors src/csnav/; tests/fixtures holds real San Jose windows. tests/integration runs
                        the pipeline on real imagery; tests/live queries the servers (on request only)
.github/                CI on every push, manual checks; what runs when is in README's "Tests" section
```

**Dependency rules** (checked on every import by `tests/test_architecture.py`):
- Imports point one way: `geometry` <- `data`/`trajectory` <- `segmentation` <- `scene_graph` <-
  `causal_model`. `viz` sits on top: nothing below imports it. If lower code needs a picture, the
  calling script passes the drawing function in, as `train(render_canary=...)` does.
- `occlusion_labels` sits beside `scene_graph`, above `segmentation`, which never imports it: hand labels
  must not reach training.
- `scene_graph` and `causal_model` never import `sim`, `occlusion_labels`, `segmentation.reference`,
  `segmentation.feature_errors`, the label rasterizer or the streets client. Those know the truth
  or bypass the pinned manifest.
- Put a new pixel, ENU or WGS84 conversion in `geometry/`, not beside its first caller.

**One rule, one home.** A rule two stages must apply the same way (a frame conversion, a bearing,
what a junction is and how many legs it has, a split, a default) has one owner module, listed in
`docs/INTEGRATION_PLAN.md` §7.0; every other module imports it. Before writing a formula or a
geometric rule, look for its owner there, and give a new shared rule a row. Don't re-derive it
inline "because it is one line": the manifest once counted junction legs with its own rule next to
the calibration reference's, on the same streets. Where a copy can't be removed yet (the label
rasterizer, see §7.0), pin it with a test that the two agree.

**Shared settings come from one `params.yaml` key.** A setting more than one stage uses (the label
builder's width default, junction radius and merge distance under `ground_truth:`) is read from
that key by every script that needs it, through one constructor (`StreetRules.from_params`), and
declared in each stage's `params:`. Never let a script fall back to the code default for a setting
`params.yaml` defines: a changed value would then reach some outputs and not others.

## Data sources (pilot AOI: City of San José, CA)

- **Imagery:** `DPW_ImageryCached2025` — ArcGIS cached tile service, native EPSG:3857, ~1.9 cm/px
  at max zoom. Tiles are stored as the server's own JPEG/PNG bytes in `data/raw/dpw_imagery_native/`
  and reprojected to 4326 in memory by `data/imagery.py`, the only reader (the projection is
  datum-free, just a formula). Never build a tile path or open a tile elsewhere: use its `find_tile`
  and `read_tile`. `data/raw/dpw_imagery/` is a frozen archive of reprojected GeoTIFFs that only
  occlusion labeling reads (`occlusion_labels.geotiff_dir`); label fingerprints hash its bytes, so
  never write to it, convert it or delete it.
- **Streets:** CSJ `Streets` FeatureServer/Hub dataset — centerlines with width/lane attributes,
  refreshed weekly. Manifests built from this are pinned per flight-planning cycle and are not
  rebuilt mid-cycle on the weekly refresh.
- **Elevation:** USGS 3DEP (San Jose's own LIDAR product turned out to be contour lines, not a
  DEM) — used for AGL correction and, later, FOV occlusion modeling. Its heights are NAVD88, about
  33 m above the WGS84 ellipsoidal value here: convert with `csnav.geometry.vertical` first.

## Coding conventions

- Python, type-hinted throughout. Every public function/class gets a docstring stating units
  (meters vs. degrees, seconds vs. arbitrary time index) — this codebase mixes coordinate
  frames and unit ambiguity is the most likely source of silent bugs.
- Any function doing geometric math must state in its docstring which frame it operates in
  (WGS84 vs. local ENU) and must not silently accept the wrong one.
- Config (tube radius, trajectory sets, AOI bounds, model checkpoints) lives in versioned config
  files, not hardcoded constants — several of these (notably tube radius) are explicitly meant
  to be swept across experiments.
- Prefer `networkx.DiGraph` for both trajectory graphs and the slice DAG spec — matches
  DoWhy-GCM's expected graph structure and avoids a translation layer.
- **Never materialize the full per-tile dataset into memory or into one output artifact.**
  `data/ground_truth/` (and any future per-tile output — segmentation predictions, confusion-matrix
  inputs, etc.) is one file pair per imagery tile at full-AOI scale, which means hundreds of
  thousands of files, not hundreds. Any function that iterates such a dataset — building a review
  map, a QA gallery, a training manifest, anything — must consume it as a single-pass
  iterator/generator (load one tile, use it, let it be garbage-collected, load the next), never
  `list(...)`/`sorted(...)` the whole thing into memory first "to make it easier to compute a
  summary" or "because a helper needed `len()`". This already caused a real incident: an
  eager `[PanopticLabel.load(...) for ... in labels_dir.glob(...)]` in the ground-truth
  visualizer got the process SIGKILL'd (exit 137, no traceback — a killed process can't raise
  one) on a real ~260,000-tile label set, on top of a *separate* problem in the same code
  (one heavyweight rendering object per shape instead of one batched layer) that had already
  been "fixed" without anyone noticing the eager-list loop underneath it. See
  `docs/phase2_ground_truth_rasterization.md`'s "Memory" section for the full story and the
  before/after numbers.
  A batch view over the whole set (a map, a gallery page) is a second, distinct limit even
  once loading is properly lazy: it still has to hold *something* per tile (a vectorized
  feature, a DOM thumbnail) to draw them all together, and that stops being practical — for a
  human to review, or for a browser to render — long before Python runs out of memory. Give
  large-N entry points an explicit, cheap way to select a bounded subset (e.g. `--limit`/
  `--sample`, or scoping to a smaller precomputed set like one trajectory's manifest) rather
  than assuming "the whole label set" is ever the right amount of data to hand to one view.

## Maps

- **San José DPW imagery (`DPW_ImageryCached2025`) is the default basemap on every map.** Build
  every folium map on `csnav.viz.map_view.base_map`; never call `folium.Map(...)` directly, because
  folium's own default is OpenStreetMap. Esri World Imagery is the selectable fallback.
- **Never add OpenStreetMap tiles, not even as an opt-in layer.** Their access rules block locally
  generated pages like these (https://osm.wiki/Blocked), so the layer can never work here.

## Testing priorities

Given where the risk actually is (per the integration plan's open-items list):
1. CRS/reprojection correctness (EPSG:3857 -> 4326, WGS84 <-> local ENU round-trips) — test this
   before anything downstream.
2. Manifest builder: given a trajectory + tube radius, does the candidate landmark set match a
   hand-checked expectation for a small test trajectory?
3. Slice chaining: does `x(t-1) -> predict -> match -> posterior -> x(t+1)` actually decouple
   from other slices as intended (i.e., does changing slice `t+5`'s inputs leave slice `t`'s
   output unchanged)? This is the load-bearing tractability assumption — worth a regression test.
4. Confusion-matrix-derived noise priors actually flow into the GCM mechanism fitting, not just
   computed and discarded.
5. Any function that processes `data/ground_truth/` (or another per-tile output at that scale,
   including the segmentation split manifest, evaluation, and prediction outputs):
   does it actually run in ~O(1) memory per tile, or does it just work at whatever tile count the
   test fixture happened to use? A test against a handful of synthetic tiles will not catch an
   eager `list(...)`/`[... for ... in glob(...)]` load — this has already happened once. Prove it
   with a generator that would raise if consumed more than once, or a synthetic set large enough
   (thousands, not tens) to make an accidental full-materialization show up in timing/memory.

## Data pipeline (DVC): scope changes and failure modes already hit

These are not hypothetical — each one cost real time/bandwidth/disk before
being written down here.

- **To run the pipeline at a different scope (smaller AOI, a different
  imagery vintage, a different CONOPS parameter), edit `params.yaml`
  directly and run `uv run dvc repro`.** That is the default, first-choice
  action, full stop. Do not reach for `dvc exp run --set-param`, `--temp`,
  or a direct `scripts/*.py` invocation that bypasses DVC as a way to avoid
  touching a committed config value — those add real indirection (isolated
  temp directories, workspace-mutation surprises, separate recoverability
  rules) that is only worth it when explicitly asked for a side-by-side
  comparison or a disposable, non-committed test. If unsure whether a
  config value is meant to stay fixed, ask; don't route around it with
  machinery the person didn't ask for.
- **Commit `dvc.lock` after any real `fetch_imagery`/`fetch_streets`/
  `fetch_lidar` run whose output matters.** This repo went a long stretch
  with no committed `dvc.lock` entry for these stages at all, so a run that
  later got reconciled away (see `dvc.yaml`'s `fetch_imagery` stage and the
  README's "Why `dvc repro` doesn't go stale") had no record anywhere to
  recover from - not git, not a `.dvc` file, nothing.
- **Every file that matters is in git or in DVC, never in neither.** `data/` and `out/` are
  git-ignored, so a new file there is lost on a clone unless something tracks it. This went
  unnoticed for the training metrics and for the street snapshot behind the occlusion labels.
  - A stage output is cached by DVC, or, if small, marked `cache: false` and let through in
    `.gitignore`. For `cache: false` DVC keeps only the hash: commit the file together with
    `dvc.lock`, or `dvc repro` on a clone reruns the stage (for `train_segmentation`, retrains).
    `tests/test_dvc_deps.py` checks this for every output in `dvc.yaml`.
  - A file no stage produces but results depend on (a pinned download, hand-made data) is
    invisible to that test. Track it when you add it: `dvc add` plus a `.gitignore` exception for
    its `.dvc` file, or git if it is hand-made. Its fetch script must refuse to download again
    when the `.dvc` file exists.
  - Turning on caching for an output that already exists makes DVC see the stage as changed.
    Run `uv run dvc commit <stage>` before the next `dvc repro`.
- **A `dvc.yaml` stage's `deps:` must name the specific files a script
  actually imports, never a whole directory** like `src/csnav/data/arcgis`.
  DVC hashes a directory dependency by hashing everything inside it, so an
  unrelated file added anywhere in that directory marks every stage
  depending on it stale - this once forced a real, unnecessary
  multi-hundred-GB re-fetch of live imagery over an edit that had nothing
  to do with imagery. Verify the real dep list against the script's own
  `import` statements; don't guess or copy a sibling stage's list.
  `tests/test_dvc_deps.py` enforces this: every stage lists exactly the
  `src/` files its script reaches through imports (and data files like
  `viz/static/window_selector.js`). When it fails, fix the list it prints.
  Adding a dep to a stage that already ran makes DVC see the stage as
  changed even though its outputs are not; when the new dep cannot have
  changed them, record that with `uv run dvc commit <stage>` instead of
  rerunning, which matters for `build_ground_truth` and `train_segmentation`.

## What not to do

- Don't reintroduce a live/global spatial query in the runtime path — possible-roads lookups
  must hit the precomputed manifest, not CSJ Streets directly, at inference time.
- Don't collapse the state-estimation framing back into "predict the correct label" — that was
  an earlier misunderstanding this design deliberately corrected.
- Don't fit `Predict x(t)` statistically — it's specified as deterministic.
- Don't hardcode a tube radius anywhere; it's a swept experimental parameter.
- Don't author transition geometry into a scenario or a `TrajectorySet` — declare the rule and let
  the model generate it (`TrajectorySet` rejects a `role: transition` trajectory outright).
- Don't edit, regenerate or delete files in `annotations/occlusion/`, or replace the street snapshot they
  were drawn on (`occlusion_labels.streets`): labels are made by hand, and the snapshot decides which
  windows count. Changes go through the labeling page.
- Don't resume a training run whose config changed: `models/mask2former/` is `persist: true` so
  interrupted runs resume, and `csnav.segmentation.train.run_fingerprint` is what stops a
  different experiment from silently continuing an old `last.pt` - keep it covering every
  run-defining setting.
- Don't plot graph structure in lat/lon. The transition graph is a structural view; geography
  belongs on the folium maps.
- Don't load a whole per-tile dataset (`data/ground_truth/` or similar) into a `list` before
  processing it, and don't hand a whole such dataset to one rendering/aggregation call without a
  way to bound how much of it that call actually consumes. Both have already caused a real
  `SIGKILL` on real data — see the "coding conventions" bullet above.
