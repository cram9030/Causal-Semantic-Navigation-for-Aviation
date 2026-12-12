# Phase 3 plan: road-feature extraction and the slice-local SCM

**Status: proposal, for review before implementation.** Nothing here is built
yet. The "Open decisions" section at the end lists what needs an answer first.

Phase 3 (`INTEGRATION_PLAN.md` §5) encodes the per-slice DAG (§3.4) in
DoWhy-GCM and fits mechanisms for Predict, Possible roads, Match and
Posterior. The Match node compares what the segmenter saw with what the
manifest says should be visible. Mask2Former's output is a panoptic *mask*
(road / intersection instances), and the manifest holds CSJ *centerlines and
attributes*, so nothing can be compared until both are turned into the same
**features**. This document proposes which features to extract, how, where
each one enters the DAG, and which visualizations to build.

- [1. What we start from](#1-what-we-start-from)
- [2. Observation geometry](#2-observation-geometry)
- [3. Feature catalog](#3-feature-catalog)
- [4. Extraction algorithm](#4-extraction-algorithm)
- [5. How features enter the per-slice DAG](#5-how-features-enter-the-per-slice-dag)
- [6. Where the fitting data comes from](#6-where-the-fitting-data-comes-from)
- [7. Visualizations](#7-visualizations)
- [8. Code layout, config and DVC](#8-code-layout-config-and-dvc)
- [9. Tests](#9-tests)
- [10. Implementation order](#10-implementation-order)
- [11. Issues found while planning](#11-issues-found-while-planning)
- [12. Open decisions](#12-open-decisions)

---

## 1. What we start from

**Segmentation output** (`csnav.segmentation.model.PanopticResult`), on the
image's pixel grid:
- `semantic` band: 0 background, 1 road, 2 intersection;
- `instance` band, with one `PanopticInstance(instance_id, class_id, score,
  area_px)` per non-zero id;
- `confidence_map`: per-pixel segment score.

**What the labels taught the model.** This determines what can be extracted.
- A ROAD instance is a CSJ centerline buffered by `FOCWIDTH` with flat caps,
  with contiguous rows of the same street merged into one ribbon.
- An INTERSECTION instance is a **circle** at the derived junction, with
  radius = max(3 m, half the widest crossing road). It is drawn over the road
  pixels.

So the model learns curb-to-curb ribbons cut by discs at junctions. The disc
says where a junction is, but its shape carries nothing about the junction's
legs. Leg count and leg bearings must therefore come from the road ribbons
that touch the disc (§4).

**Manifest side** (`csnav.trajectory.manifest`): each `ManifestLandmark` holds
the clipped centerline (WGS84), `width` (m, from `FOCWIDTH`), `offset` (m) and
the raw CSJ `attributes`. Each `ManifestIntersection` holds its position and
the `segment_ids` that meet there.

**CSJ attributes**, using the example record (`OBJECTID 13`, Luther Dr):

| Field | Example | Meaning / units | Observable from a nadir road mask? |
|---|---|---|---|
| geometry `paths` | 6 vertices | centerline, WGS84 (lon, lat) | **Yes**: skeleton of the road mask |
| `FOCWIDTH` | 43.1 | face-of-curb (curb-to-curb) width, **feet** = 13.14 m | **Yes**: mask width × GSD |
| `ROWWIDTH` | 63.1 | right-of-way width, feet (19.23 m), includes sidewalks/setbacks | No. Sidewalk is not a class. Only shows up as width bias if the model bleeds onto sidewalks |
| `FROMINTERID` / `TOINTERID` | 29735 / 29737 | the segment's end intersections | **Yes, as topology**: a road instance ends at an intersection disc or a dead end |
| `MODELFLAG` | `S` | Single / Median / Divided | **Partly**: `D` looks like two parallel ribbons with a gap |
| `STREETCLASS`, `FUNCTCLASS`, `FHWAFUNCTCLASS` | `RE`, `LO`, 7 | road class | Not directly. Useful as a **prior** on width and detectability |
| `ONEWAYDIR` | `B` | travel direction | No. Needs lane markings/arrows, which aren't a class |
| `SPEEDLIMIT` | 25 | mph | No |
| `FULLNAME`, addresses, `ZIP*`, `MUNI*`, `ESN*` | | names/admin | No |
| `Shape_Length` | 554.43 | **feet**, in the layer's native State Plane SR, not meters | Indirectly: visible length is clipped by the FOV, so only a lower bound |
| `LASTUPDATE` | 1753910721000 | epoch ms (2025-07-30) | No. Useful as a staleness flag against an older imagery vintage |
| `CREATIONDATE` | -2208988800000 | 1900-01-01, a **sentinel** for "unknown" | No |

The example confirms the units. The path runs about 169 m north-south, which
is 554 ft and matches `Shape_Length`. So `Shape_Length` must never be read as
meters.

---

## 2. Observation geometry

These numbers set what is measurable. The scenario camera is 60° horizontal
× 45° vertical, nadir, level. Pixel counts are **not yet in the config**: the
GSD column assumes a 4096-px-wide sensor as a placeholder (see §12).

| AGL | Footprint (m) | GSD @ 4096 px | 6 m residential road | 13.1 m road (example) | Intersections in view, downtown grid (~80-150 m blocks) |
|---|---|---|---|---|---|
| 200 ft (61 m) | 70 × 50 | 1.7 cm (below the 6 cm imagery: cannot be simulated faithfully) | 350 px | 765 px | 0-1 |
| 1000 ft (305 m) | 352 × 252 | 8.6 cm | 70 px | 153 px | ~6-12 |
| 4000 ft (1219 m) | 1408 × 1010 | 34 cm | 17 px | 38 px | ~60-150 |

What each feature can tell us about the state `x_t = (lat, lon, height)`:
- **A straight road constrains one horizontal degree of freedom**: the
  position perpendicular to the road. Position along the road cannot be seen
  from it (the aperture problem).
- **An intersection, or two non-parallel roads, constrain both horizontal
  degrees of freedom.**
- **A road's pixel width constrains height.** Its true width is known from
  `FOCWIDTH`, so `h_AGL = FOCWIDTH_m · N_px / (2·tan(HFOV/2) · w_px)`. A
  ±0.5 m width error on a 13 m road is ~4 % of AGL, about ±12 m at 1000 ft.
  That is weak, but it is the only height cue a nadir road mask gives, and
  several roads average it down.
- **Low altitude is the hardest case for along-track position.** At 200 ft the
  frame often holds a single road and no intersection, so the posterior
  stretches along the road. Phase 4's integrity risk should see this, and the
  pre-flight observability map (§7, V10) can show it before flying.

Attitude (roll, pitch, yaw) is **not in the state**. Projecting pixels to the
ground needs it, so the plan treats it as a known input: from AHRS, and at
first the trajectory tangent heading, level. The road-bearing feature then
serves as a consistency check, and is ready to become a measurement if
heading is ever added to the state.

---

## 3. Feature catalog

Every feature has two sides:
- **observed**: extracted from the mask;
- **expected**: computed from a manifest landmark projected through a
  candidate state.

The Match mechanism scores the difference. All features are stored with
their frame (image px, or ground ENU m) explicit in the type, per CLAUDE.md.

### Tier 1: required

| # | Feature | Observed (image → ground) | Expected (manifest → camera) | Constrains | Main noise sources |
|---|---|---|---|---|---|
| F1 | **Road centerline** (polyline) | pruned skeleton of the road instance, simplified, projected to ground ENU | `ManifestLandmark.parts` clipped to the FOV at the candidate state | cross-track position (1 DOF per road direction) | occlusion (trees, shadows) shifts the skeleton toward the visible side; mask edge noise |
| F1a | ↳ perpendicular offset from the nadir point | signed distance (m) from the nadir point to the fitted line | the same, from the manifest line | horizontal position ⟂ road | as F1 |
| F1b | ↳ bearing (mod 180°) | principal direction of the centerline | manifest segment bearing | consistency check on attitude/heading | short or curved visible stretch |
| F1c | ↳ visible length and border truncation | length inside the frame; which ends touch the border | expected clipped length | weak along-track evidence (where a road ends in view) | occlusion; instance splitting |
| F2 | **Road width** (compare to `FOCWIDTH`) | robust statistic of 2 × distance-transform along the skeleton interior (px), × GSD (m) | `FOCWIDTH × 0.3048` (m), or in px via GSD(h) | **height** (scale), and identity (which road) | **one-sided**: occlusion only narrows; sidewalk/driveway bleed only widens. Not Gaussian. Default-width (6 m) roads carry no width information |
| F3 | **Detection score** | `PanopticInstance.score` | n/a | weights the association; drives the detect/false-positive terms | calibration shift at flight GSD |

### Tier 2: recommended for the first implementation

| # | Feature | Observed | Expected | Constrains | Notes |
|---|---|---|---|---|---|
| F4 | **Intersection position** | centroid of the intersection instance, projected to ground | `ManifestIntersection` lat/lon | **both horizontal DOF**: the fix that resolves the aperture problem | disc radius ≥ half the widest road (Phase 2 rasterizer), so the centroid is well defined |
| F5 | **Intersection leg count** | number of road skeleton branches entering the disc | `len(segment_ids)` at the manifest junction, cross-checked with CSJ `INTERSECTIONTYPE` (`3 Leg`/`4 Leg`) where the intersections layer is joined | identity (disambiguates T from + junctions) | a discrete confusion matrix, fitted |
| F6 | **Leg bearings** (sorted inter-leg angles) | bearings of the skeleton branches at the disc | bearings of the manifest segments at the junction | identity; heading-invariant if inter-leg angles are used | short legs are noisy at high AGL |
| F7 | **Local topology** | graph: intersection discs = nodes, road instances = edges | manifest subgraph via shared `segment_ids` (and `FROMINTERID`/`TOINTERID` if they join the intersections layer, §12) | identity of a *group* of detections, much stronger than one at a time | used in association (§5), not as its own GCM node |

### Tier 3: optional, add if Tier 1-2 leave clear gaps

| # | Feature | Source | Why |
|---|---|---|---|
| F8 | **Divided-road signature** | two parallel road instances with a consistent gap ↔ `MODELFLAG = D` | identity for arterials, which otherwise look like two unrelated roads |
| F9 | **Curvature / turning angle** of the centerline | skeleton polyline vs. manifest geometry | identity for curved roads; turning angle is scale-free |
| F10 | **Dead end in view** | skeleton endpoint inside the frame with no disc ↔ CSJ `INTTYPE = End` / no `TOINTERID` match | a rare, strong along-track fix |
| F11 | **Width ratio between roads in one frame** | ratio of two F2 widths | identity *without* knowing height (scale cancels): separates "wide road at high AGL" from "narrow road at low AGL" |
| F12 | **Road-area fraction / dense overlap** | IoU or chamfer distance between the predicted mask and the manifest roads rendered (buffered by `FOCWIDTH`) at the candidate state | needs no association; the same rendering drives the projected-vs-actual FOV view (V4) |
| F13 | **Street-class priors** | `STREETCLASS` / `FHWAFUNCTCLASS` | (a) impute width by class median instead of the flat 6 m default; (b) stratify P(detect) by width × GSD, since alleys and driveways at 4000 ft are expected to vanish |
| F14 | **Staleness flag** | `LASTUPDATE` later than the imagery vintage's capture year | down-weight or exclude a landmark when fitting on older vintages (any attribute edit bumps it, so this is a coarse flag) |

### Not extractable from the current classes

`ONEWAYDIR`, `SPEEDLIMIT`, lane count (CSJ has no lane field; markings aren't
a class), names, addresses, ZIP/municipality, `ROWWIDTH` (needs a sidewalk
class). These would need new segmentation classes, which is out of scope.

---

## 4. Extraction algorithm

This is per frame, in the image pixel frame, with no state knowledge. It is a
pure function of `PanopticResult` plus the camera intrinsics, so it is
testable on synthetic masks and on the Phase 2 ground-truth labels.

1. **Drivable mask** = road ∪ intersection. Skeletonize *this* mask, not
   each road alone, so the topology runs continuously through the junction
   discs. Use `skimage.morphology.medial_axis`, which returns the distance
   transform too.
2. **Prune spurs** shorter than ~1.5 × the local half-width. These are
   artefacts of corners and ragged mask edges.
3. **Build the skeleton graph** (`networkx`): nodes are junction pixels
   (degree ≥ 3) and endpoints, and edges are pixel chains. Contract junction
   nodes that fall inside the same intersection instance into one node.
4. **Assign edges to road instances** by majority of the instance band along
   the chain. Split any edge that crosses more than one instance.
5. **Road features (F1, F2)** per road instance:
   - Polyline: Douglas-Peucker simplification at ~1 px tolerance.
   - Offset and bearing: from the ground-projected polyline.
   - Width samples: 2 × distance transform at skeleton pixels, keeping only
     the *interior* samples. Exclude samples within (disc radius + half-width)
     of a junction node, or within one half-width of the image border.
   - Width summary: median, p75, IQR and sample count. Which statistic is
     least biased (p75 is a candidate, because occlusion only narrows) is
     decided by the calibration in V6, not assumed.
   - Flags: `touches_border`, `n_width_samples`, `occlusion_suspect` (high
     IQR).
6. **Intersection features (F4-F6)**: centroid of the instance; legs = road
   skeleton edges incident on the contracted node; leg bearings from the
   first ~2 half-widths of each edge.
7. **Ground projection**: pixel → ground ENU through the camera model at a
   given state and attitude (new `Camera.pixel_to_ground` /
   `ground_to_pixel`; see §8). Width converts with the *local* GSD at that
   pixel, not one frame-wide scale, so off-nadir frames stay correct.

The output is a `FrameObservation`, containing `RoadObservation` and
`IntersectionObservation` lists in **image coordinates**, plus a `project(state,
attitude)` method that returns ground-ENU versions. The split matters because
extraction happens once per frame, while projection happens once per
*candidate state* during inference.

---

## 5. How features enter the per-slice DAG

### 5.1 Node set

DoWhy-GCM nodes are scalar columns, so the vector state is split into scalar
nodes. Metric node values are in the **window's local ENU frame** (meters),
and the filter loop converts the posterior back to WGS84 before storing or
returning it (core decision 2).

```
                ┌──────────── slice t ──────────────────────────────────────────────┐
x_prev_e ─┐     │                                                                    │
x_prev_n ─┼─► s_pred ─► x_pred_{e,n,h} ─► x_t_{e,n,h} ─┬─► [road k plate] ──────────┐  │
x_prev_h ─┤   (det.)       (det.)       (tube noise)   │    r_k.detected            │  │
s_prev  ──┘     ▲                                      │    r_k.offset_obs          │  │
dt ─────────────┘                                      │    r_k.bearing_obs         ├─► (evidence)
                                                       │    r_k.width_px_obs        │  │
                                                       ├─► [intersection j plate] ──┤  │
                                                       │    i_j.detected            │  │
                                                       │    i_j.{e,n}_obs, i_j.legs │  │
                                                       └─► n_fp_road, n_fp_int ─────┘  │
                └────────────────────────────────────────────────────────────────────┘
posterior x_t (MAP + spread) ─► x_prev of slice t+1
```

| Node(s) | Kind | Mechanism | Fitted? |
|---|---|---|---|
| `x_prev_*`, `s_prev`, `dt` | root / evidence | previous posterior (as a distribution); elapsed time | no: set by the filter loop |
| `s_pred` | deterministic | constant-velocity arc-length progress along the active trajectory or transition (core decision 5; arc length is an explicit node) | **no** |
| `x_pred_{e,n,h}` | deterministic | `Trajectory.point_at(s_pred)` → ENU | **no** |
| `x_t_{e,n,h}` | latent (the target) | `x_pred` + containment noise: lateral 95 % at the tube radius (σ = r / 2.448, 2-D); vertical from a new vertical-containment config value | **no**: derived from CONOPS config; fitting it to simulated tracks would be circular |
| Possible roads | deterministic | `LandmarkManifest.query(FOV(x_t))` → which plates exist and their expected features | **no**: lookup only (core decision 3) |
| `r_k.detected`, `i_j.detected` | Bernoulli | P(detect \| class, width_px, GSD band) | **yes**: Beta prior from Phase 2 `NoisePriors.p_detect`, updated with flight-GSD counts |
| `r_k.offset_obs`, `r_k.bearing_obs` | continuous | expected value (geometry) + fitted noise | **yes**: noise density |
| `r_k.width_px_obs` | continuous | `FOCWIDTH_m / GSD(x_t_h)` + **asymmetric** fitted noise (skew-normal or empirical KDE) | **yes** |
| `i_j.{e,n}_obs`, `i_j.legs` | continuous / categorical | expected + fitted 2-D noise; leg-count confusion matrix | **yes** |
| `n_fp_road`, `n_fp_int` | Poisson | rate = Gamma(`NoisePriors.fp_rate`) × footprint area(x_t_h) | **yes**: Phase 2 prior + flight-GSD update |

A **plate** is one block of nodes per candidate landmark, unrolled per window.
- The DAG is per window, and the windows' manifests are already precomputed
  and pinned, so each window's DAG can be precomputed too.
- The number of plates per slice is bounded by `query(FOV)`: about 5-30
  landmarks at 1000 ft.
- Mechanisms are **tied by class**: every road plate shares one fitted
  offset/width/detect mechanism. They are fitted once on pooled data and
  assigned to every plate node; they are not refitted per node.

### 5.2 What GCM does and what our code does

**DoWhy-GCM** holds the graph and the mechanisms.
- It fits the class-tied measurement mechanisms (`gcm.fit` on the pooled
  table).
- It samples from the model (`draw_samples`, `interventional_samples`).
- It reports how well the mechanisms fit (`gcm.evaluate_causal_model`).
- It answers what-if queries, which later pay for themselves in Phase 4/5:
  "what if intersection *j* had been missed?" or "do(width noise ×2)".

Deterministic nodes are custom `FunctionalCausalModel` subclasses with a
no-op `fit`.

**DoWhy-GCM has no MAP / evidence-conditioning query for a continuous
latent.** `GCMFitter.map_query(evidence)` in the UML is therefore our code,
built on GCM's mechanisms:
1. Draw candidate `x_t` particles from the prior part of the model.
2. Project the manifest through each particle to get expected features.
3. **Associate** observations to expected landmarks: gated Hungarian
   assignment on Mahalanobis cost, with topology (F7) as a tie-breaker.
4. Score each particle as matched-feature densities × P(miss) for unmatched
   expected landmarks × Poisson(FP) for unmatched observations.
5. Report the MAP plus the weighted spread. Phase 4 uses the spread for
   integrity risk.

To make step 4 possible, every fitted noise model must expose a density. That
rules out GCM's bare `EmpiricalDistribution`; use scipy-backed or KDE noise
models instead.

The alternative is a dense likelihood (F12), which needs no association step.
The plan keeps it as a diagnostic (V4) and as a later A/B option, not as the
v1 likelihood: the per-landmark version is what makes the explanation
causal ("the posterior moved because intersection *j* was matched").

### 5.3 How the Phase 2 noise priors flow in (testing priority 4)

`NoisePriors.kernel(class, "holdout_strict/pooled")` provides the
**prior** for the `detected` and `n_fp_*` mechanisms:
- the Beta for P(detect) and the Gamma for the false-positive rate,
  used as conjugate priors;
- the class-swap Dirichlet, which feeds the association cost.

Fitting on flight-GSD simulated frames *updates* those priors; it does not
replace them. A test asserts the fitted mechanism parameters move when the
prior file changes.

---

## 6. Where the fitting data comes from

Fitting a measurement mechanism needs the **true** `x_t`, which only
simulation provides. The proposed `csnav.sim` package:

1. **True-track sampler.** Sample flown tracks inside the tube (and the
   transition families) of the scenario, with a configurable lateral/vertical
   wander. It records the true state, the attitude and the arc length per
   slice.
2. **Frame renderer.** For each true state:
   - compute the FOV footprint (the existing `Camera` plus the new projection);
   - mosaic the DPW level-21 tiles under it, one tile at a time;
   - resample to the camera's pixel grid at GSD(h).

   This yields a nadir ortho-approximation of a camera frame. It is also the
   "mosaic + resample to flight GSD" step that `phase2_segmentation.md`
   already lists as the prerequisite for altitude-band noise priors, so it
   serves both.
3. **Vintage discipline (core decision 8).** Measurement mechanisms are
   fitted on frames rendered from **hold-out vintages** (2026/2016) over
   **spatial-test blocks**. Mask2Former never saw that imagery.
4. **Per-slice rows.** Run Mask2Former → extract features → associate against
   the manifest projected through the *true* state → write one row per
   matched, missed or false-positive landmark. Stream to Parquet shards, never
   one in-memory list (CLAUDE.md memory rule).

**Domain gap (a risk, not a detail).** The checkpoint was trained on 6 cm
native tiles. At 1000 ft and 4096 px the GSD is ~8.6 cm, which is close; at
4000 ft it is 34 cm, which is far. Expect detection and width quality to fall
with altitude. The fitted mechanisms will *measure* that, which is the point,
but if the drop is severe the segmenter needs GSD-augmented fine-tuning
before Phase 3 numbers mean much. See §12.

---

## 7. Visualizations

Graph-structure views are Plotly with layered layouts, never lat/lon (CLAUDE.md
"what not to do"). Geographic views are folium. Every view with many slices
or frames takes a bounded selection (`--slices`, `--limit`, one trajectory
window) rather than rendering everything.

### Requested

| # | View | What it shows |
|---|---|---|
| V1 | **Per-slice DAG** | One window's DAG with plates collapsed to "road ×K / intersection ×J" (expandable). Nodes are coloured by kind: root/evidence, deterministic, fitted, latent target. Hover shows the mechanism type, the parameter summary and the fit metric from `evaluate_causal_model`. |
| V2 | **Full DAG** | The slice chain across a flight. Slices are collapsed super-nodes; one selected slice expands. Its **Markov blanket** (`x(t-1)`, `x(t+1)`) is highlighted, and a d-separation check result is shown inline. Window switches (a new pinned manifest) and transitions are marked on the chain. |
| V3 | **Fit mechanisms** | One panel per fitted mechanism: residual histogram with the fitted density overlaid; PIT/QQ calibration; residual vs. conditioning variable (GSD band, street class, width). Also P(detect) curves vs. width_px with the Phase 2 prior shown alongside, the leg-count confusion matrix, and the false-positive rate vs. AGL. The deterministic Predict node gets predicted vs. true arc length over time. |
| V4 | **Projected vs. actual FOV** | (a) **Map** (folium): trajectory, tube, window manifest, and three footprints (at predicted `x_t`, at the posterior, at the true `x_t`). Manifest landmarks are coloured matched / missed / out-of-view, and false-positive detections are projected to ground. (b) **Image panel**: the rendered true frame with three layers: the segmentation mask, the manifest roads projected through the *predicted* pose (buffered by `FOCWIDTH`), and the same through the *posterior* pose. Misregistration is visible directly. A slice slider steps through a run. |

### Proposed additions

| # | View | Why it's worth it |
|---|---|---|
| V5 | **Feature-extraction QA gallery** | Per frame: image, mask, pruned skeleton, simplified centerlines, perpendicular width ticks, junction nodes with leg bearings. Annotated with measured vs. `FOCWIDTH`. The first place an extractor bug will show. Bounded sample, in the style of the Phase 2 gallery. |
| V6 | **Width calibration** | Measured width vs. `FOCWIDTH`, faceted by GSD band, street class and vintage, with the median/p75 estimators compared. It decides which width statistic F2 uses and is the data behind the width mechanism. Run first on GT labels (should be ~exact) and then on predictions. |
| V7 | **Per-slice likelihood surface** | Heatmap of the observation likelihood over (e, n) at the MAP height, plus a likelihood-vs-height profile, with predicted, MAP and true states marked. Shows the along-road ridge (aperture problem) and how an intersection collapses it. The best single explainability figure for the SCM. |
| V8 | **Filter-run dashboard** | Time series per slice: along-track / cross-track / height error (predicted and posterior), posterior σ, NEES consistency, matched / missed / false-positive counts, active window and trajectory, tube containment. The Phase 4 comparison builds on it. |
| V9 | **Slice-decoupling check** | Perturb slice *t+5*'s inputs and plot slice *t*'s output before and after: it should be identical. The visual companion of testing priority 3. |
| V10 | **Pre-flight observability map** | Computed from the manifest alone, before flight: along each trajectory, the expected number of visible roads and intersections and the rank and conditioning of the horizontal constraint (a GDOP-like number) per window and AGL. It shows where along-track position will be unobservable, which is useful for Phase 4 and for choosing tube radius and altitude. |
| V11 | **Association view** | The bipartite match per slice (observations ↔ expected landmarks) with costs and gating, so a bad posterior can be traced to a wrong association. |

---

## 8. Code layout, config and DVC

```
src/csnav/
├── geometry/
│   └── camera.py              # + Camera.pixel_to_ground / ground_to_pixel / gsd_at (ENU m <-> image px)
├── segmentation/
│   └── features.py            # extraction (§4): PanopticResult -> FrameObservation (image frame only)
├── sim/
│   ├── tracks.py              # true-track sampler inside tubes/transition families
│   └── frames.py              # footprint -> streamed tile mosaic -> camera-grid frame at GSD(h)
├── scene_graph/
│   ├── expected.py            # manifest landmark + candidate state -> expected features
│   ├── association.py         # gated Hungarian + topology tie-break
│   └── slice_builder.py       # SliceBuilder (UML): predict -> lookup -> match
├── causal_model/
│   ├── slice_dag_spec.py      # SliceDAGSpec.to_networkx(): per-window DAG with plates
│   ├── mechanisms.py          # deterministic FCMs; class-tied noise models with densities
│   ├── fit_gcm.py             # GCMFitter.fit / map_query (particle posterior over GCM mechanisms)
│   └── filter_loop.py         # FilterLoop.run: chains slices, ENU <-> WGS84 at the boundary
└── viz/
    ├── causal_view.py         # V1, V2, V3, V9 (Plotly)
    ├── fov_view.py            # V4, V7, V10, V11
    └── feature_view.py        # V5, V6, V8
```

- **Dependencies**: a new `causal` extra holding `dowhy` (version pinned after
  checking its numpy/scipy constraints against the `ml` extra),
  `scikit-image` and `scipy`. A `pyarrow` extra for Parquet shards.
- **Config**: a new `causal_model:` block in `params.yaml`. It holds the
  simulation seed and track count, the wander scales, the particle count,
  the association gate, the width statistic, the GSD bands, and which
  vintages and splits are used for fitting. Camera pixel dimensions and a
  vertical containment value go in the scenario's `conops` block next to the
  tube radius (a swept parameter, never a constant).
- **DVC stages**, each with an explicit file-level `deps:` list (CLAUDE.md DVC
  rule):
  1. `calibrate_features`: run F1/F2 on GT labels and on predictions over
     eval tiles → V5, V6;
  2. `simulate_flights`;
  3. `extract_slice_features`;
  4. `fit_slice_scm`;
  5. `run_filter`;
  6. `visualize_causal`.

---

## 9. Tests

Ordered by CLAUDE.md's testing priorities:

1. **Projection round-trips**: `ground_to_pixel(pixel_to_ground(p)) == p`;
   nadir GSD equals `2·h·tan(HFOV/2)/N_px`; off-nadir local GSD varies
   correctly; ENU ↔ WGS84 at the slice boundary.
2. **Extraction on synthetic masks**: a straight ribbon of known width and
   angle recovers centerline, bearing and width to within 1 px. A + and a T
   junction recover leg counts and bearings. A ribbon cut by the image border
   is flagged. A one-sided occlusion narrows the median but not p75 (the
   asymmetry claim).
3. **Extraction on Phase 2 GT labels**: the measured width matches the
   `SegmentInfo.width_m` the label was rasterized at (closed loop). The loop
   runs as a single-pass generator, with the "raises if consumed twice"
   fixture (priority 5).
4. **Expected features**: on a hand-built manifest at a known state, the
   expected offset, bearing and width_px match hand-computed values.
5. **Slice decoupling** (priority 3): changing slice *t+5*'s observations
   leaves slice *t*'s posterior bit-identical; `nx` d-separation holds on the
   full chain given the blanket.
6. **Priors flow in** (priority 4): changing `noise_priors.json` changes the
   fitted detect and false-positive mechanisms.
7. **Posterior sanity**: on a synthetic frame with one road, the posterior
   variance is large along the road and small across it; adding an
   intersection collapses both.

---

## 10. Implementation order

1. **Config and dependencies**: camera pixel dimensions, vertical
   containment, the `causal_model:` params block, the `causal` extra.
2. **Camera projection** (`pixel_to_ground`, `ground_to_pixel`, `gsd_at`)
   with round-trip tests.
3. **Feature extraction** (F1-F6) with synthetic-mask tests, then the
   GT-label closed loop, then **V5 and V6** on native tiles. This milestone
   answers "is width recoverable, and with which statistic" before anything
   depends on it.
4. **Simulation**: track sampler and frame renderer.
5. **Expected features and association**, with V11.
6. **SliceDAGSpec, mechanisms and GCM fit**, with **V1, V2 and V3**.
7. **Filter loop and map_query**, with **V4, V7, V8 and V9** and the
   decoupling test.
8. **V10** (manifest-only, so it can come earlier if wanted), plus docs: a
   `docs/phase3_slice_scm.md` reference and an `INTEGRATION_PLAN.md` §6/§7
   update.

Tier-3 features (F8-F14) are added only where V6, V7 or V8 show a gap that
they would close.

---

## 11. Issues found while planning

These affect Phase 3 directly and are worth deciding on now:

- **Datum mismatch in AGL.** Waypoint heights are ellipsoidal (WGS84), and
  `coverage.agl_from_elevation` subtracts the 3DEP elevation directly. 3DEP
  publishes NAVD88 orthometric heights, so the geoid undulation (about -32 m
  in San Jose) is ignored and **AGL comes out ~32 m too low**. That is ~10 %
  at 1000 ft. It matters more in Phase 3 than before, because height is now
  estimated, and the width cue (F2) is a direct AGL measurement. The fix is
  a GEOID18 correction in the AGL provider. pyproj's geoid grid would need
  to be vendored or fetched from an allowed host. The magnitude should be
  verified against a known point before relying on it.
- **AOI vs. scenario coverage.** The imagery AOI in `params.yaml` is a
  ~0.9 × 0.8 km downtown block, while `san_jose_downtown.yaml` spans ~4.5 × 4
  km. Only the first ~1 km of `t_p` has imagery under it, so end-to-end
  simulated flights need either a wider imagery fetch or a dev scenario sized
  to the current AOI.
- **No camera pixel dimensions in config.** GSD, and so width, F2 and the
  whole height cue, are undefined until there are.

---

## 12. Open decisions

1. **Camera sensor resolution** (pixels, H × V). 4096 px wide is the
   placeholder used above.
2. **Coverage for simulated flights**: widen the imagery AOI (a large fetch)
   or add a dev scenario inside the current AOI? The recommendation is a dev
   scenario first.
3. **Segmentation domain gap**: proceed with the current native-GSD
   checkpoint and let the fitted mechanisms measure the drop, or first add a
   GSD-augmented fine-tune? The recommendation is to proceed and decide from
   V3/V6.
4. **Vertical containment**: a separate CONOPS value for the height prior,
   since the tube is lateral only today.
5. **Geoid correction**: fix it as part of Phase 3 step 1, or track it
   separately?
6. **`FROMINTERID`/`TOINTERID` join**: verify whether these IDs key into the
   CSJ Street Intersections layer. If they do, F5/F7 get authoritative
   topology instead of geometry-derived clustering.
7. **Tier scope for v1**: Tier 1 + Tier 2 is the recommendation, with Tier 3
   on evidence.
