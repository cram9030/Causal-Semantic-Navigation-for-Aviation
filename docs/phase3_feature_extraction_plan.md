# Phase 3 plan: road-feature extraction and the slice-local SCM

**Status: proposal, revision 2, for review before implementation.** Nothing
here is built yet.

**What changed from revision 1.** The predicted state is an *input* to feature
extraction, and the SCM's job is to *identify landmarks*, not to estimate the
state.
- The predicted height sets the image scale used to turn pixel widths into
  meters. Width no longer feeds height.
- The SCM decides which mapped road or intersection each detection is, with a
  likelihood.
- A separate localization step turns the identified landmarks' known
  geometry into the estimate of `x(t)`.
- Sensitivity studies and the infrastructure issues found while planning are
  deferred to their own plans. This plan is about getting every component
  working end to end.

Phase 3 (`INTEGRATION_PLAN.md` §5) encodes the per-slice DAG (§3.4) in
DoWhy-GCM and fits mechanisms for Predict, Possible roads, Match and
Posterior. Mask2Former's output is a panoptic *mask* (road and intersection
instances), and the manifest holds CSJ *centerlines and attributes*. Nothing
can be matched until both are turned into the same **features**.

This document proposes:
- the runtime flow;
- which features to extract, and how;
- how the SCM uses them to identify landmarks;
- how localization uses the identified landmarks;
- which visualizations to build.

- [1. Runtime flow](#1-runtime-flow)
- [2. What we start from](#2-what-we-start-from)
- [3. Observation geometry](#3-observation-geometry)
- [4. Feature catalog](#4-feature-catalog)
- [5. Extraction algorithm](#5-extraction-algorithm)
- [6. The slice SCM: landmark identification](#6-the-slice-scm-landmark-identification)
- [7. Localization: from identified landmarks to x(t)](#7-localization-from-identified-landmarks-to-xt)
- [8. Where the fitting data comes from](#8-where-the-fitting-data-comes-from)
- [9. Visualizations](#9-visualizations)
- [10. Code layout, config and DVC](#10-code-layout-config-and-dvc)
- [11. Tests](#11-tests)
- [12. Implementation order](#12-implementation-order)
- [13. Deferred: separate plans](#13-deferred-separate-plans)

---

## 1. Runtime flow

```
x(t-1) estimate ──► Predict x̂(t) ──────────────┬──────────────────────────────┐
                    (deterministic: lat, lon,  │                              │
                     height, arc length;       ▼                              │
                     attitude from AHRS)   Possible roads                     │
                                           = manifest ∩ FOV(x̂(t), tube)       │
                                               │ candidate landmarks          │
camera frame ──► Mask2Former ──► extract ──────┤ + their known geometry       │
                 (pixels)       features      ▼                              │
                                (px → m     Slice SCM: which landmark is      │
                                 using x̂(t)) each detection?                  │
                                               │ P(identity) per detection,   │
                                               │ MAP association, P(correct)  │
                                               ▼                              │
                                           Localization ◄────────── prior x̂(t)┘
                                           (known landmark geometry ↔ image)
                                               │
                                               ▼
                           x(t) estimate (WGS84) + integrity ingredients
                           (covariance, P(correct landmark) per landmark and joint)
                                               │
                                               ▼
                                         x(t+1) prior
```

The four §3.4 nodes keep their meaning:
- **Predict x(t)**: unchanged, deterministic (core decision 5). Its height and
  attitude are what convert image measurements to meters.
- **Possible roads**: unchanged. It is a lookup against the pinned manifest
  for the FOV at the predicted state, widened by the tube.
- **Mask2Former match**: this is now the **identification** step. It produces
  likelihoods over *which manifest landmark* each detection is (or a false
  positive).
- **Posterior**: this is now two parts:
  - the posterior over landmark identities, which is the SCM's output;
  - the state estimate that localization computes from those identities.

Integrity ingredients include **the probability that each landmark was
identified correctly**, because a wrong identification is the failure mode
that moves the position estimate without inflating its covariance.

This refines the wording of `INTEGRATION_PLAN.md` §3.1, §3.4 and §3.5, which
describe the SCM as estimating `x_t` directly. Updating that text is part of
step 1 in §12.

---

## 2. What we start from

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

So the disc carries the junction's location but nothing about its legs. Leg
count and leg bearings must come from the road ribbons that touch the disc
(§5).

**Manifest side** (`csnav.trajectory.manifest`): each `ManifestLandmark` holds
the clipped centerline (WGS84), `width` (m, from `FOCWIDTH`), `offset` (m) and
the raw CSJ `attributes`. Each `ManifestIntersection` holds its position and
the `segment_ids` meeting there. This known, surveyed geometry is what
localization (§7) uses once a detection has been identified.

**CSJ attributes**, using the example record (`OBJECTID 13`, Luther Dr):

| Field | Example | Meaning / units | Observable from a nadir road mask? |
|---|---|---|---|
| geometry `paths` | 6 vertices | centerline, WGS84 (lon, lat) | **Yes**: skeleton of the road mask |
| `FOCWIDTH` | 43.1 | face-of-curb (curb-to-curb) width, **feet** = 13.14 m | **Yes**: mask width in px × GSD at the predicted height |
| `ROWWIDTH` | 63.1 | right-of-way width, feet (19.23 m), includes sidewalks | No. Sidewalk is not a class |
| `FROMINTERID` / `TOINTERID` | 29735 / 29737 | the segment's end intersections | **Yes, as topology**: a road instance ends at an intersection disc or a dead end |
| `MODELFLAG` | `S` | Single / Median / Divided | **Partly**: `D` looks like two parallel ribbons with a gap |
| `STREETCLASS`, `FUNCTCLASS`, `FHWAFUNCTCLASS` | `RE`, `LO`, 7 | road class | Not directly. Useful as a prior on width and detectability |
| `ONEWAYDIR` | `B` | travel direction | No. Needs lane markings, which aren't a class |
| `SPEEDLIMIT` | 25 | mph | No |
| `FULLNAME`, addresses, `ZIP*`, `MUNI*`, `ESN*` | | names/admin | No |
| `Shape_Length` | 554.43 | **feet**, in the layer's native State Plane SR, not meters | Only a lower bound: the visible length is clipped by the FOV |
| `LASTUPDATE` | 1753910721000 | epoch ms (2025-07-30) | No. Usable as a staleness flag against an older imagery vintage |
| `CREATIONDATE` | -2208988800000 | 1900-01-01, a **sentinel** for "unknown" | No |

The example confirms the units. The path runs about 169 m north-south, which
is 554 ft and matches `Shape_Length`. So `Shape_Length` must never be read as
meters.

---

## 3. Observation geometry

The scenario camera is 60° horizontal × 45° vertical, nadir, level. Pixel
counts are not in the config yet. A **4096 × 3072 placeholder** goes into the
scenario `conops.camera` block so the pipeline runs; choosing a real sensor
is deferred (§13).

| AGL | Footprint (m) | GSD @ 4096 px | 6 m residential road | 13.1 m road (example) | Intersections in view, downtown grid (~80-150 m blocks) |
|---|---|---|---|---|---|
| 200 ft (61 m) | 70 × 50 | 1.7 cm (below the 6 cm imagery: cannot be simulated faithfully) | 350 px | 765 px | 0-1 |
| 1000 ft (305 m) | 352 × 252 | 8.6 cm | 70 px | 153 px | ~6-12 |
| 4000 ft (1219 m) | 1408 × 1010 | 34 cm | 17 px | 38 px | ~60-150 |

**How the predicted state enters measurement.** Every metric feature is
converted using the predicted state:
- a width in meters is `width_px × GSD`, with GSD taken from the predicted
  height at that pixel;
- an offset or position in meters comes from projecting the pixel to the
  ground through the predicted pose.

So **an error in x̂(t) becomes an error in the features**:
- A height error scales every metric measurement proportionally. A 10 %
  height error is a 10 % width error: 13.1 m reads as 11.8-14.4 m.
- A horizontal error shifts every projected position by the same vector.

The identification mechanisms (§6) are fitted on simulated frames where x̂(t)
differs from the truth by realistic amounts, so this error is part of the
fitted noise rather than ignored. Features that do not depend on the
prediction (bearings, leg counts, width *ratios*) are kept separately because
they stay informative when the prediction is poor.

**What identified landmarks give localization:**
- A road constrains position perpendicular to itself only. Position along it
  cannot be seen (the aperture problem).
- An intersection, or two non-parallel roads, constrain both horizontal
  directions.
- At 200 ft the frame often holds a single road and no intersection. The
  estimate then stays at the prediction along the road, and the covariance
  should say so.

Attitude (roll, pitch, yaw) is **not in the state**. It is treated as a known
input: from AHRS, and at first the trajectory tangent heading, level.

---

## 4. Feature catalog

Every identification feature has two sides:
- **observed**: extracted from the mask and converted with x̂(t);
- **expected**: from the candidate landmark's manifest record, projected
  through x̂(t).

The **Use** column says where a feature is consumed: **ID** is the SCM's
identification (§6) and **Loc** is localization (§7). Frames (image px vs.
ground ENU m) are explicit in the types, per CLAUDE.md.

### Tier 1: required

| # | Feature | Observed | Expected (candidate landmark) | Use | Main noise sources |
|---|---|---|---|---|---|
| F1 | **Road centerline** (polyline, image px) | pruned skeleton of the road instance, simplified | `ManifestLandmark.parts` projected to the image through x̂(t) | **Loc**: sampled centerline points become point-to-line correspondences | occlusion shifts the skeleton toward the visible side; mask edge noise |
| F1a | ↳ perpendicular offset from the predicted nadir point (m) | signed distance from the projected line | the same, from the manifest line | **ID** (gated by the tube radius) | F1 noise + x̂(t) horizontal error |
| F1b | ↳ bearing (mod 180°) | principal direction of the centerline | manifest segment bearing | **ID** (prediction-independent apart from yaw) | short or curved visible stretch |
| F1c | ↳ visible length, border truncation | length inside the frame; which ends touch the border | expected clipped length | **ID** (weak) | occlusion; instance splitting |
| F2 | **Road width** (compare to `FOCWIDTH`) | robust statistic of 2 × distance-transform along the skeleton interior (px), × GSD(x̂ height) (m) | `FOCWIDTH × 0.3048` (m) | **ID** | **one-sided**: occlusion only narrows; sidewalk bleed only widens. Not Gaussian. Height error in x̂ scales it. Default-width (6 m) roads carry no width information |
| F3 | **Detection score** | `PanopticInstance.score` | n/a | **ID**: false-positive vs. real | calibration shift at flight GSD |

### Tier 2: recommended for the first implementation

| # | Feature | Observed | Expected | Use | Notes |
|---|---|---|---|---|---|
| F4 | **Intersection position** | centroid of the intersection instance (px; m via x̂(t)) | `ManifestIntersection` lat/lon | **ID** (gated) and **Loc**: point-to-point correspondence, fixing both horizontal directions | disc radius ≥ half the widest road, so the centroid is well defined |
| F5 | **Intersection leg count** | road skeleton branches entering the disc | `len(segment_ids)`, cross-checked with CSJ `INTERSECTIONTYPE` where joined | **ID** | prediction-independent; fitted confusion matrix |
| F6 | **Leg bearings** (sorted inter-leg angles) | bearings of skeleton branches at the disc | manifest segment bearings at the junction | **ID** | inter-leg angles are heading-invariant |
| F7 | **Local topology** | graph: discs = nodes, road instances = edges | manifest subgraph via shared `segment_ids` | **ID**: joint association across detections | the strongest disambiguator; used in the joint step (§6.3), not as its own node |

### Tier 3: optional, add if Tier 1-2 leave clear gaps

| # | Feature | Source | Why |
|---|---|---|---|
| F8 | **Divided-road signature** | two parallel road instances with a consistent gap ↔ `MODELFLAG = D` | identity for arterials, which otherwise look like two unrelated roads |
| F9 | **Curvature / turning angle** | skeleton polyline vs. manifest geometry | identity for curved roads; turning angle is scale-free |
| F10 | **Dead end in view** | skeleton endpoint inside the frame with no disc ↔ CSJ `INTTYPE = End` | rare but distinctive |
| F11 | **Width ratio between roads in one frame** | ratio of two F2 widths | identity that is unaffected by height error in x̂(t) (scale cancels) |
| F12 | **Dense overlap** | IoU or chamfer distance between the predicted mask and manifest roads rendered at x̂(t) | needs no association; drives the projected-vs-actual view (V4) |
| F13 | **Street-class priors** | `STREETCLASS` / `FHWAFUNCTCLASS` | impute width by class instead of the flat 6 m default; stratify P(detect) |
| F14 | **Staleness flag** | `LASTUPDATE` later than the imagery vintage | down-weight a landmark when fitting on older vintages |

### Not extractable from the current classes

`ONEWAYDIR`, `SPEEDLIMIT`, lane count, names, addresses, ZIP/municipality,
and `ROWWIDTH`. These would need new segmentation classes, which is out of
scope.

---

## 5. Extraction algorithm

There are two stages, so extraction runs once per frame while conversion to
metric uses x̂(t):

**Stage A: image frame, state-free.** This is a pure function of
`PanopticResult` plus the camera intrinsics, testable on synthetic masks and
Phase 2 labels.

1. **Drivable mask** = road ∪ intersection. Skeletonize this mask, not each
   road alone, so topology runs continuously through the junction discs. Use
   `skimage.morphology.medial_axis`, which returns the distance transform
   too.
2. **Prune spurs** shorter than ~1.5 × the local half-width.
3. **Build the skeleton graph** (`networkx`): nodes are junction pixels and
   endpoints, and edges are pixel chains. Contract the junction nodes inside
   one intersection instance into a single node.
4. **Assign edges to road instances** by majority of the instance band along
   the chain. Split any edge that crosses more than one instance.
5. **Road features (F1, F1b, F1c, F2 in px)**:
   - polyline by Douglas-Peucker simplification at ~1 px tolerance;
   - width samples as 2 × distance transform at the skeleton's *interior*
     pixels (excluding pixels near junctions and the image border);
   - width summaries: median, p75, IQR and sample count. Which statistic is
     used is decided by V6, not assumed;
   - flags: border contact, sample count, occlusion suspected.
6. **Intersection features (F4 in px, F5, F6)**: centroid, legs (incident
   road edges), and leg bearings from the first ~2 half-widths of each edge.

The output is a `FrameObservation` in **image coordinates**.

**Stage B: metric, given x̂(t).**
`FrameObservation.to_metric(predicted_state, attitude, camera)`:
- projects pixels to ground ENU (meters) through the new
  `Camera.pixel_to_ground`;
- converts widths with the local GSD at each pixel, so off-nadir frames stay
  correct;
- computes offsets relative to the predicted nadir point.

The output is a `MetricObservation`. The image-frame data is kept alongside
it, because localization (§7) works from pixel observations and not from
ground positions projected through the prediction.

---

## 6. The slice SCM: landmark identification

### 6.1 Question and graph

The question is: **for each detection d, which candidate landmark k is it, or
is it a false positive?** The causal story for one detection:

```
x(t-1) ─► s_pred ─► x̂(t) ───────────────┬──────────────────────┐
dt ──────┘  (det.)   (det.)             │                      │
                       │                ▼                      ▼
                       ▼        candidate set C(x̂)      x_t (true, latent)
                Possible roads ───► L_d ∈ C ∪ {FP}      = x̂ + tube error
                (det. lookup)        │  (identity)             │
                                     ▼                         │
                         landmark attributes A(L_d)            │
                         (FOCWIDTH, bearing, position,         │
                          legs; det. lookup)                   │
                                     │                         │
                                     └──────────┬──────────────┘
                                                ▼
                    observed features O_d (width_m, offset, bearing,
                    legs, position, score), converted with x̂(t)
```

| Node | Kind | Mechanism | Fitted? |
|---|---|---|---|
| `x_prev_*`, `s_prev`, `dt` | root / evidence | previous estimate; elapsed time | no: set by the filter loop |
| `s_pred`, `x̂(t)` | deterministic | constant-velocity arc-length progress, then `Trajectory.point_at` (core decision 5; arc length is an explicit node) | **no** |
| Possible roads / `C(x̂)` | deterministic | `LandmarkManifest.query(FOV(x̂(t)) ⊕ tube)` | **no**: lookup only (core decision 3) |
| `L_d` | latent categorical | prior P(L_d = k \| x̂): visibility × P(detect \| class, width_px at x̂ height); P(FP) from the false-positive rate × footprint area | **yes**: seeded from Phase 2 `NoisePriors` |
| `A(L_d)` | deterministic | the manifest record of k: `FOCWIDTH`, bearing, ENU geometry, leg count | **no** |
| `x_t` | latent | x̂ + containment error: lateral 95 % at the tube radius; a vertical value from config | **no**: from CONOPS config |
| `O_d.width_m` | continuous | `FOCWIDTH_m` × (h_true / ĥ) + **asymmetric** fitted noise | **yes** |
| `O_d.offset`, `O_d.position` | continuous | expected geometry shifted by (x_t − x̂) + fitted noise | **yes** |
| `O_d.bearing`, `O_d.legs` | continuous / categorical | landmark value + fitted noise / confusion matrix | **yes** |
| `O_d.score` | continuous | score distribution, real vs. false positive (Phase 2 score histograms as the starting point) | **yes** |

DoWhy-GCM nodes are scalar columns, so vectors are split into scalar nodes.
Metric values are in the window's local ENU frame (meters), per core
decision 2.

**Mechanisms are tied by class.** Every road candidate shares one fitted
width/offset/bearing mechanism, and every intersection candidate shares
another. They are fitted once on pooled simulated rows and reused for every
candidate.

### 6.2 What GCM does

DoWhy-GCM holds the graph and fits the mechanisms (`gcm.fit` on the pooled
simulation table), with `gcm.evaluate_causal_model` reporting the fit quality
for V3. The identification likelihood is an **interventional query**:

> P(O_d | do(L_d = k), x̂(t)) = the distribution of features GCM generates when
> the detection is set to be landmark k (with its attributes A(k)), with the
> true state x_t marginalized over the tube error.

The per-detection identity posterior is then

```
P(L_d = k | O_d, x̂) ∝ P(O_d | do(L_d = k), x̂) · P(L_d = k | x̂)
```

Two implementation notes:
- **The posterior needs densities, not only samples.** Every fitted noise
  model is therefore scipy-backed or a KDE, rather than GCM's bare
  `EmpiricalDistribution`.
- **Deterministic nodes are custom `FunctionalCausalModel` subclasses** with
  a no-op `fit`.

`GCMFitter.map_query(evidence)` from the UML returns the **MAP association**
with its probabilities, not a state.

### 6.3 Joint association and P(correct)

Detections are not independent: one landmark cannot explain two detections,
and topology (F7) links them. The joint step:
1. Build the score matrix of log P(L_d = k | O_d, x̂): detections × (candidates
   + one false-positive column each), gated by the tube radius.
2. Enumerate the k-best one-to-one assignments (Murty's algorithm) and add a
   topology-consistency term. For example, two roads meeting at an observed
   disc must map to segments that share a manifest intersection.
3. Normalize over the enumerated hypotheses to get:
   - **the MAP association**;
   - **P(correct) per landmark** (the marginal of its MAP identity);
   - **the joint association probability**.

The second-best hypothesis is kept as well. Phase 4 can localize under it to
bound the effect of a wrong association.

### 6.4 How the Phase 2 noise priors flow in (testing priority 4)

`NoisePriors.kernel(class, "holdout_strict/pooled")` supplies the conjugate
priors:
- the Beta for P(detect), feeding the L_d prior;
- the Gamma for the false-positive rate, feeding P(FP);
- the class-swap Dirichlet, which lets a "road" detection be a mislabeled
  intersection.

Simulation counts at flight GSD update these priors rather than replacing
them. A test asserts the fitted parameters move when the prior file changes.

---

## 7. Localization: from identified landmarks to x(t)

Input: the MAP association, the identified landmarks' **known geometry**
from the pinned manifest, their **image observations** (Stage A, in pixels),
the attitude, and the prior x̂(t) with its tube covariance.

**Correspondences:**
- Each identified road gives N sampled points on the observed centerline in
  pixels. The residual is the distance between the ground ray through each
  pixel and the landmark's known centerline. Each road therefore constrains
  one direction.
- Each identified intersection gives its observed centroid in pixels. The
  residual is the distance to the known junction point, constraining two
  directions.
- Residuals are weighted by the fitted observation noise and by P(correct)
  for that landmark.

**Solver:** weighted nonlinear least squares over (e, n, h) in window ENU,
with x̂(t) as the prior term: Gauss-Newton, a few iterations, starting at
x̂(t).
- Height becomes observable only when the identified landmarks span enough
  of the image for their known separations to fix the scale. Otherwise it
  stays near the prior and the covariance shows that.
- The output is converted to WGS84 at the slice boundary.

**Output** (`PosteriorState` in the UML):
- `x(t)` in WGS84 with its covariance;
- per-landmark P(correct) and the joint association probability;
- the second-hypothesis solution;
- the residuals.

These are the integrity ingredients Phase 4 turns into integrity risk.

v1 associates once per slice, using x̂(t). Re-projecting with the new x(t)
and re-associating (iterating) is a later option, not part of v1.

---

## 8. Where the fitting data comes from

Fitting the identification mechanisms needs the **true** identity of every
detection and the true state, which only simulation provides. The proposed
`csnav.sim` package:

1. **True-track sampler.** Sample flown tracks inside the tube (and
   transition families) with configurable lateral/vertical wander. Each slice
   records both the true state and the x̂(t) the deterministic Predict node
   would produce from the previous slice. The gap between them is what the
   mechanisms learn to tolerate.
2. **Frame renderer.** For each true state:
   - compute the FOV footprint (the existing `Camera` plus the new
     projection);
   - mosaic the DPW level-21 tiles under it, one tile at a time;
   - resample to the camera grid at the true GSD.

   This also provides the "actual" frames for V4.
3. **Vintage discipline (core decision 8).** Mechanisms are fitted on frames
   rendered from **hold-out vintages** over **spatial-test blocks**.
4. **Rows.** Run Mask2Former → Stage A → Stage B with x̂(t) → label each
   detection with its true identity by projecting the manifest through the
   *true* state. Write one row per (detection, true landmark) pair, plus rows
   for missed landmarks and false positives. Stream to Parquet shards, never
   one in-memory list (CLAUDE.md memory rule).

v1 uses the current native-GSD checkpoint as-is. How well it transfers to
flight GSD shows up in the fitted mechanisms (V3, V6), and acting on that is
deferred (§13).

---

## 9. Visualizations

Graph views are Plotly with layered layouts, never lat/lon (CLAUDE.md "what
not to do"). Geographic views are folium. Every view with many slices or
frames takes a bounded selection (`--slices`, `--limit`, one trajectory
window).

### Requested

| # | View | What it shows |
|---|---|---|
| V1 | **Per-slice DAG** | One window's identification DAG (§6.1), with the candidate set collapsed to "road ×K / intersection ×J" (expandable). Nodes are coloured by kind: evidence, deterministic, fitted, latent. Hover shows the mechanism type, the parameter summary and the fit metric. |
| V2 | **Full DAG** | The slice chain across a flight, including the localization step between slices. Slices are collapsed super-nodes; one selected slice expands. Its Markov blanket is highlighted, and the d-separation check result is shown inline. Window switches and transitions are marked. |
| V3 | **Fit mechanisms** | One panel per fitted mechanism: residual histogram with the fitted density; PIT/QQ calibration; residual vs. conditioning variable (GSD band, street class, prediction error). Also P(detect) curves with the Phase 2 prior alongside, the leg-count confusion matrix, the false-positive rate vs. AGL, and a **reliability diagram for P(correct identification)** (predicted vs. observed accuracy on held-out simulated slices). The deterministic Predict node gets predicted vs. true arc length. |
| V4 | **Projected vs. actual FOV** | (a) **Map** (folium): trajectory, tube, window manifest, and footprints at x̂(t), at the localized x(t), and at the true state. Landmarks are coloured identified-correct / identified-wrong / missed / out-of-view, and false positives are projected to ground. (b) **Image panel**: the rendered true frame with the segmentation mask, plus manifest roads projected through x̂(t) and through the localized x(t). A slice slider steps through a run. |

### Proposed additions

| # | View | Why it's worth it |
|---|---|---|
| V5 | **Feature-extraction QA gallery** | Per frame: image, mask, pruned skeleton, centerlines, width ticks, junction nodes with leg bearings, measured width vs. `FOCWIDTH`. Bounded sample. |
| V6 | **Width calibration** | Measured width vs. `FOCWIDTH`, faceted by GSD band, street class, vintage and prediction height error. It decides the F2 statistic. Run first on GT labels (should be ~exact), then on predictions. |
| V7 | **Per-slice localization cost surface** | The least-squares cost over (e, n) at the solved height, with x̂(t), x(t) and the truth marked. Shows the along-road valley (aperture problem) and how an identified intersection closes it. |
| V8 | **Filter-run dashboard** | Time series per slice: x̂(t) and x(t) error (along-track, cross-track, height), covariance, NEES consistency, identified / correct / wrong / missed / false-positive counts, joint association probability, active window and trajectory, tube containment. |
| V9 | **Slice-decoupling check** | Perturb slice *t+5*'s inputs and plot slice *t*'s output before and after: it should be identical. |
| V10 | **Pre-flight observability map** | From the manifest alone: along each trajectory, the expected number of visible roads and intersections and how well the horizontal position is constrained (a GDOP-like number) per window and AGL. Shows where along-track position will be unobservable. |
| V11 | **Identification view** | Per slice: the detection × candidate likelihood matrix (with the false-positive column), the chosen association, the runner-up hypothesis, and P(correct) per landmark. Traces a bad estimate back to a wrong identification. |

---

## 10. Code layout, config and DVC

```
src/csnav/
├── geometry/
│   └── camera.py              # + Camera.pixel_to_ground / ground_to_pixel / gsd_at (ENU m <-> image px)
├── segmentation/
│   └── features.py            # Stage A: PanopticResult -> FrameObservation (image frame only)
├── sim/
│   ├── tracks.py              # true-track sampler; records true state and x̂(t) per slice
│   └── frames.py              # footprint -> streamed tile mosaic -> camera-grid frame
├── scene_graph/
│   ├── metric.py              # Stage B: FrameObservation + x̂(t) -> MetricObservation
│   ├── expected.py            # candidate landmark + x̂(t) -> expected features
│   └── slice_builder.py       # SliceBuilder (UML): predict -> lookup -> features
├── causal_model/
│   ├── slice_dag_spec.py      # SliceDAGSpec.to_networkx(): identification DAG
│   ├── mechanisms.py          # deterministic FCMs; class-tied noise models with densities
│   ├── fit_gcm.py             # GCMFitter.fit / map_query: identity posteriors
│   ├── association.py         # k-best joint association + topology term -> P(correct)
│   └── filter_loop.py         # FilterLoop.run: predict -> features -> identify -> localize, chained
├── localization/
│   └── solver.py              # weighted Gauss-Newton over (e, n, h) with the x̂(t) prior -> PosteriorState
└── viz/
    ├── causal_view.py         # V1, V2, V3, V9 (Plotly)
    ├── fov_view.py            # V4, V7, V10, V11
    └── feature_view.py        # V5, V6, V8
```

- **Dependencies**: a new `causal` extra holding `dowhy` (version pinned after
  checking its numpy/scipy constraints against `ml`), `scikit-image`, `scipy`
  and `pyarrow`.
- **Config**: a `causal_model:` block in `params.yaml`. It holds the
  simulation seed and track count, the wander scales, the association gate,
  the k-best count, the width statistic, the GSD bands, and the fitting
  vintages and splits. Camera pixel dimensions (placeholder) and a vertical
  containment value go in the scenario's `conops` block next to the tube
  radius.
- **DVC stages**, each with an explicit file-level `deps:` list:
  1. `calibrate_features` (V5, V6);
  2. `simulate_flights`;
  3. `extract_slice_features`;
  4. `fit_slice_scm`;
  5. `run_filter`;
  6. `visualize_causal`.

---

## 11. Tests

Ordered by CLAUDE.md's testing priorities:

1. **Projection round-trips**: `ground_to_pixel(pixel_to_ground(p)) == p`;
   nadir GSD equals `2·h·tan(HFOV/2)/N_px`; ENU ↔ WGS84 at the slice boundary.
2. **Stage A on synthetic masks**: a straight ribbon recovers centerline,
   bearing and width to within 1 px. + and T junctions recover leg counts and
   bearings. A border cut is flagged. A one-sided occlusion narrows the
   median but not p75.
3. **Stage A on Phase 2 GT labels**: the measured width matches
   `SegmentInfo.width_m`. Uses a single-pass generator with the "raises if
   consumed twice" fixture (priority 5).
4. **Stage B**: a height error of +10 % in x̂(t) scales the measured widths by
   +10 %. A horizontal error shifts the offsets by exactly that vector.
5. **Identification**:
   - On a synthetic frame with distinct candidates, the true landmark has the
     highest posterior.
   - Two parallel roads of equal width and bearing split the probability
     between them, and adding the junction topology resolves it.
   - A detection outside every gate goes to the false-positive column.
6. **Localization**:
   - Exact correspondences recover the true state.
   - With one road, the covariance is large along it and small across it.
   - Adding an intersection collapses both.
7. **Slice decoupling** (priority 3): changing slice *t+5* leaves slice *t*
   bit-identical; `nx` d-separation holds on the full chain given the
   blanket.
8. **Priors flow in** (priority 4): changing `noise_priors.json` changes the
   fitted detection and false-positive mechanisms.

---

## 12. Implementation order

1. **Config, dependencies and docs**: the camera pixel placeholder, vertical
   containment, the `causal_model:` params, the `causal` extra, and the
   `INTEGRATION_PLAN.md` §3.1/§3.4/§3.5 wording update to this flow.
2. **Camera projection** with round-trip tests.
3. **Stage A extraction** (F1-F6): synthetic tests, then the GT-label closed
   loop, then **V5 and V6** on native tiles.
4. **Simulation**: track sampler and frame renderer, using a **dev scenario
   sized to the current imagery AOI** so frames have imagery under them.
5. **Stage B and expected features.**
6. **SliceDAGSpec, mechanisms, GCM fit, joint association**, with **V1, V3
   and V11**.
7. **Localization solver**, with **V7**.
8. **Filter loop**, with **V2, V4, V8 and V9** and the decoupling test.
9. **V10** (manifest-only, so it can move earlier), plus
   `docs/phase3_slice_scm.md` as the reference doc and the UML update.

Tier-3 features are added only where V6, V8 or V11 show a gap they would
close.

---

## 13. Deferred: separate plans

These were found while planning. Each gets its own plan later. None of them
blocks getting the components working.

- **Datum mismatch in AGL.** Waypoint heights are ellipsoidal, and
  `coverage.agl_from_elevation` subtracts 3DEP's NAVD88 elevation directly.
  That ignores the geoid (about -32 m in San Jose, to be verified), so AGL
  comes out ~32 m too low. Under the corrected flow this biases the GSD that
  x̂(t) supplies, by ~10 % at 1000 ft, and so every metric feature. The
  identification mechanisms partly absorb it as noise until it is fixed.
- **Imagery AOI vs. scenario coverage.** The ~0.9 × 0.8 km imagery AOI covers
  only the start of `san_jose_downtown.yaml`. v1 uses a dev scenario inside
  the AOI; a wider fetch is its own plan.
- **Camera sensor selection.** v1 uses the 4096 × 3072 placeholder.
- **Segmentation domain gap and sensitivity studies**: GSD-augmented
  fine-tuning, altitude-band priors, tube-radius / altitude / sensor sweeps.
  All deferred until the pipeline runs end to end.
- **`FROMINTERID`/`TOINTERID` join** to the CSJ Street Intersections layer,
  for authoritative topology in F5/F7. v1 uses the manifest's geometry-derived
  intersections.
