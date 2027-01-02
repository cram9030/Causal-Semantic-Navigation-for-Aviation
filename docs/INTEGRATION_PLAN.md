# Causal Semantic Navigation for Aviation — Integration Plan & Architecture (v4)

**Stack:** San Jose DPW cached imagery · San Jose Streets (CSJ) + LIDAR elevation · Mask2Former · DoWhy-GCM
**AOI:** City of San José, CA (pilot case study; NAIP/OSMnx retained as the generalization path beyond San Jose)
**Coordinate system:** WGS84 (EPSG:4326) for all storage/interop; local ENU tangent-plane frame for metric geometry (see §2)

**Status (2027-01-01)**

| Phase | Status |
|---|---|
| 0 Data plumbing | Done |
| 1 Trajectories and manifests | Done |
| 2 Segmentation baseline | Done at native tile scale. Altitude/GSD strata and historic streets are open (§8) |
| 3 Slice-local SCM | **In progress.** Done: camera projection, simulation, N1 Predict, N2 Possible roads, N3 Features (both stages) and the expected candidate features; the N4/N5 solver with hidden occlusion; the filter loop; named noise sets, `expert` (hand-set) and `measured`; a smoke test over 72 simulated slices on the trained network's masks (`docs/phase3_n4_design.md` §6.1). **The N4 solver is not a structural causal model:** it does not use the graph, and has no interventions or counterfactuals. A causal model built from a graph file now solves real slices, through ChiRho and bnlearn, and matches a brute-force sum. Next: stage B of its go/no-go check (`docs/phase3_scm_plan.md` §5), then N5 as a factor graph. Not started: mechanism fits and the integrity flag |
| 4 Integrity metric and SLAM baseline | Not started |
| 5 Failure-mode injection | Not started |

`docs/phase3_feature_extraction_plan.md` holds the Phase 3 detail: node
mathematics, extraction algorithm, test list and step-by-step status. This
document holds the module boundaries and class structure (§6, §7), and the two
must agree.

---

## 1. Data sources (San Jose pilot)

| Source | What it provides | Format / access | Role |
|---|---|---|---|
| `DPW_ImageryCached2025` | High-res aerial imagery (~1.9 cm/px at native zoom) | ArcGIS cached tile service (WMTS-compatible), EPSG:3857 native | Ground-truth imagery for Mask2Former training + runtime observation frames |
| CSJ `Streets` | Road centerlines with width/lane attributes, refreshed weekly | ArcGIS Hub dataset (FeatureServer / GeoJSON export) | Replaces OSMnx as the road-network prior; also the source for buffer widths in label rasterization |
| USGS 3DEP `3DEPElevation` | Ground elevation (national seamless DEM mosaic) | Live ArcGIS ImageServer, `elevation.nationalmap.gov` — **not** San Jose's own data; San Jose's "Imagery & Elevation" LIDAR product (Valley Water) turned out to be contour lines, not a raster DEM, on inspection of a real download — see `docs/phase0_csj_streets_lidar.md` | Altitude correction — converts GPS-derived height to AGL, and supports FOV occlusion modeling (buildings/terrain blocking a road from view at low altitude) |

**Reprojection note:** the imagery service is EPSG:3857 (Web Mercator), a direct, datum-free projection of WGS84 — no datum transform needed. Tiles are stored as served and reprojected when read (`data/imagery.py`). Streets exports typically support requesting output directly in EPSG:4326 via ArcGIS FeatureServer. The USGS 3DEP ImageServer also reprojects server-side (`bboxSR`/`imageSR`/`sr` = 4326), so no client-side warp is needed for elevation either.

---

## 2. Coordinate frame strategy

- **Storage / interop / SCM node values:** WGS84 (EPSG:4326) throughout — imagery georeference, street geometry, trajectory waypoints, and the aircraft state estimate `x_t = (lat_t, lon_t, height_t)`.
- **Metric geometry operations:** degrees of latitude/longitude are not uniform distances, so RNP tube radii, street buffer widths, and FOV-to-ground-distance projections are computed in a **local East-North-Up (ENU) tangent-plane frame**, anchored at `x_0` (or recomputed per trajectory window for long flights to limit projection distortion). Results are converted back to WGS84 before being stored or passed to the SCM.
- **Height reference:** GPS-derived height is typically ellipsoidal or MSL; LIDAR-derived ground elevation at `(lat, lon)` is needed to compute true AGL, which matters both for the 200–4000 ft AGL operating envelope and for FOV occlusion modeling (a road can be visually blocked by terrain or buildings depending on AGL, not just distance). 3DEP publishes orthometric NAVD88 heights, about 33 m above their ellipsoidal value here, so `csnav.geometry.vertical` converts them to WGS84 ellipsoidal heights (GEOID18) before any AGL is computed. Nothing downstream accepts a raw NAVD88 value.

---

## 3. Causal model reformulation — state estimation, not labeling

### 3.1 What the MAP query actually estimates

The DAG's inference target is the aircraft's current state, `x_t = (lat_t, lon_t, height_t)`. Detected roads and intersections are **evidence nodes** in the causal graph — they inform the estimate of `x_t` through a measurement/likelihood relationship, the same conceptual role landmarks play in classical landmark-based SLAM. The SCM's job is to model *how* image evidence constrains `x_t`, and to produce both the MAP estimate and an integrity-risk figure describing how confidently that estimate can be trusted.

**Why a causal model.** To allocate the protection level, and any loss of integrity, to causes: which feature or system is growing, and how
fast. The causal model gives the uncertainty of each landmark (existence, ID, location); the factor graph propagates it into the
position's uncertainty and the protection level; an alert is raised above the alert limit. Design: `docs/phase3_scm_plan.md` §4.1.

### 3.2 Trajectory structure as a prior

- `T = {t_1, ..., t_n}` — a known set of candidate trajectories, each a sequence of 4D waypoints `(lat, lon, height, time)`.
- `t_p ∈ T` — the primary/planned trajectory.
- `x_0` — the known starting state.
- **Containment model:** the aircraft is assumed to remain within an RNP-style tube around whichever trajectory it is currently flying (or within a transition corridor between two trajectories, including a return path to `x_0`) at least 95% of the time. This bounds the reachable state space at every point in the flight, before the flight begins.
- **Tube radius:** set prior to flight and, in the initial implementation, constant along a given trajectory — but the actual value is deliberately left open, to be explored as a function of CONOPS, altitude, and similar factors rather than fixed at this stage. Architecturally it's treated as a configurable parameter passed into the manifest builder and containment check, independent of landmark geometry — nearby roads/intersections don't influence its size, and it isn't recomputed from what the manifest happens to contain. This also means later sweeps across candidate radii (or variable/segment-dependent radii) are a matter of re-running the manifest builder with a different input, not a redesign.

Because `T` is known a priori, the tube geometry lets you compute, **before flight**, which parts of the network the aircraft could possibly be in at any given time — which is the basis for precomputing the DAG structure rather than building it live.

### 3.3 Precomputed landmark manifests

For each trajectory `t_i` (and each transition corridor between trajectories), discretize into time/space windows. For each window:
1. Compute the tube's maximal spatial envelope (in the local ENU frame, converted to WGS84 for storage).
2. Query the CSJ Streets layer against that envelope to build a **candidate landmark manifest**: the roads/intersections that could possibly be visible from any state within the tube at that window, with their expected geometry as a function of candidate `x_t`.

This manifest is computed once, offline, per trajectory/window — not queried live against the full city on every frame. It becomes the static "Possible roads" input for every slice that falls in that window.

**Pinning:** the manifest is fixed for the flight-planning cycle it was built for. CSJ Streets' weekly refresh does not trigger a mid-cycle rebuild — a new manifest is only generated when `T` itself is replanned.

### 3.4 Chain-structured DAG (per-timestep slice)

Each time slice is a small causal subgraph of five nodes:

```
x(t-1), P, I --> N1 Predict --> N2 Possible roads --> N4 Match --> N5 Posterior x(t), P, I --> slice t+1
                     |                                   ^              ^
                     +---------> N3 Features ------------+--------------+
                                 (camera image)
```

N1's prediction and N2's known geometry also feed N4 and N5 directly. The full
edge list is in §1 of the Phase 3 plan.

- **N1 Predict x(t):** a deterministic mechanism, not a fitted/statistical one. Simple kinematics: `x(t-1)` plus the planned velocity times the elapsed time. The active trajectory (primary, or the transition path during a transition) supplies the velocity through the arc length, which also picks the manifest window. The purpose is to let the direction we should be flying inform where the FoV is projected. Any point inside the tube is a valid state, so an offset from the route is kept and the prediction moves parallel to the route. This yields a single candidate point; the (constant) tube radius supplies the uncertainty band around it. More expressive kinematics (turn-rate limits, acceleration bounds) can replace this function later without changing the slice's DAG structure.
- **N2 Possible roads:** deterministic lookup — intersect the predicted FOV, widened by the tube radius, with the precomputed manifest for the current trajectory window. No live spatial query.
- **N3 Features:** Mask2Former segments the frame, then a deterministic extraction measures each road (centerline, width, length) and intersection (position, legs). It runs in two stages: A in image pixels, with no state involved, and B in metres through the predicted state.
- **N4 Match:** the fitted mechanisms. They score which manifest landmark each detection is, and return the best joint association hypotheses with their probabilities. N4 says *which* landmarks were seen, not where the aircraft is.
- **N5 Posterior x(t):** solves for the state under each hypothesis and returns the MAP state `x_t` with covariance `P_t`, plus a binary integrity flag `I_t` with the probability of correct association and the protection level behind it. Phase 4 derives the continuous integrity risk from these.

**Why this is tractable:** conditioning on the boundary nodes `x(t-1)` and `x(t+1)` d-separates each slice's internal nodes from every other slice's. This is a Markov blanket in the standard sense — the same locality property that makes a Kalman/particle filter cheap to run online rather than re-solving the full joint distribution over the whole flight history at every step. Practically, this means: **determine which trajectory window the aircraft is in (from the previous posterior + flight-plan mode), pull that window's precomputed manifest, run one slice-local update.** No global re-solve.

### 3.5 DoWhy-GCM integration note

DoWhy-GCM is built to fit mechanisms on a static graph and answer interventional, counterfactual and similar queries against it — it isn't natively a recursive filter. The fit here is: **fit the within-slice mechanisms once**, then **write the slice-to-slice chaining as a surrounding loop** that feeds each posterior `(x_t, P_t, I_t)` in as the next slice's evidence.

Within the slice, only N4 is fitted. GCM answers the identity query "how likely is this detection if it is landmark k", `do(κ_d = k)` (κ_d: detection d's identity; symbols in the Phase 3 plan §6.1). N1, N2 and N5 are deterministic mechanisms in the same graph, and N5 is where the MAP query of §3.1 is answered, by least squares under each association hypothesis. The loop is custom code; GCM never holds the whole flight.

---

## 4. Updated pipeline architecture

```
San Jose imagery ----+
                      +--> Ground truth builder --> Mask2Former --> Noise priors
CSJ Streets ----------+       (panoptic labels,          |               |
                                street widths)           |               |
                                                         v               v
3DEP elevation --> ellipsoidal ground --> Per-slice scene graph --> Slice SCM
                                          (N1 predict ->            (N4 match ->
Trajectory-window manifests ------------>  N2 possible roads,        N5 posterior)
                                           N3 features)                  |
                                              ^                          v
                                              |            x_t, P_t, I_t, P_CA, PL_t
                                              +---- filter loop --------+|
                                                                         v
                                                          Integrity risk (Phase 4)
```

Simulation (`csnav.sim`) supplies what real imagery cannot: the true state and
the true identity of each detection, which N4's fit needs. It stands beside this
pipeline and is never part of the runtime path.

Offline / precompute (runs once per trajectory set `T`, before flight):
```
T (trajectories) + RNP tube model + CSJ Streets --> Trajectory-window landmark manifests
```

These manifests are consumed both by the ground-truth builder (to scope which imagery tiles/streets need labels) and by the runtime "Possible roads" node (as a lookup, not a live query).

---

## 5. Phased plan

**Phase 0 — Data plumbing (San Jose-specific)** *(done)*
- Build the ArcGIS tile client for `DPW_ImageryCached2025` (WMTS or `/export`/`/tile` endpoints) with EPSG:3857→4326 reprojection
- Pull CSJ `Streets` via FeatureServer export in EPSG:4326; pull LIDAR elevation product for the AOI
- Stand up the local ENU tangent-plane utilities (WGS84 ↔ local metric conversion) used by every downstream geometry step

**Phase 1 — Trajectory set + precomputed manifests** *(done)*
- Define `T`, `t_p`, `x_0`, and the RNP-style tube model
- Implement the offline manifest builder: trajectory windows → tube envelope → CSJ Streets query → per-window landmark manifest

**Phase 2 — Segmentation baseline** *(done at native tile scale)*
- Rasterize ground-truth panoptic labels using CSJ street geometry/widths over San Jose imagery tiles
- Fine-tune Mask2Former; build the confusion matrix → exogenous noise priors
  (implemented as `csnav.segmentation` - see the Phase 2 segmentation
  implementation note in §6 and `docs/phase2_segmentation.md`. Trained across
  imagery vintages with **whole vintages held out** (2026 + 2016) and a spatial
  block split; priors are fitted on hold-out-vintage x spatial-test tiles.)

**Phase 3 — Slice-local SCM** *(in progress)*
- *Done:* camera projection, N1 Predict, N3 Stage A (image-frame features) with its calibration against CSJ geometry, simulated tracks and camera frames, N3 Stage B (metric features through the predicted state), the expected candidate features, and the N2 lookup with the tube-dilated footprint (`SliceBuilder`); a tool for hand-labeling how often roads are occluded (`csnav.occlusion_labels`, `docs/occlusion_labeling.md`); the noise measured on those windows; N4 with hidden occlusion and streets; a one-slice stand-in for N5; the filter loop that chains slices via `x(t-1) → x(t)`; the slice inspector; the trained network's masks over a simulated flight
- *Next:* a go/no-go check of ChiRho and bnlearn, then an N4 solver that is a structural causal model (`docs/phase3_scm_plan.md`)
- *Then:* N5 as a factor graph over the chain of slices, then why height is hardly corrected, and integrity
- *Then:* the DoWhy-GCM fits of N4's mechanisms, once the network is trained on more ground (`docs/phase3_n4_design.md` §4.4)

**Phase 4 — Integrity metric + SLAM baseline comparison** *(not started)*
- Allocate the protection level to causes, per slice and over time (`docs/phase3_scm_plan.md` §4.1)
- Derive a continuous integrity risk from N5's association probability, protection level and residuals at each slice
- Run the modified-SLAM baseline in parallel; compare Integrity Risk / Time-to-Alert / Availability

**Phase 5 — Failure-mode injection** *(not started)*
- Inject synthetic noise/obfuscation into imagery per your original methodology; evaluate both approaches under degraded conditions

---

## 6. Repo/module structure (updated)

Everything is one installable package, `src/csnav/`, driven by thin `scripts/`
entry points and `dvc.yaml` stages. Modules marked *planned* do not exist yet;
their names and roles are fixed here so later steps fill in this structure
rather than add to it.

```
src/csnav/
├── data/
│   ├── arcgis/                # San Jose tile, streets and intersection clients (-> EPSG:4326)
│   ├── imagery.py             # the one reader of imagery pixels: native JPEG/PNG (reprojected on read) or GeoTIFF
│   ├── lidar.py               # 3DEP client; DemRaster reads the archived NAVD88 DEM
│   ├── street_topology.py     # junctions, disc radius, legs; StreetRules (owner, see §7.0)
│   └── ground_truth/          # street geometry + widths -> panoptic labels, one set per streets and level
├── geometry/
│   ├── local_frame.py         # WGS84 <-> local ENU, used by every metric operation
│   ├── tile_grid.py           # an imagery tile's pixel grid, from its address
│   ├── shapes.py              # the same conversion for whole geometries
│   ├── discs.py               # how much of a disc other discs cover
│   ├── camera.py, fov.py      # camera model: pixel <-> ground, GSD, footprint
│   ├── vertical.py            # NAVD88 -> WGS84 ellipsoidal heights
│   ├── raster.py              # WGS84 raster pixels -> lon/lat and ENU, ground pixel size
│   ├── polyline.py            # perpendicular foot, offset, normal, bearing of a centerline (ENU)
│   ├── centerline_match.py    # a detected centerline laid on a mapped one: its error, the rows under it
│   ├── frame_change.py        # horizontal rotation between two ENU frames
│   └── angles.py              # bearing arithmetic
├── trajectory/                # T, t_p, x_0, tube, transitions, scenario config, offline manifests
├── segmentation/
│   ├── splits, dataset, model, train, evaluate, metrics, confusion_matrix, noise_priors
│   ├── features.py            # N3 Stage A: panoptic mask -> FrameObservation (pixels)
│   ├── windows.py             # held-out blocks stitched to camera scale, for calibration
│   ├── window_prediction.py   # the segmenter's masks over a window, and their file
│   ├── reference.py           # true features from CSJ geometry: the yardstick
│   ├── feature_errors.py      # Stage A on true and predicted masks, against the reference
│   └── feature_calibration.py # width records and summary
├── occlusion_labels/          # hand-labeled road occlusion: evaluation data only (docs/occlusion_labeling.md)
│   ├── config.py              # settings, width classes, states
│   ├── rows.py                # the CSJ rows and junctions a window shows, outlines, covered share
│   ├── statistics.py          # rates per group, stopping rule, forecast (numbers only)
│   ├── storage.py             # one JSON file per window and vintage, replaced atomically
│   ├── sampler.py             # which windows count, which comes next
│   ├── tiles.py               # a window's imagery: reused, or fetched into the tool's own directory
│   ├── project.py             # the above, set up from params.yaml; what changed under a label
│   ├── summary.py             # rates per vintage and pooled, precision, agreement (stage summarize_occlusion)
│   └── server.py              # the labeling page's local JSON API (page: viz/occlusion_labeler.py)
├── sim/                       # offline only
│   ├── setup.py               # the simulation's scenario and ground, from params.yaml
│   ├── tracks.py, track_io.py # true tracks with N1's prediction per slice, and their Parquet file
│   ├── streets.py             # a synthetic street grid for tests
│   ├── frames.py              # a camera frame: true label and imagery
│   ├── segmenters.py          # where a frame's masks come from: the network's files, or the true label
│   ├── flight_prediction.py   # the network over the ground a flight sees, each piece once
│   ├── flight_masks.py        # its masks per frame and their files; which slices are selected
│   ├── rendering.py           # one stored slice as the camera saw it, segmented
│   ├── slice_inputs.py        # what the slice scripts share: settings, streets, manifests, masks
│   ├── slice_scoring.py       # solved slices against the truth
│   └── toy_slice.py           # a small made-up slice, for tests and scripts/toy_causal_models.py
├── scene_graph/
│   ├── predict.py             # N1
│   ├── slice_pose.py          # x̂_t's camera geometry in the slice frame (anchored below x̂_t)
│   ├── metric.py              # N3 Stage B: FrameObservation + x̂_t -> MetricObservation
│   ├── expected.py            # candidate + x̂_t -> expected features
│   └── slice_builder.py       # runs N1 -> N2 -> N3 for one slice
├── causal_model/
│   ├── config.py              # SolverConfig (joint or two_stage, occlusion handling), Mechanisms, noise sets
│   ├── association.py         # N4: solve_slice, the slice's CSJ IDs and hidden states
│   ├── slice_problem.py       # one slice's evidence arranged for it: rows that look like one road, fits, factors
│   ├── hypothesis_search.py   # which sets of CSJ IDs are worth scoring (beam search)
│   ├── hypothesis_score.py    # the model's probability of one set, hidden states summed out
│   ├── solution.py            # the answer: Hypothesis, RowOcclusion, SliceSolution
│   ├── streets.py             # hidden states of streets and their rows, within a slice and between slices
│   ├── solvers.py             # SliceSolver: one interface over the solver above and the causal ones
│   ├── scm/                   # the slice as a structural causal model
│   │   ├── model.py           # GraphSpec (a graph file), CausalModel (nodes, parents, tables), build
│   │   ├── slice_model.py     # a slice's evidence -> its CausalModel
│   │   └── engines.py         # queries, do(...) and counterfactuals, by ChiRho or bnlearn
│   ├── localization.py        # N5 stand-in: a one-slice Kalman update (factor graph planned, §8)
│   ├── slice_dag_spec.py      # SLICE_DAG: the slice's causal diagram, the source of every drawing of it
│   ├── trace.py               # one solved slice written onto SLICE_DAG
│   ├── tables.py              # a noise set as conditional probability tables, for the inspector
│   ├── fit_gcm.py             # planned: DoWhy-GCM fits of Mechanisms
│   ├── noise_fit.py           # measure_noise's tables -> the `measured` noise set (stage fit_noise)
│   └── filter_loop.py         # chains slices: each starts from the previous one's answer
├── viz/                       # folium maps, Plotly figures, reports
│   ├── map_view.py, style.py  # the basemap and colors every page shares
│   ├── feature_map.py, feature_view.py  # V5 and V6: Stage A against the street map
│   ├── slice_view.py          # V4: N2 and N3 per simulated slice
│   ├── slice_inspector.py     # error distributions and each slice's filled-in diagram (page in static/)
│   ├── graph_preview.py       # the causal graph files side by side (scripts/preview_graphs.py)
│   ├── window_imagery.py      # images as JPEG, class tints, a basemap that zooms to window imagery
│   ├── occlusion_labeler.py   # the occlusion labeling page
│   └── occlusion_layer.py     # finished labels as a layer of the V5 feature map
├── baseline_slam/             # planned (Phase 4)
└── eval/                      # planned (Phase 4)
```

**Dependency rules.** New modules follow these; §7 shows the result.
`tests/test_architecture.py` checks rules 1-3 on every import.

1. Dependencies point one way: `geometry` <- `data` / `trajectory` <-
   `segmentation` <- `scene_graph` <- `causal_model` <- `eval`. `viz` and
   `scripts` sit on top, and nothing below imports them.
2. `occlusion_labels` sits above `segmentation`, which therefore cannot import it: hand labels never
   reach training. It, `sim`, `segmentation.reference` and `segmentation.feature_errors` know the
   truth. The runtime path (`scene_graph`, `causal_model`) never imports them.
   `sim` may import the runtime path, so it sits above `causal_model`: simulated predictions come from the real
   N1, not a copy of it.
3. The runtime path reads roads only from a pinned `LandmarkManifest`, never
   from `CSJStreetsClient` or a street file.
4. Coordinate-frame conversions live in `geometry`. Pixel, ENU and WGS84
   quantities have separate types or unit suffixes (`_px`, `_m`, `_enu`).

**Implementation note (Phase 0):** the imagery and CSJ Streets clients are
San Jose-specific ArcGIS Server clients that share one set of
REST-catalog/model/projection utilities, so in `src/csnav/` they live
together as one installable package rather than split under a separate
`data/acquisition/` tree. The ground-elevation client sits alongside that
package rather than inside it: it turned out San Jose's own "Imagery &
Elevation" LIDAR product (Valley Water) is contour lines, not a raster DEM
(confirmed against a real download — see `docs/phase0_csj_streets_lidar.md`),
so ground elevation is instead sourced from USGS 3DEP's national elevation
ImageServer — a different provider entirely, with nothing to discover (a
fixed, documented federal endpoint) and no `geo.sanjoseca.gov` catalog to
share:

```
src/csnav/data/
├── arcgis/
│   ├── models.py        # ServiceRef, TileInfo, LevelOfDetail, Extent, ServiceMetadata, OUTPUT_WKID
│   ├── projections.py   # EPSG:4326 <-> EPSG:3857 helpers (pyproj)
│   ├── catalog.py       # ArcGISCatalog: recursive service discovery (+ find_layer() for
│   │                     # datasets published as a sublayer of a shared, generically-named
│   │                     # service, e.g. CSJ Streets) - no hardcoded service names
│   ├── tiles.py         # ArcGIS tileInfo-based tile bounds / row-col-for-extent math
│   ├── client.py         # ArcGISTileClient: imagery via WMTS / /tile / /export
│   ├── reproject.py       # warp imagery tiles from EPSG:3857 to EPSG:4326 (rasterio), called when a tile is read
│   ├── query.py            # ArcGISFeatureLayerClient + paginated /query mechanics shared by
│   │                       # every CSJ feature-layer client below (not San Jose-specific itself -
│   │                       # the HTTP/pagination/bbox/error-handling shape is standard ArcGIS
│   │                       # Server behavior; what's dataset-specific stays on each subclass)
│   ├── streets.py          # CSJStreetsClient(ArcGISFeatureLayerClient): Streets layer, GeoJSON in EPSG:4326
│   └── intersections.py    # CSJIntersectionsClient(ArcGISFeatureLayerClient): Street Intersections
│                           # point layer (name/leg-count/traffic-control metadata only)
└── lidar.py                  # LidarElevationClient: live queries against USGS 3DEP's ImageServer
                                # (read_window/identify), EPSG:4326 - no local cache, no discovery
```

See `docs/phase0_arcgis_tile_client.md` and `docs/phase0_csj_streets_lidar.md`
for the rationale behind this layout, the discovery-over-hardcoding approach
the ArcGIS clients take, and why the LIDAR client doesn't. `query.py`'s
`ArcGISFeatureLayerClient` base (constructor, `get_metadata()`, paginated
`/query` fetch) was extracted later, once `intersections.py` made the
duplication between two feature-layer clients concrete - see
`docs/phase2_ground_truth_rasterization.md`'s "CSJ's `Street Intersections`
layer: metadata enrichment, not a footprint" section.

**Implementation note (Phase 1):** the trajectory set, tube model, and offline
manifest builder land under `src/csnav/` for the same reason, alongside a
visualization package and a `configs/scenarios/` tree holding the versioned
`T` / `t_p` / `x_0` / CONOPS definitions (tube radius among them, so radius
sweeps are a config change rather than a code change - see §8):

```
src/csnav/
├── trajectory/
│   ├── waypoints.py         # Waypoint (4D, WGS84), TrajectoryRole
│   ├── trajectory.py        # Trajectory, TrajectorySet, TransitionRule, TrajectoryWindow
│   ├── transition.py        # TransitionModel: generates the family a rule admits (see below)
│   ├── tube.py              # TubeModel: lateral containment + corridor/envelope geometry
│   ├── coverage.py          # visible footprint (tube + camera reach), TileRef, AGL providers
│   ├── manifest.py          # LandmarkManifest, ManifestBundle, JSON pinning
│   ├── manifest_builder.py  # the offline builder (§3.3), and StaticStreetsSource
│   └── config.py            # Scenario / ConopsConfig, versioned YAML loading
├── geometry/
│   ├── fov.py               # FieldOfView -> ground footprint extents
│   ├── camera.py            # SensorPose, AttitudeMargin, Camera -> ground reach
│   ├── discs.py             # how much of a disc other discs cover
│   └── shapes.py            # WGS84 <-> ENU conversion for whole shapely geometries
└── viz/
    ├── graph_view.py        # Plotly: the transition graph, permitted routes, profiles
    └── map_view.py          # folium: corridors, transition families, tiles, manifests
```

**Refinement to §3.2 (Phase 1):** transition corridors are *generated*, not
authored. A transition is not known before flight - it may initiate at any arc
length along the route being flown, not only at a waypoint - so a scenario
declares a `TransitionRule` (which hand-offs are permitted, and optionally the
arc-length window in which one may begin) and `TransitionModel` generates the
family of paths that rule admits: initiation anywhere in the window, arrival at
the first target waypoint ahead of where the initiation point projects onto the
target's ground track, and a cubic Hermite spline between them matching both
routes' headings. The Hermite is a placeholder for a dynamics model. The
*family*, not any single path, is the object of interest: initiation is
continuous, so the region the family sweeps is the set of positions the
aircraft may legitimately occupy while transitioning.

Two consequences worth recording. A **return to `x_0`** is an ordinary
candidate trajectory whose last waypoint is `x_0` (one per outbound route),
reached by the same machinery - not a special kind of edge. And **composite
routes need no declaration**: "fly `t_p`, divert to an alternate, then take
that alternate's return" is a path through the transition graph, enumerated by
`TrajectorySet.route_paths()`.

**Refinement to §3.3/§3.4 (Phase 1):** the sensor is a `Camera` - a field of
view plus a `SensorPose` (mounting relative to the body frame; nadir for the
first prototype) plus an `AttitudeMargin` bounding how far off level the
aircraft may be, with a larger allowance near waypoints where the turns are.
Manifest and tile footprints are sized from the camera's worst-case ground
reach across a window rather than from the cone angle alone. The margin
defaults to zero, so the first proof of concept behaves as if the aircraft were
level.

See `docs/phase1_trajectory_manifests.md`.

**Implementation note (Phase 2, ground truth only):** the rasterizer lands
under `src/csnav/` too, as `csnav.data.ground_truth`, for the same reason as
Phases 0/1 - one installable package rather than a split `data/ground_truth/`
tree:

```
src/csnav/data/ground_truth/
├── labels.py       # PanopticClass, SegmentInfo, PanopticLabel (2-band GeoTIFF + JSON sidecar)
├── rasterize.py    # GroundTruthBuilder.rasterize(streets, tile, width, height, transform)
└── checks.py       # automated shape/instance-consistency checks over a label set

src/csnav/viz/
├── ground_truth_view.py     # folium review map (vectorized straight back out of the label rasters)
└── ground_truth_gallery.py  # static paged HTML QA gallery for per-tile review (DVC stage renders a bounded sample)
```

`GroundTruthBuilder.rasterize()` (§7's UML) is a pure function of geometry,
not a live-fetching step: it takes the target pixel grid
(`width`/`height`/`transform`) as explicit arguments, computed by the caller
with `csnav.geometry.tile_grid` from the tile's address, and `streets` as an
in-memory `StreetSegment` list from an archived GeoJSON pull - the same "pin
to an archived snapshot, don't re-query the weekly-refreshed live layer"
reasoning `csnav.trajectory.manifest_builder.StaticStreetsSource` already
applies. This keeps rasterization easily testable (a synthetic transform and
segment list, no network or raster file needed). Imagery is reprojected onto
the same grid, so labels align with it pixel for pixel without reading it, and
one label set serves every imagery vintage with the same street snapshot and
tile level (`ground_truth.label_sets` in `params.yaml`).
Tiles to rasterize are those touching the AOI at the set's level (the
default - what Mask2Former training needs), or one pinned `ManifestBundle`'s
tiles (`--manifest`, for a narrower regional-sensitivity check). See
`docs/phase2_ground_truth_rasterization.md` for the rest, including the
open question on pairing a historic imagery vintage with a matching
historic street-network snapshot.

**Implementation note (Phase 2, segmentation):** Mask2Former fine-tuning,
evaluation and the confusion-matrix -> noise-prior step land as
`csnav.segmentation` (the §6 `segmentation/` role), driven by five DVC stages
(`make_splits` -> `train_segmentation` -> `evaluate_segmentation` ->
`build_noise_priors` -> `visualize_segmentation`) and `params.yaml`'s
`segmentation:` block:

```
src/csnav/segmentation/
├── config.py            # typed view of params.yaml (vintage roles, split, model, train, eval, bootstrap)
├── splits.py            # spatial block split on a canonical level-21 grid x vintage roles; split manifest + gates
├── dataset.py           # lazy per-tile dataset; PanopticLabel -> Mask2Former targets on the fly
├── model.py             # Mask2FormerModel, PanopticResult (Hugging Face wrapper; offline checkpoints)
├── metrics.py           # segment matching, Panoptic Quality, pixel confusion
├── confusion_matrix.py  # ConfusionMatrix: per-block instance/pixel counts, block bootstrap
├── noise_priors.py      # NoisePriors (Beta/Dirichlet/Gamma posteriors) + DetectionKernel sampler
├── evaluate.py          # single-pass stratified evaluation
└── train.py             # resumable, fingerprinted fine-tuning loop
src/csnav/viz/segmentation_view.py   # split map, block IoU map, dataset preview, prediction gallery, report
```

Three decisions worth recording here, with the rationale in
`docs/phase2_segmentation.md`:

- **Held out on two axes.** Spatial blocks (adjacent tiles share context, so a
  per-tile split leaks) *and* whole imagery vintages (a flight sees a capture
  the model never trained on). Blocks live on a canonical level-21 grid derived
  from each tile's WGS84 bounds, so every vintage of a place - including
  level-19 2011 - shares one split, and the assignment is a pure function of
  location (growing the AOI never moves a tile). Default hold-outs: 2026 and
  2016. The noise priors come from hold-out vintage x spatial-test tiles
  (`holdout_strict`), the deployment-like condition.
- **Instance-level confusion is the prior; pixel confusion is a diagnostic.**
  §3.4's match step compares *instances* with manifest landmarks, so the
  priors are per true class: P(detect), P(class | detected) (road <->
  intersection swaps), false positives per km^2, and IoU/score histograms -
  stored as posteriors with counts and spatial block-bootstrap intervals, so
  uncertainty about the noise propagates into integrity risk.
- **The priors are tagged with their scale and caveats.** They are measured
  at native tile scale (~6 cm/px) against CSJ-derived proxy labels (current
  streets for every vintage) - not yet flight-altitude priors. Altitude-band
  strata from a mosaic/resample-to-flight-GSD follow-up slot into the same
  schema.

**Implementation note (Phase 3, so far):** steps 1-6 and 8 of the Phase 3 plan are
built (step 7, N5, has a stand-in), with DVC stages `calibrate_features`, `simulate_flights`,
`build_sim_manifests`, `visualize_slices` (V4 at step-5 scope) and
`predict_flight_masks` (the network's masks for the simulated frames), `solve_slices` (the N4/N5
solver and its slice inspector), `predict_labeled_windows` and
`measure_noise` (the segmenter's noise on the hand-labeled windows),
`fit_noise` (one value per mechanism from it), and
`params.yaml`'s `causal_model:` block. Decisions that shape the rest:

- **N3 is split at the predicted state.** Stage A (`segmentation/features.py`)
  is a pure function of the mask, so it can be tested and calibrated on real
  imagery with no aircraft state. Stage B (`scene_graph/metric.py`) applies
  `x̂_t`. N5 reuses Stage A's pixels with its own candidate states.
- **Each slice has its own ENU frame, anchored on the ground below `x̂_t`.**
  N2, Stage B and the expected features all work in it (`SlicePose`), so the
  camera geometry carries no tangent-plane tilt from a distant anchor and
  matches the frame the simulator renders in. Results leave it in WGS84.
- **Observed and expected road geometry share one definition.** Offset,
  normal and bearing are taken at the foot of the perpendicular from
  nadir(`x̂_t`) (`geometry/polyline.py`) for both the detection and the
  manifest road, so N4 compares like with like.
- **Step 5 has a review page.** V4 at step-5 scope (`viz/slice_view.py`,
  DVC `visualize_slices`) shows each simulated slice's footprints, N2
  candidates and N3 detections through x̂_t and through the truth, and scores
  every detection after removing the exact effect of x̂_t's error.
  `build_sim_manifests` pins the simulated scenario's manifests for it.
- **N2 checks the tube radius instead of assuming it.** The footprint is
  dilated by the radius the pinned manifest was built at, and the lookup
  refuses a manifest whose radius differs from the one behind N1's prior.
- **Stage A is scored against CSJ geometry, not against itself.** The same code
  runs on the ground-truth mask (the extractor's own error) and the predicted
  mask (plus segmentation error). On ground truth the median centerline offset
  is 1.3 cm and every whole intersection's leg count is exact; on predictions
  the offset is 54 cm and only 28 of 117 intersections are matched.
  Segmentation, not extraction, limits N4's evidence today.
- **Simulation reuses the runtime and Phase 2 code.** `sim/tracks.py` calls the
  runtime N1, and `sim/frames.py` renders labels from
  `GroundTruthBuilder.build_shapes_enu`, so fitting data cannot drift from what
  the runtime does.

---

## 7. Software architecture — UML class diagrams

The diagrams mirror §6. They are split by when the code runs: offline data, trajectories and
segmentation (7.1), the offline work that calibrates and feeds Phase 3 (7.2), and the runtime slice
with its evaluation (7.3). A class drawn in one diagram appears by name only in the others.

- `<<planned>>`: not written yet. The members are the intended interface.
- `<<module>>`: a module of functions, not a class. A module that owns a rule in §7.0 is drawn,
  and every class applying that rule has an arrow to it labelled with the rule, so a second copy
  shows up as a missing arrow.
- Everything else exists as drawn. Only the main members are shown, and arguments may be shortened.

### 7.0 Rule ownership

A rule that two stages must apply the same way has one owner, and every other module imports it.
A copy of a rule is how the manifest once counted legs differently from the labels: same streets,
two implementations, different ``L_j``. Before writing a rule, find its owner here; a new rule
gets a row.

| Rule | Owner | Used by |
|---|---|---|
| WGS84 <-> local ENU, for points and whole geometries | `geometry/local_frame.py`, `geometry/shapes.py` | everything metric |
| Origin of a tile's or window's ENU frame: the midpoint of its WGS84 bounds | `geometry/local_frame.py` `LocalFrame.centered_on` | labels and their street query, calibration windows and reference, tile area for false-positive rates, occlusion labeling windows |
| Camera pixel <-> ground, GSD, footprint | `geometry/camera.py`, `geometry/fov.py` | manifest, sim frames, N3 Stage B |
| Raster pixel <-> ENU | `geometry/raster.py` | labels, calibration, review pages |
| An imagery tile's raster grid: (level, row, col) -> width, height, WGS84 transform, bounds | `geometry/tile_grid.py` | `build_ground_truth`, reprojection of tiles (`data/arcgis/reproject.py`), reading native tiles (`data/imagery.py`), the fetch's grid check |
| Which tiles of San Jose's scheme touch an area, without asking the server | `data/arcgis/imagery_scheme.py` (constants from `geometry/tile_grid.py`) | `build_ground_truth` |
| NAVD88 -> WGS84 ellipsoidal height | `geometry/vertical.py` | manifest AGL, sim tracks, V4 |
| Compass bearing (0-360) and axial bearing (0-180) of an ENU direction | `geometry/polyline.py` `bearing_deg`, `axial_bearing_deg` | trajectory heading, reference, feature scoring, N3 Stage B |
| Merging directions closer than a threshold | `geometry/angles.py` `merge_bearings` | Stage A legs, junction legs |
| CSJ attributes: width in meters, name, master street id | `data/arcgis/streets.py` | labels, junctions |
| What a junction is, its disc radius, its legs; default road width | `data/street_topology.py` (`StreetRules`, `derive_junctions`, `leg_bearings`) | manifest ``L_j``, calibration reference, disc radius in the N2 lookup. The label builder holds the one remaining copy (below) |
| The settings for those rules | ``params.yaml`` ``ground_truth:`` via `StreetRules.from_params` | every script that builds labels, manifests or references |
| Spatial block and vintage split | `segmentation/splits.py` | training, evaluation, priors, calibration |
| How much of an object a prediction shows: the whole of it (IoU), or a piece lying on it | `segmentation/features.py` `match_instances`, `containing_instances` | calibration, V5, `match_predictions` |
| Which blocks carry a held-out window, their order and ring | `segmentation/windows.py` (`is_window_block`, `window_rank`, `check_margin`) | calibration windows (`select_windows`), occlusion labeling (`windows_in_aoi`) |
| Which CSJ rows and junctions a window shows, their outline and covered share; width class; state cut-offs | `occlusion_labels/rows.py`, `occlusion_labels/config.py` | occlusion labeling |
| Whether a labeled row or junction counts, and why not | `occlusion_labels/sampler.py` `not_counted_because` | group samples, labeling page, feature-map layer |
| The tile service of a vintage; what a blank tile is | `occlusion_labels/tiles.py` (`vintage_client`, `is_blank`) | labeling downloads, `scripts/count_occlusion_groups.py` |
| Stitching a window's tiles into one image | `segmentation/windows.py` `stitch_tiles` | calibration, labeling page |
| Images as JPEG (bytes or data URI); class tints on a camera frame; a basemap that zooms to window imagery | `viz/window_imagery.py` | feature map, labeling page, slice view, slice inspector |
| Colors of occlusion states and window statuses; the layer file's name | `viz/occlusion_layer.py` | labeling page, feature map (the name is pinned by a test) |
| Reading imagery pixels; how a tile's file is named, its format, and which file wins | `data/imagery.py` (`read_tile`, `find_tile`, `check_native`) | fetch, splits, training, evaluation, sim, review pages, labeling page (GeoTIFFs only) |
| Which touching CSJ rows look like one road in a mask (same street, same width) | `data/street_topology.py` `merge_key`, `street_runs` | calibration reference, N4 |
| The slice's causal diagram | `causal_model/slice_dag_spec.py` `SLICE_DAG` | README and design note (generated), trace, slice inspector |
| Which kinds of node and edge a solved causal model has | `configs/slice_graphs/*.yaml`, read by `causal_model/scm/model.py` `GraphSpec` | causal solvers, toy script, `viz/graph_preview.py` |
| Which causes each mechanism can use (must equal `base.yaml`, tested) | `causal_model/scm/slice_model.py` `CAUSES` | `build` |
| How much of a CSJ row is in view | `causal_model/slice_problem.py` `SliceProblem.visible_length` | every slice solver |
| How far the map may be wrong about where a landmark is | `configs/slice_graphs/base.yaml` `map_sigma_m` | `SliceModel`; taken out of the measurement noise there |
| The names of the solvers, and which settings each takes | `causal_model/solvers.py` `SOLVERS`, `make_solver` | toy script |
| Where a detection is measured (its middle), its error against a mapped centerline, the CSJ rows under it | `geometry/centerline_match.py` | solver (N4), noise measurement, `solve_slices` |
| Running the segmenter over a window | `segmentation/window_prediction.py` `predict_window` | `calibrate_features`, `predict_labeled_windows` |
| Running the segmenter over the ground a flight sees; that its imagery is held out | `sim/flight_prediction.py` `GroundSegmenter`, `holdout_vintage` | `predict_flight_masks` |
| Which simulated slices are used | `sim/flight_masks.py` `SliceSelection` | `predict_flight_masks`, `solve_slices`, `visualize_slices` |
| The simulated scenario (with its tube radius) and the ground under it, from ``params.yaml`` | `sim/setup.py` `sim_scenario`, `dem_ground` | `simulate_flights`, `build_sim_manifests`, `solve_slices`, `visualize_slices` |
| Streets, manifests, labels, imagery and masks behind a slice; the slice scripts' settings | `sim/slice_inputs.py` `SliceInputs`, `SliceSettings` | `solve_slices`, `visualize_slices`, `check_causal_solvers` |
| The camera's view of a stored slice; the true pose | `sim/rendering.py` `render_slice`, `true_pose` | `solve_slices`, `visualize_slices`, scoring |
| Which prediction shows a true road, or is a piece of it | `segmentation/feature_errors.py` `match_predictions` | `calibrate_features`, `measure_noise`, `SavedMasks` |
| Where a ground point lies if the state is off by ``delta`` | `causal_model/localization.py` `true_ground` | solver, trace |
| When a detection is clean | `causal_model/config.py` `CleanRule` | solver, `fit_noise` |
| Which values make up a noise set, and reading one | `causal_model/config.py` `NOISE_VALUES`, `load_noise_sets` | `solve_slices`, `fit_noise`, slice inspector |
| When a detection's CSJ rows count as right | `sim/slice_scoring.py` `rows_right` | `solve_slices`, solver tests |
| Tube containment | `trajectory/tube.py` | manifest, sim tracks, N1 |
| N1 prediction | `scene_graph/predict.py` | runtime, sim tracks |
| Which street a CSJ row is part of | `scene_graph/expected.py` `ExpectedRoad.street` | solver, filter loop, trace |
| A row's state given its street, and how it changes between slices; the state of a disc that others overlap | `causal_model/config.py` `Mechanisms.row_given_street`, `row_later`, `change_probability`, `overlap_state` | `StreetBelief`, solver, trace, probability tables |
| P(legs counted given the map); P(what is seen of a disc given its state) | `causal_model/config.py` `Mechanisms.legs_probability`, `junction_table` | solver, probability tables |
| P(a CSJ row was detected), over all sets of IDs | `causal_model/solution.py` `SliceSolution.match_probability` | trace |
| Share of a disc under other discs | `geometry/discs.py` `disc_covered_shares` | N2 candidates |
| A stage's ``deps:`` | the script's imports, checked by `tests/test_dvc_deps.py` | ``dvc.yaml`` |

**Known copies.** The first two are pinned by tests. The label builder's and `overlay_semantic` are to be removed
once N5 is completed, as GitHub issues track.

- `data/ground_truth/rasterize.py` repeats the junction rules (run chaining, point clustering, disc
  radius, defaults). It is a dependency of `build_ground_truth`, which re-rasterizes every tile
  when it changes, and it cannot import `street_topology` without an import cycle through
  `csnav.trajectory`. `tests/data/test_street_topology.py` checks the junctions and radii agree and
  the defaults are equal. To do after N5: [issue 18](https://github.com/cram9030/Causal-Semantic-Navigation-for-Aviation/issues/18).
- An intersection's state given its rows is worked out twice: `SliceProblem._junction_model` as linear
  factors for the solver, `causal_model/tables.py` as a probability table for the inspector.
  `tests/causal_model/test_slice_trace.py` checks they agree.
- `segmentation_view.overlay_semantic` tints classes like `window_imagery.tint_classes`, in the label
  colors instead of the frame colors. Merging them marks training and calibration as changed. To do after
  N5: [issue 19](https://github.com/cram9030/Causal-Semantic-Navigation-for-Aviation/issues/19).
- `_segment_id`'s fallback (`seg-<index>`) is written in both the label builder and the manifest
  builder. It only applies to a row without ``OBJECTID``, which CSJ does not serve.

- **Two other Web Mercator tile schemes**, with constants up to 0.06 px (~3 mm) away from
  `geometry/tile_grid.py`. Neither may be used for a raster grid. They stay because replacing them
  changes outputs: `web_mercator_tile_info` (`data/arcgis/tiles.py`) gives the tile bounds stored in pinned
  manifests and the transforms of tiles fetched for occlusion labeling, whose file bytes the hand
  labels' fingerprints cover; `standard_web_mercator_tile_info` (`sim/frames.py`) decides which tile a
  frame pixel near a seam is read from.

**Different on purpose.** A junction is cut by the frame when its fitted circle touches or passes
the border at runtime (`scene_graph/metric.py`), but when its label disc leaves the window in
calibration (`segmentation/reference.py`). The runtime only has the mask; calibration has the
true disc.

### 7.1 Data, trajectories and segmentation

```mermaid
classDiagram
class ArcGISCatalog {
  +discover_services(name_contains, service_types) List
  +find_layer(layer_name_contains, service_name_contains) str
  +find_layers(layer_name_contains, service_name_contains) List
}
class ArcGISTileClient {
  +fetch_tile(level, row, col) bytes
  +best_transport() TileTransport
}
class ArcGISFeatureLayerClient {
  +get_metadata() dict
}
class CSJStreetsClient {
  +query(bbox, where) List~StreetSegment~
  +query_distinct_values(field, where, bbox) List
}
class CSJIntersectionsClient {
  +query(bbox, where) List~StreetIntersection~
}
class LidarElevationClient {
  +read_window(bbox, width, height) ReprojectedTile
  +identify(lon, lat) float
}
class DemRaster {
  +orthometric_height_m(lon, lat) float
}
class Navd88ToWgs84 {
  +ellipsoidal_height(lon, lat, orthometric_m) float
}
class OrthometricGround {
  +ellipsoidal_height_m(lon, lat) float
}
class GroundTruthBuilder {
  +rasterize(streets, tile, width, height, transform) PanopticLabel
  +build_shapes_enu() List~LabelShape~
}
class street_topology {
  <<module>>
  +derive_junctions(lines_enu, segment_ids, attributes, rules, within) List~Junction~
  +leg_bearings(runs, centre_enu, radius_m) Tuple
  +chain_runs(lines, keys, snap) List
}
class StreetRules {
  +float default_width_m
  +float intersection_radius_m
  +float intersection_snap_m
  +from_params(ground_truth) StreetRules
  +junction_radius_m(widths_m) float
}
class Junction {
  +Tuple segment_ids
  +float radius_m
  +Tuple leg_bearings_deg
  +int legs
}
class tile_grid {
  <<module>>
  +tile_grid(level, row, col) RasterGrid
  +wgs84_grid(bounds_3857, width, height) RasterGrid
  +tile_bounds_3857(level, row, col) Bounds
}
class RasterGrid {
  +int width
  +int height
  +Affine transform
  +bounds Bounds
}
class imagery_scheme {
  <<module>>
  +imagery_tile_info(level) TileInfo
  +imagery_tiles_covering(aoi, level) Iterator
}
class imagery {
  <<module>>
  +find_tile(imagery_dir, stem) Path
  +read_tile(path) RgbAndTransform
  +read_stored_tile(imagery_dir, stem) RgbAndTransform
  +check_native(data) str
}
class reproject {
  <<module>>
  +reproject_tile_to_4326(tile_bytes, bounds) ReprojectedTile
}
class LocalFrame {
  +float origin_lat
  +float origin_lon
  +centered_on(bounds) LocalFrame
  +to_enu(lat, lon, height) Point
  +to_wgs84(x, y, up) LatLon
}
class Camera {
  +pixel_to_ground(u, v, position_enu, attitude, ground_up) ENU
  +ground_to_pixel(east, north, position_enu, attitude, ground_up) Pixels
  +gsd_at(u, v, position_enu, attitude, ground_up) float
  +footprint_enu() Polygon
}
class Waypoint {
  +float lat
  +float lon
  +float height
  +float time
}
class Trajectory {
  +str id
  +List waypoints
  +point_at(distance) Waypoint
  +project(lat, lon) float
  +speed_at(distance) float
}
class TrajectorySet {
  +List trajectories
  +Trajectory primary
  +Waypoint x0
  +route_paths() List
}
class TransitionModel {
  +family(source, target, rule) TransitionFamily
}
class TubeModel {
  +float radius
  +contains(state, trajectory) bool
}
class ConopsConfig {
  +float tube_radius
  +float vertical_containment
  +Camera camera
  +IntegrityConfig integrity
  +tube_for(trajectory) TubeModel
}
class ManifestBuilder {
  +build_window(trajectory, window, tube, camera) LandmarkManifest
  +build_set(trajectory_set, conops) ManifestBundle
}
class ManifestBundle {
  +by_window_id(window_id) LandmarkManifest
}
class LandmarkManifest {
  +str window_id
  +query(fov_footprint) List~ManifestLandmark~
  +query_intersections(fov_footprint) List~ManifestIntersection~
}
class splits {
  <<module>>
  +spatial_split_for_bounds(bounds, cfg) str
  +eval_strata(record) List
}
class train {
  <<module>>
  +train(model, train_records, val_records, vintages, cfg) Metrics
}
class Mask2FormerModel {
  +loss(pixel_values, mask_labels, class_labels) Tensor
  +infer(images) List~PanopticResult~
}
class PanopticResult {
  +Array semantic
  +Array instance
  +List instances
  +Array confidence_map
}
class ConfusionMatrix {
  +from_validation(tiles, stratum) ConfusionMatrix
  +noise_prior(class_name) ClassNoisePrior
  +bootstrap(n) Intervals
}
class NoisePriors {
  +str scale_stratum
  +kernel(class_name, stratum) DetectionKernel
}
TrajectorySet "1" *-- "*" Trajectory
Trajectory "1" *-- "*" Waypoint
ManifestBundle "1" *-- "*" LandmarkManifest
ArcGISFeatureLayerClient <|-- CSJStreetsClient
ArcGISFeatureLayerClient <|-- CSJIntersectionsClient
ArcGISCatalog ..> ArcGISTileClient : resolves service URL for
ArcGISCatalog ..> CSJStreetsClient : resolves layer URL for
LidarElevationClient ..> DemRaster : archived as
OrthometricGround ..> DemRaster : reads
OrthometricGround ..> Navd88ToWgs84 : converts with
TransitionModel ..> TrajectorySet : generates families for
ManifestBuilder ..> CSJStreetsClient : queries offline
ManifestBuilder ..> ConopsConfig : tube radius, camera
ManifestBuilder ..> TubeModel : uses
ManifestBuilder ..> LocalFrame : uses
ManifestBuilder ..> street_topology : junctions, legs (owner)
street_topology ..> StreetRules : settings
street_topology --> Junction : creates
GroundTruthBuilder ..> StreetRules : same settings (copy, tested)
ManifestBuilder --> ManifestBundle : creates
Camera ..> LocalFrame : ENU positions
GroundTruthBuilder ..> LocalFrame : origin at tile midpoint (owner)
GroundTruthBuilder ..> tile_grid : grid of a tile (owner, passed in by the script)
GroundTruthBuilder ..> imagery_scheme : tiles of the AOI (owner, in the script)
tile_grid ..> RasterGrid : returns
imagery_scheme ..> tile_grid : constants (owner)
reproject ..> tile_grid : grid of a tile (owner)
imagery ..> reproject : native tile to WGS84 (owner)
imagery ..> tile_grid : where a native tile is (owner)
ArcGISTileClient ..> imagery : bytes checked and named by, in the fetch script
train ..> imagery : pixels from (owner)
splits ..> imagery : whether a tile exists (owner)
train ..> GroundTruthBuilder : labels from
train ..> splits : train/val/hold-out tiles
train ..> Mask2FormerModel : fits
Mask2FormerModel --> PanopticResult : produces
ConfusionMatrix ..> PanopticResult : scored against labels
ConfusionMatrix ..> LocalFrame : tile area, origin at tile midpoint (owner)
ConfusionMatrix --> NoisePriors : posteriors + CIs
```

### 7.2 Phase 3 offline: feature calibration and simulation

```mermaid
classDiagram
class features {
  <<module>>
  +extract_frame_features(semantic, instance, scores, config, jacobian) FrameObservation
  +match_instances() Matches
  +containing_instances() Pieces
}
class FrameObservation {
  +List roads
  +List intersections
  +Array jacobian
}
class RoadObservation {
  +Array polyline_px
  +int poly_degree
  +bool poor_fit
  +float width_px_median
  +float width_px_p75
  +bool touches_border
  +Tuple intersection_ids
}
class IntersectionObservation {
  +Tuple centroid_px
  +float radius_px
  +int legs
  +List leg_directions_px
  +bool touches_border
}
class CalibrationWindow {
  +str vintage
  +Tuple block
  +List tiles
}
class WindowSite {
  +Tuple block
  +Tuple bounds
  +float rank
}
class occlusion_rows {
  <<module>>
  +window_rows(streets, bounds, rules) WindowRows
  +row_outline(found, row, shift_m, width_m) Polygon
  +covered_share(outline, covering) float
}
class WindowLabel {
  +str vintage
  +Tuple block
  +List polygons
  +List rows
  +List junctions
  +str status
  +states(cutoffs) States
}
class LabelStore {
  +load(vintage, block) WindowLabel
  +save(label)
}
class RateModel {
  +posterior(counts) RatePosterior
  +is_done(posterior) bool
}
class Sampler {
  +progress(unavailable) List~GroupProgress~
  +needed(progress, unavailable) List
}
class LabelingProject {
  +load(params_path) LabelingProject
  +sampler() Sampler
  +labeled(vintage, block, repeat) LabeledWindow
  +repeat_pairs(vintage) List
  +fresh_label(vintage, block) WindowLabel
  +finished(need_imagery) Iterator
  +changes(label) List
}
class occlusion_summary {
  <<module>>
  +summarize(project) dict
}
class LabelingApp {
  +overview() dict
  +window(vintage, block, repeat) dict
  +save(body) dict
  +download(windows) dict
}
class LabelImagery {
  +window(site) WindowTiles
  +fetch(client, site) int
}
class WindowRows {
  +List rows
  +List junctions
  +List whole_junctions
}
class WindowGroundTruth {
  +label(window, grid, level) PanopticLabel
  +reference(window) WindowReference
}
class StitchedPrediction {
  +add(transform, semantic, instance, scores)
  +finish() Masks
}
class OverlapPrediction {
  +float min_vote
  +add(row, col, semantic, instance, scores)
  +finish() Masks
}
class WindowReference {
  +List roads
  +List intersections
  +List whole_intersections
}
class feature_errors {
  <<module>>
  +match_predictions(gt_instance, pred_instance, reference, iou_thresh, piece_min_inside) Matches
  +compare_to_reference(key, vintage, source, frame, reference, transform, matches, pieces) Errors
  +row_sightings(key, vintage, source, frame, reference, transform, matches, pieces) List~RowSighting~
}
class centerline_match {
  <<module>>
  +line_middle(line_enu) Point
  +line_error(line_enu, mapped_enu) LineError
  +rows_under(track_enu, rows) Dict
}
class window_prediction {
  <<module>>
  +predict_window(model, grid, image, covered, tiles, thresholds, tile_overlap, min_vote) WindowMasks
}
class WindowMasks {
  +Array semantic
  +Array instance
  +Dict scores
  +Array covered
  +save(path)
  +load(path) WindowMasks
}
class FeatureErrorSummary {
  +add(errors)
  +to_dict() dict
}
class FeatureMapBuilder {
  +add_window(meta, label, gt_frame, prediction, reference, errors) bool
}
class tracks {
  <<module>>
  +sample_track(trajectory, dt_s, wander, tube_radius_m, vertical_containment_m, seed) Iterator~SliceTruth~
}
class SliceTruth {
  +Waypoint state
  +Attitude attitude
  +Prediction prediction
}
class TrackWriter {
  +write_track(track, slices, ground) int
}
class frames {
  <<module>>
  +render_label_frame(builder, streets, view) CameraFrameLabel
  +render_imagery_frame(mosaic, view) Image
}
class CameraFrameLabel {
  +Array semantic
  +Array instance
  +List segments
}
class SegmentationSource {
  <<interface>>
  +segment(label, image) Segmentation
}
class OracleSource
class NoisyOracleSource
class SliceSelection {
  +Tuple tracks
  +int every_n_slices
  +int max_slices
  +read(tracks) Iterator~StoredSlice~
}
class SliceSettings {
  +str segmenter
  +str imagery_dir
  +SliceSelection selection
  +from_params(raw, block) SliceSettings
}
class SliceInputs {
  +Scenario scenario
  +ManifestBundle manifests
  +SliceBuilder builder
  +from_params(raw, root) SliceInputs
  +mask_source(settings) MaskSource
  +mosaic(settings) TileMosaic
}
class setup {
  <<module>>
  +sim_scenario(raw, root) Scenario
  +dem_ground(raw, dem) OrthometricGround
}
class rendering {
  <<module>>
  +render_slice(stored, streets, segmenter, camera, labels, mosaic) RenderedSlice
  +true_pose(stored, camera) SlicePose
}
class SavedMasks {
  +FrameMasks masks
  +float iou_thresh
  +float piece_min_inside
}
class FrameMasks {
  +Array semantic
  +Array instance
  +Dict scores
  +float covered_share
  +float trained_share
  +save(path, view)
  +load(path, view) FrameMasks
}
class GroundSegmenter {
  +TileMosaic mosaic
  +float tile_overlap
  +float min_vote
  +int predicted
  +segment(view) FrameMasks
}
FrameObservation "1" *-- "*" RoadObservation
FrameObservation "1" *-- "*" IntersectionObservation
features --> FrameObservation : creates
occlusion_rows ..> WindowSite : over the bounds of
occlusion_rows ..> street_topology : junction circles (owner)
occlusion_rows ..> LocalFrame : origin at window midpoint (owner)
occlusion_rows --> WindowRows : creates
WindowLabel ..> occlusion_rows : covered shares (owner)
LabelStore --> WindowLabel : reads and writes
Sampler ..> WindowSite : in hash order
Sampler ..> WindowLabel : counts states of
Sampler ..> RateModel : stopping rule, forecast
LabelImagery ..> WindowSite : tiles of
LabelImagery ..> reproject : fetched tiles stored as GeoTIFFs
LabelingProject *-- LabelStore
LabelingProject *-- LabelImagery : one per vintage
LabelingProject --> Sampler : creates
LabelingApp --> LabelingProject : serves to the page
occlusion_summary ..> LabelingProject : reads finished labels
occlusion_summary ..> Sampler : each group's sample
WindowGroundTruth ..> CalibrationWindow : labels
WindowGroundTruth ..> GroundTruthBuilder : rasterizes with
WindowGroundTruth --> WindowReference : CSJ geometry
WindowReference ..> street_topology : true legs (owner)
WindowReference ..> LocalFrame : origin at window midpoint (owner)
WindowGroundTruth ..> LocalFrame : street query pad, origin at window midpoint (owner)
StitchedPrediction ..> PanopticResult : joins tiles of
OverlapPrediction ..> PanopticResult : votes over crops of
features ..> OverlapPrediction : predicted mask
features ..> WindowGroundTruth : true mask
features ..> StitchedPrediction : predicted mask
feature_errors ..> FrameObservation : scores
feature_errors ..> WindowReference : against
feature_errors --> FeatureErrorSummary : accumulates in
feature_errors ..> centerline_match : offset, bearing, rows (owner)
window_prediction ..> OverlapPrediction : votes with
window_prediction ..> StitchedPrediction : or joins tiles with
window_prediction --> WindowMasks : returns
FeatureMapBuilder ..> feature_errors : draws
tracks --> SliceTruth : yields
tracks ..> predict : runtime N1
TrackWriter ..> SliceTruth : streams to Parquet
TrackWriter ..> OrthometricGround : ground under each slice
frames ..> SliceTruth : renders at true state
frames ..> Camera : pixel grid
frames ..> GroundTruthBuilder : ideal labels
frames ..> imagery : tiles under a footprint (owner)
frames --> CameraFrameLabel : creates
SegmentationSource <|.. OracleSource
SegmentationSource <|.. NoisyOracleSource
SegmentationSource <|.. SavedMasks
SavedMasks *-- FrameMasks
SavedMasks ..> feature_errors : identity of each prediction (owner)
SliceSettings --> SliceSelection : creates
SliceInputs ..> setup : scenario and ground (owner)
SliceInputs ..> SliceSettings : masks and imagery for
SliceInputs --> SegmentationSource : one per slice
rendering ..> SegmentationSource : segments with
rendering ..> frames : label and image
SegmentationSource ..> CameraFrameLabel : segments
NoisyOracleSource ..> NoisePriors : detection noise
GroundSegmenter ..> Mask2FormerModel : runs on tile-sized crops of the ground
GroundSegmenter ..> OverlapPrediction : votes with (owner)
GroundSegmenter --> FrameMasks : creates
```

### 7.3 Runtime slice and evaluation

`SliceBuilder` assembles the evidence (N1-N3) and stops there. `solve_slice` in
`association` does N4 (CSJ IDs and occlusion), with `localization` for N5 (position), in one
inference or in two stages (`SolverConfig.mode`).

`SliceSolver` puts that solver and the causal ones behind one interface. Only `CausalSolver` can answer
`do(...)` and counterfactuals. It knows the slice's graph only as the `CausalModel` built from a graph file,
and the engines see nothing else. `FilterLoop` and `solve_slices` do not use the interface yet.

`GCMFitter.fit` reads its training rows from the Parquet files the simulation stages write, so the
causal model has no dependency on `csnav.sim`.

```mermaid
classDiagram
class predict {
  <<module>>
  +predict(trajectory, previous, dt_s, tube_radius_m, vertical_containment_m) Prediction
}
class Prediction {
  +Waypoint waypoint
  +float arc_length_m
  +Array covariance_enu
}
class SlicePose {
  +Prediction prediction
  +Attitude attitude
  +float ground_height_m
  +LocalFrame frame
  +project(points_px) Array
  +footprint_enu() Polygon
}
class MetricObservation {
  +SlicePose pose
  +Tuple~MetricRoad~ roads
  +Tuple~MetricIntersection~ intersections
  +FrameObservation pixels
}
class ExpectedFeatures {
  +for_candidate(landmark, pose) ExpectedRoad or ExpectedIntersection
}
class Candidates {
  +Polygon dilated_footprint_enu
  +Tuple~ExpectedRoad~ roads
  +Tuple~ExpectedIntersection~ intersections
}
class SliceBuilder {
  +predict(previous, trajectory, dt_s) Prediction
  +pose(prediction, attitude, trajectory) SlicePose
  +manifest_for(bundle, prediction) LandmarkManifest
  +lookup_candidates(pose, manifest) Candidates
  +observe(panoptic, pose) MetricObservation
  +build(prediction, attitude, manifest, panoptic) SliceEvidence
}
class SliceDAGSpec {
  +Dict~NodeSpec~ nodes
  +Tuple edges
  +to_networkx() DiGraph
  +to_mermaid() str
}
class trace {
  <<module>>
  +trace_slice(step, mechanisms, config) Dict
}
class tables {
  <<module>>
  +mechanism_tables(mechanisms) Dict
  +within_table(title, sigma_m) Dict
}
class slice_scoring {
  <<module>>
  +rows_right(answer, truth) bool
  +true_rows(stored, rendered, evidence) Dict
  +road_outside_mask(rendered) shares
  +score_solution(solution, evidence, truth, true_rows) SliceScore
  +summarize(scores) Dict
}
class graph_preview {
  <<module>>
  +build_page(paths, refused) str
}
class SliceInspector {
  +add(track, index, image, runs, hidden_share)
  +save(path) Path
}
class RunView {
  +SliceEvidence evidence
  +Dict trace
  +StateBelief belief
  +Dict scores
}
class GCMFitter {
  <<planned>>
  +fit(dag_spec, training_rows)
}
class SolverConfig {
  +str mode
  +str occluded_roads
  +CleanRule clean
}
class Mechanisms {
  +OcclusionClass[] occlusion_prior
  +Dict outcomes
  +Dict piece_rate
  +float localization_sigma_m
  +Dict junction_outcomes
  +float junction_follows_rows
  +float occlusion_change_per_s
  +float absent_rate
  +float row_follows_street
  +occlusion_rates(width_m)
  +row_given_street(width_m) Array
  +row_later(table, width_m, dt_s) Array
  +change_probability(dt_s) float
  +legs_probability(counted, mapped) float
  +overlap_state(covered_share)
}
class OcclusionClass {
  +float below_m
  +float clear
  +float partial
  +float hidden
}
class association {
  <<module>>
  +solve_slice(evidence, mechanisms, config, streets) SliceSolution
}
class SliceSolver {
  <<abstract>>
  +localize(evidence, streets) Localization
  +model(evidence, streets) SliceModel
  +query(model, of, evidence, do) probabilities
  +counterfactual(model, of, do, evidence) probabilities
}
class MultiHypothesisSolver {
  localizes only
}
class CausalSolver {
  +GraphSpec spec
  +GridSettings grid
}
class GraphSpec {
  +Set nodes
  +Set edges
  +Dict~float~ map_sigma_m
  +load(path) GraphSpec
}
class CausalModel {
  +Dict~Node~ nodes
  +sample(rng, do) world
  +with_noise(names) CausalModel
  +condensed(evidence, keep) CausalModel
}
class SliceModel {
  +CausalModel model
  +Dict evidence
}
class CausalEngine {
  <<abstract>>
  +query(model, of, evidence, do) probabilities
  +counterfactual(model, of, evidence, do) probabilities
}
class ChirhoEngine
class BnlearnEngine
class SliceProblem {
  +List~Run~ runs
  +fit(detection, run, delta) Fit
  +window(match, fit) slide limits
  +log_topology(detection, rows, junctions) float
  +junction_fit(q, j, outcome) Measurement
}
class hypothesis_search {
  <<module>>
  +search(problem) List~PartialSet~
}
class hypothesis_score {
  <<module>>
  +score(problem, ids, prediction) Hypothesis
}
class StreetBelief {
  +Dict streets
  +Dict rows
  +Dict street_of
  +row(segment_id) Array
  +before_frame(roads, mechanisms, previous, dt_s) StreetBelief
}
class RowStates {
  +Array prob
  +Array street
  +absorb(factors) log p and messages
  +settle(factors, messages, sweeps) messages
  +joint(weights) Array
}
class localization {
  <<module>>
  +fuse(belief, measurements) StateBelief and log p
  +belief_nodes(belief, step_m) Array
  +position_enu(belief, pose) Array
}
class SliceSolution {
  +Tuple~Hypothesis~ hypotheses
  +Dict~RowOcclusion~ occlusion
  +Dict~RowOcclusion~ occlusion_alone
  +StreetBelief streets
  +Tuple~RowOcclusion~ junction_occlusion
  +StateBelief state
  +row_probability(instance_id) Dict
  +false_probability(instance_id) float
  +match_probability(weights) Dict
  +without(detections) Array
}
class Hypothesis {
  +Dict roads
  +Dict junctions
  +float probability
  +StateBelief belief
  +Dict terms
  +Dict pieces
  +Dict support
}
class PosteriorState {
  +Waypoint waypoint
  +Array covariance_enu
  +float p_correct_association
  +StreetBelief streets
  +integrity planned
}
class FilterStep {
  +PosteriorState previous
  +SliceEvidence evidence
  +SliceSolution solution
  +PosteriorState posterior
  +StreetBelief streets_before
}
class FilterLoop {
  +predict(previous, time_s) Prediction
  +step(prediction, frame, previous) FilterStep
  +run(start, frames) Iterator~FilterStep~
}
class noise_fit {
  <<module>>
  +fit_noise(roads, rows, junctions, area_m2, rule, whole_coverage) Values and counts
}
class load_noise_sets {
  <<function>>
  +load_noise_sets(causal_model, root) Dict~Mechanisms~
}
class SlamBaseline {
  <<planned>>
  +run(imagery_sequence) List
}
class MetricsComparator {
  <<planned>>
  +compare(scm_results, slam_results) Report
}
predict --> Prediction : creates
predict ..> Trajectory : planned velocity
SliceBuilder ..> predict : N1
SliceBuilder --> SlicePose : x̂_t geometry
SliceBuilder ..> LandmarkManifest : N2, lookup only
SliceBuilder --> Candidates : N2
SliceBuilder ..> street_topology : disc radius (owner)
SliceBuilder ..> Mask2FormerModel : N3 input (its PanopticResult)
SliceBuilder ..> features : N3 Stage A
SliceBuilder --> MetricObservation : N3 Stage B
SlicePose ..> Camera : pixel to ground
MetricObservation ..> FrameObservation : converts and keeps
MetricObservation ..> SlicePose : through x̂_t
Candidates ..> ExpectedFeatures : per candidate
ExpectedFeatures ..> LandmarkManifest : candidate geometry
GCMFitter ..> SliceDAGSpec : fits mechanisms of
GCMFitter ..> NoisePriors : detection priors
GCMFitter --> Mechanisms : fits
association ..> SliceBuilder : its SliceEvidence
SliceProblem ..> Mechanisms : probabilities
association --> SliceProblem : arranges the evidence in
association ..> hypothesis_search : sets of IDs to score
SliceSolver <|-- MultiHypothesisSolver
SliceSolver <|-- CausalSolver
MultiHypothesisSolver ..> association : solve_slice
CausalSolver --> GraphSpec : which nodes and edges (owner)
CausalSolver ..> SliceModel : builds per slice
CausalSolver --> CausalEngine : asks
SliceModel --> CausalModel
SliceModel ..> SliceProblem : geometry and factors
SliceModel ..> Mechanisms : probabilities
CausalModel ..> GraphSpec : built from
CausalEngine ..> CausalModel : all it sees
CausalEngine <|-- ChirhoEngine
CausalEngine <|-- BnlearnEngine
association ..> hypothesis_score : scores each
hypothesis_search ..> SliceProblem : fits of
hypothesis_score ..> SliceProblem : factors of
hypothesis_score --> Hypothesis : creates
Mechanisms --> OcclusionClass : by road width
association ..> SolverConfig : algorithm
SliceProblem ..> street_topology : rows that look like one road (owner)
hypothesis_score ..> localization : position for a set of IDs
association --> SliceSolution : N4 and N5
SliceSolution o-- Hypothesis : most probable first
trace ..> FilterStep : writes onto the diagram
trace ..> SliceDAGSpec : node ids
SliceProblem ..> centerline_match : where a detection is measured (owner)
slice_scoring ..> SliceSolution : against the truth, offline
slice_scoring ..> rendering : what was really there
SliceInspector ..> SliceDAGSpec : diagram (owner)
graph_preview ..> GraphSpec : draws the files (owner)
SliceInspector ..> RunView : one per noise set and solver
RunView ..> trace : node values
SliceInspector ..> slice_scoring : errors
localization ..> SlicePose : N1 prior
PosteriorState ..> SliceSolution : from its state
FilterLoop ..> ManifestBundle : window by arc length (SliceBuilder.manifest_for)
FilterLoop ..> SliceBuilder : orchestrates
FilterLoop ..> association : orchestrates
FilterLoop --> FilterStep : yields
FilterStep --> PosteriorState : fed to the next slice
load_noise_sets --> Mechanisms : one per set, expert or measured
noise_fit ..> Mechanisms : a value per noise field
noise_fit ..> CleanRule : what counts as clean (owner)
tables ..> Mechanisms : as tables
SliceInspector ..> tables : on a click
FilterLoop ..> StreetBelief : between slices (owner)
hypothesis_score ..> RowStates : streets and rows within a slice
StreetBelief ..> Mechanisms : row_given_street, row_later (owner)
StreetBelief ..> Candidates : ExpectedRoad.street (owner)
MetricsComparator ..> FilterLoop : consumes
MetricsComparator ..> SlamBaseline : consumes
```

These blocks render natively on GitHub/GitLab and in most Markdown viewers that support Mermaid.
In a viewer without Mermaid support, paste one into the [Mermaid Live Editor](https://mermaid.live).

---

## 8. Assumptions locked in / remaining items

**Resolved:**
- **Tube radius:** constant, set prior to flight, independent of landmark geometry. Variable/segment-dependent radii deferred to a later iteration.
- **Manifest staleness:** pinned per flight-planning cycle; not rebuilt against CSJ Streets' weekly refresh mid-cycle.
- **LIDAR vintage:** confirmed recent enough for use as-is against current imagery/street conditions.
- **Slice window granularity:** a sensitivity study is planned (per the original methodology's sensitivity-study step) but not expected to be a significant risk.
- **Predict x(t) mechanism:** deterministic, not fitted — the previous estimate plus planned velocity times elapsed time. Implement as a custom deterministic mechanism in DoWhy-GCM's framework rather than a statistically fit one; swapping in a more expressive kinematics model later only touches this one node.

- **Segmentation hold-out protocol (Phase 2):** Mask2Former is trained across imagery vintages with whole vintages held out (2026 + 2016 by default) *and* a spatial block split shared by every vintage; the noise priors are fitted on hold-out-vintage x spatial-test tiles. See `docs/phase2_segmentation.md`.
- **Elevation datum:** 3DEP's NAVD88 heights are converted to WGS84 ellipsoidal heights before use (`csnav.geometry.vertical`).
- **Where the posterior is computed:** inside the slice SCM, at N5. GCM fits and queries N4 (landmark identity) only (§3.5).

**Still worth tracking as the implementation proceeds:**
- The tube radius itself is intentionally left unfixed — it will be explored as a function of concept of operations, altitude, and similar factors, rather than pinned to a single value now. The architecture should treat it as a **configurable input** to the manifest builder and containment check (a parameter passed in per trajectory/CONOPS, not a constant baked into the pipeline), so that sweeping different radii later — including a future sensitivity study on integrity risk vs. tube radius — doesn't require touching the manifest-building or DAG logic, only the parameter value supplied to it.
- Whether the transition-corridor tube (between trajectories, or back to `x_0`) should share whatever radius is chosen for the primary trajectory or be treated as its own case once that logic is implemented.
- The Phase 2 noise priors are measured at native imagery-tile scale (~6 cm/px) and against CSJ-derived proxy labels paired with *current* streets for every vintage. Before Phase 3 relies on them as final: add altitude/GSD strata (mosaic + resample to flight GSD), and resolve historic street snapshots for older vintages (or restrict training to recent ones) - see `docs/phase2_segmentation.md`'s "Risks and open items".
- **The tile-scale priors do not carry over to camera-scale frames as they are.** On the stitched ~150 m calibration windows, 28 of 117 whole intersections were matched (24 %), against a per-tile detection rate of about 60 % on the hold-out vintages; 531 predicted road pieces matched nothing. The two sets cover different tiles and cut objects differently, so this is a warning, not a measurement of the gap. N4's detection priors need counts from camera-scale frames (Phase 3 plan §6.5, §7).
- Intersections cut by the frame edge are left out of calibration using the CSJ reference, which the runtime does not have. N3/N4 need a rule based on what the frame itself shows, and N4's leg-count mechanism must be fitted under that same rule.
- **N5 is a stand-in.** `causal_model/localization.py` is a Kalman update of one slice. N5 is to be a factor graph over the chain of slices with a choice of solvers, as in Dellaert and Kaess, *Factor Graphs for Robot Perception*. What differs from the plan is listed in `docs/phase3_n4_design.md` §8, item 5.
- **Height is hardly corrected** by the one-slice update (`docs/phase3_n4_design.md` §6.1, §8 item 7). To be looked into once N5 is built.
- Three Phase 3 choices are still awaiting confirmation: coasting after an integrity failure, reporting the MAP hypothesis rather than the mixture, and the form of the integrity flag (Phase 3 plan §12).
