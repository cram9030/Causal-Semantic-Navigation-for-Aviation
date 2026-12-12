# Causal Semantic Navigation for Aviation — Integration Plan & Architecture (v3)

**Stack:** San Jose DPW cached imagery · San Jose Streets (CSJ) + LIDAR elevation · Mask2Former · DoWhy-GCM
**AOI:** City of San José, CA (pilot case study; NAIP/OSMnx retained as the generalization path beyond San Jose)
**Coordinate system:** WGS84 (EPSG:4326) for all storage/interop; local ENU tangent-plane frame for metric geometry (see §2)

---

## 1. Data sources (San Jose pilot)

| Source | What it provides | Format / access | Role |
|---|---|---|---|
| `DPW_ImageryCached2025` | High-res aerial imagery (~1.9 cm/px at native zoom) | ArcGIS cached tile service (WMTS-compatible), EPSG:3857 native | Ground-truth imagery for Mask2Former training + runtime observation frames |
| CSJ `Streets` | Road centerlines with width/lane attributes, refreshed weekly | ArcGIS Hub dataset (FeatureServer / GeoJSON export) | Replaces OSMnx as the road-network prior; also the source for buffer widths in label rasterization |
| USGS 3DEP `3DEPElevation` | Ground elevation (national seamless DEM mosaic) | Live ArcGIS ImageServer, `elevation.nationalmap.gov` — **not** San Jose's own data; San Jose's "Imagery & Elevation" LIDAR product (Valley Water) turned out to be contour lines, not a raster DEM, on inspection of a real download — see `docs/phase0_csj_streets_lidar.md` | Altitude correction — converts GPS-derived height to AGL, and supports FOV occlusion modeling (buildings/terrain blocking a road from view at low altitude) |

**Reprojection note:** the imagery service is EPSG:3857 (Web Mercator), a direct, datum-free projection of WGS84 — reproject at tile-fetch time, no datum transform needed. Streets exports typically support requesting output directly in EPSG:4326 via ArcGIS FeatureServer. The USGS 3DEP ImageServer also reprojects server-side (`bboxSR`/`imageSR`/`sr` = 4326), so no client-side warp is needed for elevation either.

---

## 2. Coordinate frame strategy

- **Storage / interop / SCM node values:** WGS84 (EPSG:4326) throughout — imagery georeference, street geometry, trajectory waypoints, and the aircraft state estimate `x_t = (lat_t, lon_t, height_t)`.
- **Metric geometry operations:** degrees of latitude/longitude are not uniform distances, so RNP tube radii, street buffer widths, and FOV-to-ground-distance projections are computed in a **local East-North-Up (ENU) tangent-plane frame**, anchored at `x_0` (or recomputed per trajectory window for long flights to limit projection distortion). Results are converted back to WGS84 before being stored or passed to the SCM.
- **Height reference:** GPS-derived height is typically ellipsoidal or MSL; LIDAR-derived ground elevation at `(lat, lon)` is needed to compute true AGL, which matters both for the 200–4000 ft AGL operating envelope and for FOV occlusion modeling (a road can be visually blocked by terrain or buildings depending on AGL, not just distance).

---

## 3. Causal model reformulation — state estimation, not labeling

### 3.1 What the MAP query actually estimates

The DAG's inference target is the aircraft's current state, `x_t = (lat_t, lon_t, height_t)`. Detected roads and intersections are **evidence nodes** in the causal graph — they inform the estimate of `x_t` through a measurement/likelihood relationship, the same conceptual role landmarks play in classical landmark-based SLAM. The SCM's job is to model *how* image evidence constrains `x_t`, and to produce both the MAP estimate and an integrity-risk figure describing how confidently that estimate can be trusted.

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

Each time slice is a small causal subgraph:

```
x(t-1) posterior --> Predict x(t) --> Possible roads --> Mask2Former match --> Posterior x(t) --> x(t+1) prior
                      (trajectory prior     (precomputed          (detected features
                       + tube containment)   manifest ∩ FOV(t))    vs. manifest)
```

- **Predict x(t):** a deterministic mechanism, not a fitted/statistical one. Initial version: given `x(t-1)` and elapsed time, select the valid point along the active trajectory (primary trajectory or, during a transition, the active transition path) toward the next waypoint that fits a simple kinematics model — e.g., constant-velocity progress along the path segment. This yields a single candidate point; the (constant) tube radius supplies the uncertainty band around it for the containment/matching step downstream. More expressive kinematics (turn-rate limits, acceleration bounds) can replace this function later without changing the slice's DAG structure — only this one node's mechanism changes.
- **Possible roads:** deterministic lookup — intersect the predicted FOV with the precomputed manifest for the current trajectory window. No live spatial query.
- **Mask2Former match:** the segmentation model's detections (road/intersection instances + confidence) matched against manifest landmarks, producing a likelihood over candidate `x_t`.
- **Posterior x(t):** the MAP estimate given predicted state + matched evidence — this is the slice's output, and the integrity-risk metric is derived from how sharply peaked / well-supported this posterior is.

**Why this is tractable:** conditioning on the boundary nodes `x(t-1)` and `x(t+1)` d-separates each slice's internal nodes from every other slice's. This is a Markov blanket in the standard sense — the same locality property that makes a Kalman/particle filter cheap to run online rather than re-solving the full joint distribution over the whole flight history at every step. Practically, this means: **determine which trajectory window the aircraft is in (from the previous posterior + flight-plan mode), pull that window's precomputed manifest, run one slice-local update.** No global re-solve.

### 3.5 DoWhy-GCM integration note

DoWhy-GCM is built to fit mechanisms on a static graph and answer do/counterfactual/MAP queries against it — it isn't natively a recursive filter. The fit here is: **fit the within-slice mechanisms once** (predict → possible-roads lookup → match-likelihood → posterior), then **write the slice-to-slice chaining as a surrounding loop** — each call feeds the previous posterior in as evidence for the "Predict x(t)" node and reads the new posterior back out as the MAP query result, which becomes the next call's input. GCM handles the causal reasoning within a slice; your own filtering loop handles sequencing across slices. This preserves the "don't re-solve everything every frame" property without requiring GCM itself to support online/recursive inference.

---

## 4. Updated pipeline architecture

```
San Jose imagery ----+
                      +--> Ground truth builder --> Mask2Former --+
CSJ Streets + LIDAR --+       (panoptic labels,                   |
                                street widths as buffer source)    v
                                                            Per-slice scene graph
                                                         (predict -> possible roads ->
                                                          match -> posterior x_t)
                                                                    |
                                                                    v
                                                            DoWhy-GCM (slice-local
                                                             mechanisms, MAP query)
                                                                    |
                                                                    v
                                                       Posterior x_t + integrity risk
                                                         (feeds next slice's prior)
```

Offline / precompute (runs once per trajectory set `T`, before flight):
```
T (trajectories) + RNP tube model + CSJ Streets --> Trajectory-window landmark manifests
```

These manifests are consumed both by the ground-truth builder (to scope which imagery tiles/streets need labels) and by the runtime "Possible roads" node (as a lookup, not a live query).

---

## 5. Phased plan

**Phase 0 — Data plumbing (San Jose-specific)**
- Build the ArcGIS tile client for `DPW_ImageryCached2025` (WMTS or `/export`/`/tile` endpoints) with EPSG:3857→4326 reprojection
- Pull CSJ `Streets` via FeatureServer export in EPSG:4326; pull LIDAR elevation product for the AOI
- Stand up the local ENU tangent-plane utilities (WGS84 ↔ local metric conversion) used by every downstream geometry step

**Phase 1 — Trajectory set + precomputed manifests**
- Define `T`, `t_p`, `x_0`, and the RNP-style tube model
- Implement the offline manifest builder: trajectory windows → tube envelope → CSJ Streets query → per-window landmark manifest

**Phase 2 — Segmentation baseline**
- Rasterize ground-truth panoptic labels using CSJ street geometry/widths over San Jose imagery tiles
- Fine-tune Mask2Former; build the confusion matrix → exogenous noise priors
  (implemented as `csnav.segmentation` - see the Phase 2 segmentation
  implementation note in §6 and `docs/phase2_segmentation.md`. Trained across
  imagery vintages with **whole vintages held out** (2026 + 2016) and a spatial
  block split; priors are fitted on hold-out-vintage x spatial-test tiles.)

**Phase 3 — Slice-local SCM**
- Encode the per-slice DAG (§3.4) in DoWhy-GCM; fit mechanisms for Predict/Possible-roads/Match/Posterior
- Implement the surrounding filter loop that chains slices via `x(t-1) → x(t)` evidence passing

**Phase 4 — Integrity metric + SLAM baseline comparison**
- Derive integrity risk from posterior sharpness/anomaly score at each slice
- Run the modified-SLAM baseline in parallel; compare Integrity Risk / Time-to-Alert / Availability

**Phase 5 — Failure-mode injection**
- Inject synthetic noise/obfuscation into imagery per your original methodology; evaluate both approaches under degraded conditions

---

## 6. Repo/module structure (updated)

The layout below is aspirational for everything past Phase 0; the
`data/acquisition` role is implemented today as `src/csnav/data/arcgis/`
(see "Implementation note" below for why).

```
causal-semantic-nav/
├── data/
│   ├── acquisition/          # San Jose tile client, CSJ Streets + LIDAR pull (all -> EPSG:4326)
│   └── ground_truth/         # rasterization: street geometry (+ widths) -> panoptic label maps
├── geometry/
│   └── local_frame.py        # WGS84 <-> local ENU conversions, used by every metric operation
├── trajectory/
│   ├── trajectory_set.py     # T, t_p, x_0, RNP tube model
│   └── manifest_builder.py   # offline: trajectory windows -> precomputed landmark manifests
├── segmentation/
│   ├── train_mask2former.py
│   ├── infer.py
│   └── confusion_matrix.py
├── scene_graph/
│   └── slice_builder.py      # per-timestep: predict -> possible roads (manifest lookup) -> match
├── causal_model/
│   ├── slice_dag_spec.py     # static per-slice DAG structure
│   ├── fit_gcm.py            # DoWhy-GCM mechanism fitting (slice-local)
│   └── filter_loop.py        # chains slices: x(t-1) evidence in, x(t) MAP out, feeds x(t+1)
├── baseline_slam/
│   └── ...
└── eval/
    └── compare_metrics.py
```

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
│   ├── reproject.py       # warp fetched imagery tiles from EPSG:3857 to EPSG:4326 (rasterio)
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

`scene_graph/`, `causal_model/`, `baseline_slam/` and `eval/` remain
unimplemented (Phase 3+); `segmentation/` is the Phase 2 note further below.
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
(`width`/`height`/`transform`) as explicit arguments, read by the caller from
an already-fetched, already-reprojected imagery GeoTIFF, and `streets` as an
in-memory `StreetSegment` list from an archived GeoJSON pull - the same "pin
to an archived snapshot, don't re-query the weekly-refreshed live layer"
reasoning `csnav.trajectory.manifest_builder.StaticStreetsSource` already
applies. This keeps rasterization easily testable (a synthetic transform and
segment list, no network or raster file needed) and guarantees
pixel-for-pixel alignment with whatever imagery a training loader actually
reads, rather than reconstructing a transform that could drift from it.
Tiles to rasterize can come from a full AOI-wide scan of an already-fetched
imagery directory (the default - what Mask2Former training needs) or be
restricted to one pinned `ManifestBundle`'s tiles (`--manifest`, for a
narrower regional-sensitivity check). See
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

---

## 7. Software architecture — UML class diagram

The class diagram below mirrors the repo/module structure in §6: acquisition and ground-truth
classes on one side, trajectory/manifest classes feeding the scene graph, segmentation feeding
both ground truth and the scene graph's matching step, and the causal model's `FilterLoop`
orchestrating `SliceBuilder` and `GCMFitter` per slice before handing off to evaluation.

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
class GroundTruthBuilder {
  +rasterize(streets, tile, width, height, transform) PanopticLabel
}
class LocalFrame {
  +float origin_lat
  +float origin_lon
  +to_enu(lat, lon) Point
  +to_wgs84(x, y) LatLon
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
}
class TrajectorySet {
  +List trajectories
  +Trajectory primary
  +Waypoint x0
}
class TubeModel {
  +float radius
  +contains(state, trajectory) bool
}
class ManifestBuilder {
  +build(trajectory, tube_model) LandmarkManifest
}
class LandmarkManifest {
  +str window_id
  +List candidate_roads
  +query(fov) List
}
class SplitManifest {
  +spatial_split_for_bounds(bounds, cfg) str
  +eval_strata(record) List
}
class Mask2FormerModel {
  +train(labels)
  +infer(image) PanopticResult
}
class PanopticResult {
  +List instances
  +Map confidence_map
}
class ConfusionMatrix {
  +from_validation(preds, truth)
  +noise_prior(class_name) Distribution
  +bootstrap(n) Intervals
}
class NoisePriors {
  +str scale_stratum
  +kernel(class_name, stratum) DetectionKernel
}
class SliceBuilder {
  +predict(x_prev, trajectory) State
  +lookup_roads(fov, manifest) List
  +match(detections, roads) Likelihood
}
class SliceDAGSpec {
  +to_networkx() DiGraph
}
class GCMFitter {
  +fit(dag_spec, training_slices)
  +map_query(evidence) State
}
class FilterLoop {
  +run(trajectory_set, lidar_client) List
}
class PosteriorState {
  +State x_t
  +float integrity_risk
  +float timestamp
}
class SlamBaseline {
  +run(imagery_sequence) List
}
class MetricsComparator {
  +compare(scm_results, slam_results) Report
}
TrajectorySet "1" *-- "*" Trajectory
Trajectory "1" *-- "*" Waypoint
ArcGISFeatureLayerClient <|-- CSJStreetsClient
ArcGISFeatureLayerClient <|-- CSJIntersectionsClient
ManifestBuilder ..> CSJStreetsClient : uses
ManifestBuilder ..> LocalFrame : uses
ManifestBuilder ..> TubeModel : uses
ManifestBuilder --> LandmarkManifest : creates
GroundTruthBuilder ..> LocalFrame : uses
ArcGISCatalog ..> ArcGISTileClient : resolves service URL for
ArcGISCatalog ..> CSJStreetsClient : resolves layer URL for
Mask2FormerModel ..> GroundTruthBuilder : trained on
Mask2FormerModel ..> SplitManifest : train/val/hold-out tiles
Mask2FormerModel --> PanopticResult : produces
Mask2FormerModel --> ConfusionMatrix : produces
ConfusionMatrix --> NoisePriors : posteriors + CIs
SliceBuilder ..> LandmarkManifest : queries
SliceBuilder ..> Mask2FormerModel : infers via
SliceBuilder ..> LocalFrame : uses
SliceBuilder ..> LidarElevationClient : AGL correction
FilterLoop ..> SliceBuilder : orchestrates
FilterLoop ..> GCMFitter : MAP query per slice
FilterLoop --> PosteriorState : produces sequence
GCMFitter ..> SliceDAGSpec : fits mechanisms
GCMFitter ..> NoisePriors : exogenous noise
MetricsComparator ..> FilterLoop : consumes
MetricsComparator ..> SlamBaseline : consumes
```

This block renders natively on GitHub/GitLab and in most Markdown viewers that support Mermaid.
If viewing in a renderer without Mermaid support, paste the code block into the
[Mermaid Live Editor](https://mermaid.live) to view it.

---

## 8. Assumptions locked in / remaining items

**Resolved:**
- **Tube radius:** constant, set prior to flight, independent of landmark geometry. Variable/segment-dependent radii deferred to a later iteration.
- **Manifest staleness:** pinned per flight-planning cycle; not rebuilt against CSJ Streets' weekly refresh mid-cycle.
- **LIDAR vintage:** confirmed recent enough for use as-is against current imagery/street conditions.
- **Slice window granularity:** a sensitivity study is planned (per the original methodology's sensitivity-study step) but not expected to be a significant risk.
- **Predict x(t) mechanism:** deterministic, not fitted — initially a constant-velocity waypoint-fitting function along the active trajectory/transition path. Implement as a custom deterministic mechanism in DoWhy-GCM's framework rather than a statistically fit one; swapping in a more expressive kinematics model later only touches this one node.

- **Segmentation hold-out protocol (Phase 2):** Mask2Former is trained across imagery vintages with whole vintages held out (2026 + 2016 by default) *and* a spatial block split shared by every vintage; the noise priors are fitted on hold-out-vintage x spatial-test tiles. See `docs/phase2_segmentation.md`.

**Still worth tracking as the implementation proceeds:**
- The tube radius itself is intentionally left unfixed — it will be explored as a function of concept of operations, altitude, and similar factors, rather than pinned to a single value now. The architecture should treat it as a **configurable input** to the manifest builder and containment check (a parameter passed in per trajectory/CONOPS, not a constant baked into the pipeline), so that sweeping different radii later — including a future sensitivity study on integrity risk vs. tube radius — doesn't require touching the manifest-building or DAG logic, only the parameter value supplied to it.
- Whether the transition-corridor tube (between trajectories, or back to `x_0`) should share whatever radius is chosen for the primary trajectory or be treated as its own case once that logic is implemented.
- The Phase 2 noise priors are measured at native imagery-tile scale (~6 cm/px) and against CSJ-derived proxy labels paired with *current* streets for every vintage. Before Phase 3 relies on them as final: add altitude/GSD strata (mosaic + resample to flight GSD), and resolve historic street snapshots for older vintages (or restrict training to recent ones) - see `docs/phase2_segmentation.md`'s "Risks and open items".
