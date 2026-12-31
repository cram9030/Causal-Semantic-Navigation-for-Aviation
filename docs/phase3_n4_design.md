# N4 design: causal diagram, occlusion, traceability

**Status (2026-12-24), revision 3.** Decided: §1. Built: the N4/N5 solver with occlusion as a
hidden state and a choice of algorithm (§4), the tile-overlap setting and the labelling of road
pieces (§5). The solver's mechanisms are hand-set until the calibration rerun; the integrity
flag and the DoWhy-GCM fits are not built. Traceability is built (§6). Symbols follow the Phase 3
plan §6.1. "The screenshot" is the V5 map of calibration block 101726_42311, current vintage;
the test fixture `skewed_cross` is the same block.

## 1. Decisions

| # | Decision | Outcome |
|---|---|---|
| 1 | What is a landmark? | **One CSJ row (`OBJECTID`)**, so row lengths and `FOCWIDTH` changes can be used |
| 2 | May a clean but incomplete stretch set position? | **Yes** |
| 3 | Solve for IDs and position together, or N4 then N5? | **Both, as a setting**: `causal_model.solver.mode` (§4) |
| 4 | Overlapping tiles, and correct labelling of pieces, before fitting | **Yes, as DVC settings.** Built (§5); the rerun is still to do |
| 5 | Is occlusion noise, or something to solve for? | **A hidden state of every CSJ row**, solved with the IDs (§3) |

Also settled:
- **Object Presence is the identity node.** Revision 1 said the proposed diagram had no
  identity; that was a misreading.
- **One node stands for n copies**, one per object.
- **The state follows a Kalman filter**: a predict step and an update step (§2).
- **Which roads are in a slice** follows from that slice's FOV. Revision 1 listed N Market
  St as missing from the example; it was outside the FOV of the slice described.

## 2. Causal diagram

The proposed diagram with the state split into predict and update, and noise on every
measured quantity.

<!-- slice-dag -->
```mermaid
flowchart TD
  prev([Updated State, slice t-1])
  pred([Predicted State])
  noise_x[Motion Noise]
  xprev(x_t-1)
  x(x_t)
  attitude(Attitude, ground height)
  FoV(FoV_t)
  segment(CSJ Row)
  cause[Trees, paint, lean]
  occ(Occlusion of the row)
  Image(Image)
  noise_L[Label Noise]
  Label([Label])
  hat_FoV([FoV Estimate])
  occ_hat([Occlusion State])
  presence([Object Presence])
  loc(Centerline)
  FoC(Face of Curb Distance)
  bearing(Bearing)
  inter(Intersection)
  radius(Intersection Radius)
  legs(Number of Legs)
  center(Intersection Center)
  noise_loc[Localization Noise]
  noise_FoC[FoC Noise]
  noise_bearing[Bearing Noise]
  noise_center[Center Noise]
  noise_radius[Radius Noise]
  noise_legs[Legs Noise]
  loc_hat([Centerline Estimate])
  FoC_hat([FoC Estimate])
  bearing_hat([Bearing Estimate])
  center_hat([Center Estimate])
  radius_hat([Radius Estimate])
  legs_hat([Number of Legs Estimate])
  upd([Updated State, slice t])
  meas{{"for every estimate: Label, Object Presence, Predicted State"}}
  prev --> pred
  xprev --> x
  noise_x --> x
  x --> FoV
  attitude --> FoV
  FoV --> Image
  segment --> Image
  cause --> occ
  occ --> Image
  Image --> Label
  noise_L --> Label
  pred --> hat_FoV
  attitude --> hat_FoV
  hat_FoV --> presence
  segment --> presence
  Label --> presence
  segment --> occ_hat
  hat_FoV --> occ_hat
  occ_hat --> presence
  segment --> loc
  segment --> FoC
  segment --> bearing
  segment --> inter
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
  pred --> upd
  Label --> meas
  presence --> meas
  pred --> meas
  meas --> loc_hat & FoC_hat & bearing_hat & center_hat & radius_hat & legs_hat
  classDef noise fill:#eeeeee,stroke:#777777,color:#000
  class noise_x,cause,noise_L,noise_loc,noise_FoC,noise_bearing,noise_center,noise_radius,noise_legs noise
  classDef state fill:#dff0d8,stroke:#3c763d,color:#000
  class prev,pred,upd state
  classDef hidden fill:#fff3cd,stroke:#997404,color:#000
  class x,occ hidden
```

Rounded boxes are the world (yellow: hidden, solved for), stadium shapes are what the software
computes (green: the position), grey is noise.
The graph has no cycles: arrows are causes, and inference runs against them, so a measured
bearing, leg count or missing road still changes Object Presence and the Occlusion State. The
hexagon is only a drawing aid: it stands for its three inputs going to each of the six
estimates.

**Additions to the proposed diagram, and why:**

| Edge or node | Reason |
|---|---|
| Predict and update | x̂(t\|t-1) sets the FOV estimate, x̂(t\|t) is the answer. As one node the graph has a loop: state → FOV → presence → state |
| Object Presence → every estimate | Presence says which mask belongs to which row. Without the edge, nothing says which mask Sharks Way's width is measured on |
| Bearing → identity only | Attitude is known, so a road's bearing says which road it is but nothing about where the aircraft is |
| Predicted State → every estimate in meters | Pixels become meters through the predicted height, so one height error scales all widths together |
| Occlusion, and its estimate | A hidden state per row (§3). It explains "present, but in pieces", and separates a road that is hidden from a road that is not there |
| FoC → Radius | The label disc is drawn with half the widest road's width, so radius adds nothing beyond width. It is shown but not counted as evidence |

**Kalman form.** Predict is N1. The update solves the Phase 3 plan's J_θ by Gauss-Newton,
which is an iterated extended Kalman update. One choice is open (§8): r3 resets the
predicted covariance to the tube every slice, while a textbook filter would carry
P(t-1|t-1) forward.

## 3. Object Presence with CSJ rows

For every CSJ row in the estimated FOV, Object Presence holds one of:
- **not detected**;
- **detected**, with the detections that show it and which stretch of the row each covers;
- **in pieces**, with its pieces.

**One detection can show several rows.** The labels merge touching rows of one street with
the same width, so the network learns to draw them as one ribbon: W St John St is rows
29244 and 69100, one detection. Presence therefore splits a detection along its length at
the manifest's row boundaries, and each row gets its own stretch, widths and length. Row
boundaries come from the pinned manifest and the hypothesis being tested, never from the
image.

**What rows buy.** N San Pedro St goes from 48.4 ft (30209) to 21.1 ft (30207) at the
junction, so the two are told apart by width. Seeing *where* the width changes would also
fix the position along the road, which a centerline alone never does. That measurement is
not built yet; today a detection's length only limits which rows it can lie on. Between two rows of equal width nothing is visible, so the
split of W St John St adds bookkeeping but no evidence.

### Occlusion as a hidden state

Each row in view has a hidden state O_k:

| State | What the segmenter tends to show |
|---|---|
| `clear` | the whole visible row, cleanly |
| `partial` | pieces, perhaps with one clean stretch |
| `hidden` | nothing |

The model has P(O_k), P(what is seen of the row | O_k) and the number of pieces expected in
each state. The solver returns P(O_k | everything measured) for every row. Label noise stays
separate: a `clear` road the network simply missed. Two uses:
- a missing road counts little against a match when the row is probably hidden, and more
  when it should be clear;
- the state can be carried to the next slice by the filter loop, since a tree that hides a
  road now probably still hides it a second later. Not built.

Occlusion never moves the position by itself: pieces change the IDs' probabilities only.

## 4. Solving the model (decision 3)

`causal_model.solver.mode` picks the algorithm. Both use the same candidates, mechanisms,
occlusion states and search over sets of CSJ IDs.

| | `two_stage` | `joint` |
|---|---|---|
| N4 | Matches detections to the manifest. Each detection's position is judged against the *prediction*, on its own | Scores each set of IDs with one true position shared by all its roads |
| N5 | Commits to the best set and solves the factor graph for position | The same factor graph, already solved for each set |
| Probability of the IDs | From N4 alone: agreement between roads is not used | The model's full posterior |

In both, position enters each probability once. (Plan §6.5-§6.6 multiplied N4's result by N5's
fit, which used it twice.)

**Steps**, in `causal_model/association.py`:
1. Junctions, then roads from longest to shortest, are matched to candidates. The most
   promising `beam_width` partial sets are kept at each step.
2. `localization.fuse` solves position for each complete set: the prior, each centerline
   offset, junction center and width together. On flat ground this is an exact Kalman update.
3. Bearing, leg count and the junctions a road touches are scored.
4. For every row in view, the hidden occlusion state is summed out, and unmatched detections
   are scored as pieces of a row or as false positives.
5. The sets' probabilities are normalized. The best set gives the state and P_CA.

The joint result is tested against a brute-force sum over a grid of true positions, every set
of IDs and every occlusion state: IDs agree within 0.01 and occlusion within 0.02.

### 4.1 What the two algorithms do

**One occluded road** (the toy scene in `tests/causal_model/test_association.py`: two clean
roads, one of which fits three parallel rows 30 m apart, and an occluded third road seen as
two pieces):

| | P(right IDs), pieces ignored or absent | P(right IDs), with the pieces | P(third road is `partial`) |
|---|---|---|---|
| `joint` | 0.50 | **0.99** | 0.99 |
| `two_stage` | 0.50 | 0.50 | 0.93 |

An occluded road helps only if its pieces are compared with the position the *other* roads
imply. `two_stage` compares them with the prediction, which is uncertain by tens of meters.

**Simulated slices** (real extraction on rendered frames; streets 60 m apart, five street
widths, no junction detections, prediction off by up to 58 m; 5 slices per row):

| Roads broken up | Algorithm | Position error, median | Detections given the right CSJ rows | Mean P_CA |
|---|---|---|---|---|
| half | `joint` | 0.01 m | 67 of 67 | 0.88 |
| half | `two_stage` | 0.01 m | 37 of 67 | 0.32 |
| nine in ten | `joint` | 0.01 m | 79 of 79 | 1.00 |
| nine in ten | `two_stage` | 0.01 m | 43 of 79 | 0.39 |

- `two_stage` finds the right street, so its position is right. It often names the wrong
  *block* of that street, because only the other roads say how far along the aircraft is.
- Masks here are perfect apart from the holes, so centimeter errors are not a forecast.
- With identical streets every 60 m, both algorithms put 3 of 5 slices one block off. Such a
  scene looks the same from both places, so no solver can fix it.
- A slice takes 1 to 7 s here in Python, slightly less for `joint`. That is not real time.

### 4.2 The occlusion prior

P(state) of a CSJ row is measured, by recorded curb-to-curb width: the pooled rates of
`occlusion_summary.json` ([`occlusion_labeling.md`](occlusion_labeling.md)), copied into
`causal_model.mechanisms.occlusion_prior`. A test fails when the two differ, so new labels
cannot be forgotten. A row with no recorded width counts as narrow.

| Recorded width | clear | partial | hidden |
|---|---|---|---|
| under 12.5 m | 0.42 | 0.57 | 0.01 |
| 12.5 to 18.5 m | 0.41 | 0.56 | 0.03 |
| 18.5 m and up | 0.73 | 0.26 | 0.01 |
| *before, every width* | *0.60* | *0.25* | *0.15* |

**What it changed** (same slices, before and after):

| | Before | After |
|---|---|---|
| 72 simulated slices (24 each with none, half and all roads broken up), `joint`: detections given the right rows | 453 of 453 | 453 of 453 |
| The same, `two_stage` | 359 of 453 | 357 of 453 |
| 36 slices over real tiles (12 each), both algorithms: IDs right | 45 of 45 | 45 of 45 |
| Median position error of every group above | | the same |
| Toy scene, third road leaves no detection at all | 77 % hidden, 14 % partial | 12 % hidden, 73 % partial |

So the answers do not depend on this prior in these scenes; the reported occlusion does.

**The states and the outcomes do not yet mean the same thing.** `outcomes` and `piece_rate`
are still set by hand, for a partial road that is badly broken up: seen whole 10 % of the
time, not at all 45 %. The labels call 15 to 75 % covered `partial`, which includes a street
whose only cover is parked cars. The network may well see those whole. Until P(seen | state) is
measured by running it on the labeled windows, the solver probably finds missing roads too
easy to explain. With 4 hidden rows among about 470, the labels cannot supply `hidden`'s
outcomes; those stay set by hand.

### 4.3 "Clean", and the setting that controls it

A detection is **clean** for a row when all of these hold. All but the width check use
numbers Stage A already reports.

```yaml
causal_model:
  solver:
    mode: joint                # joint | two_stage
    occluded_roads: support    # support | ignore | localize
    clean:
      min_length_widths: 1.5   # visible length / road width
      min_width_samples: 5
      max_width_iqr: 0.25      # spread of the measured widths / median: Stage A's occlusion flag
      reject_poor_fit: true    # Stage A's poor-fit flag
      max_width_error: 0.25    # |measured / FOCWIDTH - 1|, against the row being tested
```

| `occluded_roads` | Detections that are not clean |
|---|---|
| `support` | affect the weights, never the position |
| `ignore` | dropped |
| `localize` | treated like clean ones: **the effect is off** |

Running all three through DVC measures what the effect is worth.

**Where the thresholds come from.** 276 pieces cut from the true masks of four real
windows, by removing whole tiles and round tree crowns. 12 pass every check; all 12 have a
centerline offset of 0.10 m or less and a bearing error under 7°. Over the pieces that fail
a check other than width, the median offset is 4.2 m. Without the width check 5 more pass,
all cut along their length to about half the road's width or less, with offsets of 1 to
7.5 m. These are ideal masks, so the values are starting points to revisit after the rerun.

**A warning for decision 2.** In the screenshot, the Sharks Way and W St John St detections
look clean but lie about 2-3 m north of the CSJ line (read off the image). The localization
noise has to be fitted on such stretches, or P_CA will be too confident.

### 4.4 Measuring the other noise values

**Where.** On the hand-labeled windows, not in `calibrate_features`. That stage covers the 1 km
dev area: 6 usable windows per vintage, so about 33 measurable roads and 4 matched junctions
over the two hold-out vintages. The labeled windows are the same two vintages on spatial-test
ground, about 140 of them, and the occlusion of every row in them is known.

```bash
uv run dvc repro measure_noise     # runs predict_labeled_windows first, the only GPU step
```

`predict_labeled_windows` saves the masks (DVC keeps them), so a change to Stage A or to what is
measured never needs the network again. `measure_noise` writes raw measurements to
`out/phase3/noise/` (git keeps them), at `native_6cm`:

| Mechanism | Columns to fit it on |
|---|---|
| `outcomes`, `piece_rate` | `rows.csv`: each CSJ row's labeled `state`, and `covered_m` of every detection on it; clean or not from `roads.csv` |
| `localization_sigma_m`, `bearing_sigma_deg` | `roads.csv`: `offset_m`, `bearing_error_deg`, signed, at the detection's middle, where the solver measures |
| `piece_sigma_m` | the same `offset_m`, for detections that are not clean |
| `width_rel_sigma` | `width_rel_error`, `width_p75_rel_error` |
| `center_sigma_m`, `legs_exact`, `junction_detect` | `junctions.csv`: `east_error_m`, `north_error_m`, `legs` and `true_legs`, `status` |
| `fp_road_per_m2`, `fp_junction_per_m2` | `false_positive` lines over `windows.csv`'s `area_m2` |

- **No rule for "clean" is built in.** The tables hold the numbers `CleanRule` tests, so the fit
  applies the solver's own rule, and other thresholds can be tried.
- **Map errors.** `segment_id` names the CSJ road, so one road can be compared across the two
  vintages: an offset it has in both is the map's, not the segmenter's. Rows the labels mark as
  drawn in the wrong place carry `mismatch` and `shift_m`.
- **Uncertainty.** `key` names the window; resample windows, not lines.
- Lines with `source` `gt` are Stage A on the true mask: the extractor's own error. It is not
  always zero: Post St has a kink in CSJ that a smooth curve cuts, which reads as 2.6°.

`mechanisms.min_visible_m`, `whole_coverage`, `end_tolerance_m`, `topology_penalty` and
`width_range_m` stay settings; nothing here measures them.

**First results** (144 windows, 3.3 km2, `native_6cm`; the network trained on the 1 km dev area).
Exploratory numbers with the solver's clean rule, not yet fits:

| | Hand-set now | Measured |
|---|---|---|
| Clear road with no clean detection | 0.03 | 0.84 (90 % interval 0.80-0.88) |
| Partly covered road with no clean detection | 0.45 | 0.74 (0.67-0.81) |
| Junction found and matched | 0.6 | 0.13 (16 of 125) |
| False roads per m2, any shape | 5.0e-5 | 1.1e-4 |
| Offset of a clean detection | sd 1.0 m | median error 0.24 m, 90 % within 1.1 m, worst 9.6 m |

- **The misses are the network's, not occlusion.** Clear roads are seen no better than partly
  covered ones. What matters is distance from the training ground: 62 % of roads have no clean
  detection within 1.5 km of it and 87 % beyond 2.5 km, and the effect holds with occlusion, width
  and vintage accounted for (logistic regression, windows clustered, p = 0.001).
- **Clean detections are precise but heavy-tailed.** A normal distribution fits them badly; a
  Student-t fits far better.
- **Do not fit these into `mechanisms` for this network.** With 84 % misses on clear roads,
  seeing nothing says almost nothing about occlusion. Widen the training ground, retrain, then
  measure again with the same two stages.
- The first tables have `poly_degree` 0 for every piece and false positive, a recording error
  since fixed; `length_m` is filled exactly when a centerline was fitted.

### 4.5 Noise sets: expert against measured

A **noise set** is one value for every noise mechanism. `params.yaml` names them and picks the
ones to run; the solver, the clean rule and the occlusion prior are shared by all:

```yaml
causal_model:
  noise_sets:
    use: [expert, measured]    # the first is the one the page opens on; at most three
    expert: {...}              # first estimates by hand
    measured: out/phase3/noise/measured.json   # written by fit_noise
```

`solve_slices` flies every set through the same frames, each in its own chain, and the slice
inspector compares them. A set must give every value: a gap is an error, never filled from
another set. To try other estimates, copy `expert` under a new name and add it to `use`.

`fit_noise` turns the tables of §4.4 into the `measured` set and records how many measurements
each value rests on. Probabilities are shares; a spread is that of the normal distribution with
90 % of the errors in the same range.

**What the comparison means today.** The simulated segmenter is nearly perfect apart from tree
crowns, so it makes neither set's errors. The comparison shows how the values steer the solver,
not which set is right.

## 5. Why roads break at tile edges

**What the screenshot shows.** Mask cuts fall on x = 702, 802, 1004, 1204 and y = 208, 308,
508, 609, 710, 809. The window is 10 × 10 imagery tiles, and its tile grid predicts each of
those lines within 1 px. Trees and paint do not know where the tiles are.

**How it happens:**
1. The network never sees the window. `calibrate_features` ran it on each 256 px tile
   separately, about 15 m of ground, as it was trained. Neighbouring tiles share nothing.
2. In each tile it proposes whole objects, each with one confidence score. An object is
   kept if its score is at least 0.5 (`score_thresh`), or dropped **with all its pixels**.
3. So the decision is all or nothing per tile. A road scoring 0.55 in one tile and 0.45 in
   the next is fully drawn in the first and absent from the second. The mask stops in a
   straight line exactly at the shared edge.
4. Scores swing between tiles because 15 m is little context. W St John St is 16.5 m wide,
   wider than a tile, so a tile in its middle can be plain asphalt with no curb in sight:
   it could be a parking lot. A tile where trees cover half of a 6.4 m road has little to
   go on either.
5. Joining across seams (`merge_seam_instances`) only links pieces that touch. It cannot
   restore a tile that came back empty.

Steps 1, 2, 3 and 5 are how the code works. Step 4 is the likely reason for the score
swings, not yet measured. Real occlusion and tiling also combine: trees over San Pedro
lower the score, and the tile then turns a partly hidden road into a missing one.

**Built: `causal_model.calibration` settings**

| Setting | Value | Effect |
|---|---|---|
| `tile_overlap` | 0.5 | The network runs on tile-sized crops at half-tile steps, so an interior pixel is seen by four crops. 0 is the old behaviour. About 4 times the inference |
| `min_vote` | 0.5 | Share of those crops that must agree. One crop that drops the road is outvoted |
| `piece_min_inside` | 0.5 | A prediction with half its own pixels inside a true road is a `piece` of it, not a false positive. `null` turns it off |

Crops stay tile-sized because the network was trained at that scale only. Larger crops would
give more context but need retraining to be a fair test.

**What the rerun reports** in `width_summary.json`:
- `tile_seams`: how often a road breaks at tile seams, and at control lines inside tiles.
  Equal rates mean occlusion; an excess at the seams is the tiling;
- road counts with `piece` apart from `false_positive`, and `in_pieces` apart from
  `missed`. This splits the 531 unmatched pieces of the last run.

Running once with `tile_overlap: 0.0` first gives the size of the tiling effect. The code is
tested with stand-in models only: the checkpoint and imagery are not available where it was
written.

**Fitting data.** `Mask2FormerSource` still gives a piece the identity "false positive"
(IoU ≥ 0.5 with the whole road; 102 of 106 test pieces fail it). It moves to the same rule
(`features.containing_instances`) in step 6.4, or N4 would learn to ignore occluded roads.

## 6. Traceability

Built, as DVC stage `solve_slices` -> `out/phase3/slices/`:

1. **`SLICE_DAG`** (`causal_model/slice_dag_spec.py`) holds the diagram of §2 once: node, kind,
   mechanism, whether it has a copy per CSJ row, and edges. The Mermaid blocks here and in the
   README are generated from it; a test fails if they differ.
2. **`trace_slice`** (`causal_model/trace.py`) writes one solved slice onto the diagram: each
   value sits under its node's id, per CSJ row where the node is. One JSON line per slice and
   solver in `traces.jsonl`. It holds no truth.
3. **The slice inspector** (`viz/slice_inspector.py`, `inspector.html`) covers V1, V11 and the
   error part of V8:
   - the error distribution, as one clickable dot per slice, as a cumulative curve for the
     prediction and each solver, and along the flight; horizontal, along-track, cross-track or height;
   - for the chosen slice: the frame with its detections and the map as seen from the predicted,
     updated and true states; every CSJ row with its Object Presence and occlusion state; the
     diagram with each node's value for the chosen row, its causes and what it causes; the
     competing sets of IDs with the terms of their probability; every detection against the truth.
4. **Scoring** (`sim/slice_scoring.py`) is the only place the truth meets the answer.

Slices are solved in a chain (`causal_model/filter_loop.py`): each prediction starts from the
previous slice's answer. The chain holds no state of its own, so slices affect each other only
through the state between them; tests check that a later frame cannot change an earlier slice,
and that a slice handed the same state gives the same answer however it was reached. On the page,
"Updated State, slice t-1" opens the slice that computed it. `chain: false` goes back to the
simulator's stored predictions, which start from the previous *true* state. Integrity (rest of
V8) is not built. Neither is removing one road and
solving again from the page, which needs the solver in the browser or precomputed runs.

**DoWhy-GCM** holds and fits the diagram for one (detection, row) pair. DoWhy 0.14 samples
from interventions but has no function for the density of an observation, so likelihoods
come from our own mechanism densities and are checked against its samples.

## 7. Build order (replaces step 6 of the plan's §11)

| Step | Work | Status |
|---|---|---|
| 6.0 | Tile overlap, seam-break measure, piece labels | Code done, rerun to do |
| 6.1 | `SLICE_DAG`, Mermaid export, README block, `trace_slice` | Done |
| 6.2 | Split detections along CSJ rows | Done in the solver, for rows of one width |
| 6.3 | `clean` rule, `occluded_roads` setting, hidden occlusion state | Done. `sim.segmenters.OccludedSource` breaks roads up in any simulated source |
| 6.4 | Mechanism fits on `out/phase3/noise/` (§4.4), V3 | Measured once (§4.4); fits wait for a network trained on more ground |
| 6.5 | The solver, `joint` and `two_stage` | Done, with a measured occlusion prior (§4.2) and otherwise hand-set mechanisms. Integrity flag to do |
| 6.6 | Slice inspector and error distributions | Done (§6) |
| 6.7 | Filter loop, noise sets | Done. Integrity to do |

**Scale risk for 6.4.** The network resizes its input to 512 px. A tile is 15 m across (3 cm
per input pixel), a dev flight frame about 210 m (41 cm). Fits on Mask2Former flight frames
would mostly measure that 14× change, so start with the noisy oracle at break-up rates
measured on the calibration windows.

## 8. Open

1. **Predicted covariance.** Keep the tube reset (r3) or carry P(t-1|t-1) forward?
   Recommendation: keep the reset for now. The same tree hides the same road, and a wrong map
   record stays wrong, in every following slice. Carrying the covariance forward would count
   that one error as new evidence each time and make the filter overconfident.
2. **Junctions have no clean rule.** Found on the first chained run over a synthetic street grid:
   three streets cross within a few meters, their discs overlap, and the smallest disc's center
   is measured 4 m off. With `center_sigma_m` 1.5 the solver accepts it and the position moves by
   0.6 m; with 0.75 it rejects it. In the diagram, occlusion causes the road estimates but nothing
   similar causes the center estimate.
3. **N1 forgets the offset from the route.** It projects the previous state onto the trajectory
   (core decision 5), so a known 10 m offset to the side is dropped at every step and has to be
   found again. In the same run the prediction is 3.5 m off (median) and up to 20 m. The tube
   covers it; keeping the offset would make the prediction tighter.
4. **Not used yet:** detection scores, the place along a road where its width changes, and
   occlusion carried from one slice to the next.
