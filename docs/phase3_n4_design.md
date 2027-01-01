# N4 design: causal diagram, occlusion, traceability

**Status (2027-01-01), revision 4.** Decided: §1. Built: the N4/N5 solver with occlusion as a
hidden state and a choice of algorithm (§4; every formula is in
[`phase3_n4_math.md`](phase3_n4_math.md)), two sets of noise values, by hand and measured (§4.5), the
filter loop, traceability (§6), the tile-overlap setting and the labelling of road pieces (§5). It has
flown 72 simulated slices on the trained network's own masks (§6.1). **This solver is not a structural causal model:** the diagram of §2 is
drawn, not solved. [`phase3_scm_plan.md`](phase3_scm_plan.md) plans its replacement. After that comes N5 as a factor graph (§8,
item 5); the integrity flag and the DoWhy-GCM fits are not built. Symbols follow the Phase 3
plan §6.1. "The screenshot" is the V5 map of calibration block 101726_42311, current vintage;
the test fixture `skewed_cross` is the same block.

## 1. Decisions

| # | Decision | Outcome |
|---|---|---|
| 1 | What is a landmark? | **One CSJ row (`OBJECTID`)**, so row lengths and `FOCWIDTH` changes can be used |
| 2 | May a clean but incomplete stretch set position? | **Yes** |
| 3 | Solve for IDs and position together, or N4 then N5? | **Both, as a setting**: `causal_model.solver.mode` (§4) |
| 4 | Overlapping tiles, and correct labelling of pieces, before fitting | **Yes, as DVC settings.** Built and rerun (§5) |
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

The three frames hold one copy per street, per CSJ row and per intersection. Rounded boxes are the world (yellow: hidden, solved for), stadium shapes are what the software
computes (green: the position), grey is noise.
The graph has no cycles: arrows are causes, and inference runs against them, so a measured
bearing, leg count or missing road still changes Object Presence and the Occlusion State. A
hexagon is only a drawing aid: it stands for its three inputs going to each estimate below it.

**Additions to the proposed diagram, and why:**

| Edge or node | Reason |
|---|---|
| Predict and update | x̂(t\|t-1) sets the FOV estimate, x̂(t\|t) is the answer. As one node the graph has a loop: state → FOV → presence → state |
| Object Presence → every estimate | Presence says which mask belongs to which row. Without the edge, nothing says which mask Sharks Way's width is measured on |
| Bearing → identity only | Attitude is known, so a road's bearing says which road it is but nothing about where the aircraft is |
| Predicted State → every estimate in meters | Pixels become meters through the predicted height, so one height error scales all widths together |
| Street → CSJ Row, and Street Condition | The proposed diagram had Street as the cause of its rows. The condition is what its rows share, so seeing one row raises the confidence in the others (§3) |
| Previous occlusion and Occlusion Change | A row hidden now is probably still hidden a second later. The noise input is how likely that is to have changed (§3) |
| Row Occlusion → Intersection Occlusion | A disc is covered by what covers its roads. This is the path by which evidence on one row reaches rows of other streets (§3) |
| Occlusion, and its estimate | A hidden state per row (§3). It explains "present, but in pieces", and separates a road that is hidden from a road that is not there |
| FoC → Radius | The label disc is drawn with half the widest road's width, so radius adds nothing beyond width. It is shown but not counted as evidence |

**Kalman form.** Predict is N1: the previous estimate plus planned velocity times elapsed time.
The update is a Kalman update of this slice alone, repeated once where roads curve. That is a
stand-in for N5's factor graph (§8, item 5). One choice is open (§8, item 1): the predicted
covariance is reset to the tube every slice, while a textbook filter would carry P(t-1|t-1)
forward.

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
| absent, shown as "not there" | nothing: the row is not there as the map says |

The model has P(O_k), P(what is seen of the row | O_k) and the number of pieces expected in
each state. The solver returns P(O_k | everything measured) for every row. Label noise stays
separate: a `clear` road the network simply missed. Two uses:
- a missing road counts little against a match when the row is probably hidden, and more
  when it should be clear;
- the state is carried to the next slice, since a tree that hides a road now probably still
  hides it a second later. Whether a row is there does not change between slices. `mechanisms.occlusion_change_per_s` is the probability that a row's
  state is drawn afresh within one second. Nothing measures it yet; the value is a first estimate.

**A street links its rows.** Each street has a hidden condition with the same four states. A row is
in the state of its street with probability `row_follows_street`, else in one of its own. So for a
row that was not detected:
- if another row of its street was, it is more likely to be there, and as visible as that one;
- if none of them was, it is less likely to be there;
- both are carried on, so a row that enters the view later starts from what is known of its street.

In the hand labels, a row is clear in 61 % of the cases where another row of its street is, and in
36 % where that one is not (163 pairs; rows of different streets in one window: 53 % and 36 %, 755
pairs). That gives `row_follows_street` = 0.51. `absent_rate` is 1 %: 4 of 559 rows were marked "not
there". The effect on whether a row is there is therefore small, because the map is right 99 % of the
time to begin with. On 49 simulated grid slices, with holes cut
into the roads artificially, it changed no CSJ ID and no position; the largest
change was a missed row going from 93.4 % to 99.7 % likely to be there. It never moves the position
of a set of IDs.

**Intersections have the first three states**, and no threshold of their own. An intersection is
covered like one of its rows with probability `junction_follows_rows`, and at least as much as
other discs overlap it on the map. The state gives the chance of seeing the disc whole, in part or
not at all, and a disc seen in part measures its center badly. So whether a center can be trusted
is solved for, together with the rows, instead of being a rule.

**Partial detections.** Each is a piece of some row or false, with probabilities that are solved
for and shown. It raises the probability of the row under it being partial, which changes what is
expected of that row's intersections and so of the rows that meet there. The steps are in
[`phase3_n4_math.md`](phase3_n4_math.md) §7-§8.

Occlusion never moves the position by itself: pieces change the IDs' probabilities only.

## 4. Solving the model (decision 3)

`causal_model.solver.mode` picks the algorithm. Both use the same candidates, mechanisms,
occlusion states and search over sets of CSJ IDs.

| | `two_stage` | `joint` |
|---|---|---|
| N4 | Matches detections to the manifest. Each detection's position is judged against the *prediction*, on its own | Scores each set of IDs with one true position shared by all its roads |
| N5 | Commits to the best set and solves position with a Kalman update (§8, item 5) | The same update, already done for each set |
| Probability of the IDs | From N4 alone: agreement between roads is not used | The model's full posterior |

In both, position enters each probability once. (Plan §6.5-§6.6 multiplied N4's result by N5's
fit, which used it twice.)

**Steps** of `solve_slice` (`causal_model/association.py`): step 1 is `hypothesis_search.py`, steps 2 to 4
`hypothesis_score.py`.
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

**The states and the outcomes do not yet mean the same thing.** In the `expert` set,
`outcomes` and `piece_rate` are set by hand, for a partial road that is badly broken up: seen whole 10 % of the
time, not at all 45 %. The labels call 15 to 75 % covered `partial`, which includes a street
whose only cover is parked cars. The network may well see those whole, and then
the solver finds missing roads too easy to explain. The `measured` set has P(seen | state) from the
labeled windows (§4.4), but there the network's own misses outweigh occlusion. With 4 hidden rows
among about 470, the labels say little about `hidden`: its values in `measured` rest on those 4.

### 4.3 "Clean", and the setting that controls it

This rule is for roads only; intersections have none (§3). It decides which detections may set
position, not which count as evidence. It lives in `CleanRule` (`causal_model/config.py`).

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
| `center_sigma_m`, `center_part_sigma_m`, `legs_exact`, `junction_outcomes`, `junction_follows_rows` | `junctions.csv` with the labeled states of the disc and its rows: `east_error_m`, `north_error_m`, `legs` and `true_legs`, `status` |
| `row_follows_street` | `rows.csv`: how much more often two rows of one street in a window have the same labeled state than two rows at random. Part of it is what all roads of a window share |
| `fp_road_per_m2`, `fp_junction_per_m2` | `false_positive` lines over `windows.csv`'s `area_m2` |

- **No rule for "clean" is built in.** The tables hold the numbers `CleanRule` tests, so the fit
  applies the solver's own rule, and other thresholds can be tried.
- **Map errors.** `segment_id` names the CSJ road, so one road can be compared across the two
  vintages: an offset it has in both is the map's, not the segmenter's. Rows the labels mark as
  drawn in the wrong place carry `mismatch` and `shift_m`.
- **Uncertainty.** `key` names the window; resample windows, not lines.
- Lines with `source` `gt` are Stage A on the true mask: the extractor's own error. It is not
  always zero: Post St has a kink in CSJ that a smooth curve cuts, which reads as 2.6°.

`mechanisms.min_visible_m`, `whole_coverage`, `end_tolerance_m`, `topology_penalty`,
`width_range_m`, `state_cutoffs`, `absent_rate` and `occlusion_change_per_s` stay settings; nothing here
fits them. The last needs the same road labeled at two times seconds apart, which still imagery cannot give.

**First results** (144 windows, 3.3 km2, `native_6cm`; the network trained on the 1 km dev area).
Exploratory numbers with the solver's clean rule, not yet fits:

| | `expert` (by hand) | Measured |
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

**What the comparison means today.** The masks are the network's own, so both sets meet the errors
they describe. But half of the ground under the flight is in the training blocks (§6), while
`measured` comes from windows that are not. §6.1 has the first results.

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

**Fitting data.** The network's masks over a flight (`sim.segmenters.SavedMasks`) use the same rule
(`feature_errors.match_predictions`): with IoU ≥ 0.5 against the whole road alone, 102 of 106 test
pieces would count as false positives.

## 6. Traceability

Built, as DVC stage `solve_slices` -> `out/phase3/slices/`:

1. **`SLICE_DAG`** (`causal_model/slice_dag_spec.py`) holds the diagram of §2 once: node, kind,
   mechanism, symbol, whether it has a copy per street, CSJ row or intersection, and edges. The Mermaid blocks here and in the
   README are generated from it; a test fails if they differ.
2. **`trace_slice`** (`causal_model/trace.py`) writes one solved slice onto the diagram: each
   value sits under its node's id, per street, CSJ row or intersection where the node is. One JSON line per slice and
   solver in `traces.jsonl`. It holds no truth.
3. **The slice inspector** (`viz/slice_inspector.py`, `inspector.html`) covers V1, V11 and the
   error part of V8:
   - the error distribution, as one clickable dot per slice, as a cumulative curve for the
     prediction and each solver, and along the flight; horizontal, along-track, cross-track or height;
   - lists to choose the slice, street, CSJ row and intersection, which stay in view while scrolling. An
     intersection stays chosen from slice to slice, found again by the rows that meet there;
   - for the chosen slice: the frame (zoom by wheel, pinch, double-click or buttons; drag to move) with its detections and the map as seen from the predicted,
     updated and true states; every CSJ row with its Object Presence and occlusion state;
   - the slices around it with their numbers, shaded on the error-along-the-flight chart, and what
     one hands to the next. Subscripts in the diagram are the actual slice, street, row and intersection;
   - which detections show which rows, which rows are one street, and which meet at which intersections;
   - for each row in view that was not detected, what its street adds;
   - the diagram with each node's value. Clicking a node shows its conditional probability tables
     (`causal_model/tables.py`, computed from the noise set in use), its causes and what it causes;
   - what the partial detections changed: the row each belongs to, and the probabilities without it;
   - the competing sets of IDs with the terms of their probability; every detection against the truth.
4. **The masks** (`causal_model.solve_slices.segmenter`) are the trained network's by default. Stage
   `predict_flight_masks` (`sim/flight_prediction.py`) runs it on tile-sized crops of the ground, the
   scale it was trained at, and projects the result into each camera frame. Crops lie on one fixed
   lattice, so ground that several frames see is predicted once: about 4,000 crops instead of 31,700
   for two dev tracks. Rules and limits:
   - only hold-out imagery is accepted (2026 by default). Half of the ground under the dev flight is
     in the training blocks, so the network has seen it in other years; the page gives the share for
     each slice and `summary.json` the mean. Errors on this flight are therefore better than on new ground;
   - the page and `summary.json` give the share of the mapped road surface the masks do not show. That
     is not occlusion: it includes shade, the network's errors and errors of the map;
   - the masks have the detail of the native imagery, not of a 20 cm/px camera. The network is not
     trained for that yet;
   - `oracle` and `noisy_oracle` are synthetic masks drawn from the street map, to tell the solver's
     errors from the network's. The page says so at the top. They contain no occlusion; tests that need
     broken roads make them themselves (`tests/sim/occluded.py`).
5. **Scoring** (`sim/slice_scoring.py`) is the only place the truth meets the answer.

Slices are solved in a chain (`causal_model/filter_loop.py`): each prediction starts from the
previous slice's answer. The chain holds no state of its own, so slices affect each other only
through the state between them; tests check that a later frame cannot change an earlier slice,
and that a slice handed the same state gives the same answer however it was reached. The state is
the position and what is known of each street and row. On the page, the previous updated state opens the slice that
computed it. `chain: false` goes back to the
simulator's stored predictions, which start from the previous *true* state. Integrity (rest of
V8) is not built. Neither is removing one road and
solving again from the page, which needs the solver in the browser or precomputed runs.

**DoWhy-GCM** holds and fits the diagram for one (detection, row) pair. DoWhy 0.14 samples
from interventions but has no function for the density of an observation, so likelihoods
come from our own mechanism densities and are checked against its samples.

### 6.1 First results on the network's masks

`out/phase3/slices/summary.json`: the dev flight, three tracks, 72 slices in chains, imagery of 2026,
solver `joint`. The masks show 90 % of the mapped road surface (median slice), and 54.5 % of the ground
was in the training blocks in other years.

| | `expert` | `measured` |
|---|---|---|
| Horizontal error, predicted (median) | 3.2 m | 3.2 m |
| Horizontal error, updated: median, 90 % | 0.99 m, 4.1 m | 1.06 m, 3.9 m |
| Height error: predicted, updated (median) | 5.8 m, 5.4 m | 4.0 m, 4.3 m |
| Detections given the right CSJ rows | 210 of 210 | 205 of 205 |
| Mean P_CA | 0.94 | 0.90 |
| NEES, horizontal (2 is honest) | 2.3 | 5.7 |

- **The identities are right.** In no slice was a detection given a wrong CSJ row.
- **Height is hardly corrected** (§8, item 7).
- **`measured` claims too much**: errors are larger than its covariance says, by the NEES.
- One flight over partly known ground is a smoke test, not a performance figure.

## 7. Build order (replaces step 6 of the plan's §11)

| Step | Work | Status |
|---|---|---|
| 6.0 | Tile overlap, seam-break measure, piece labels | Done. With tiles overlapping by half, roads break at 2.6 % of seam crossings and 0.8 % of control lines inside tiles (`width_summary.json`) |
| 6.1 | `SLICE_DAG`, Mermaid export, README block, `trace_slice` | Done |
| 6.2 | Split detections along CSJ rows | Done in the solver, for rows of one width |
| 6.3 | `clean` rule, `occluded_roads` setting, hidden occlusion state | Done. Tests break roads up with `tests/sim/occluded.py` |
| 6.4 | Mechanism fits on `out/phase3/noise/` (§4.4), V3 | Measured once (§4.4); fits wait for a network trained on more ground |
| 6.5 | The solver, `joint` and `two_stage` | Done, with a measured occlusion prior (§4.2) and the other noise values as sets (§4.5). Integrity flag to do |
| 6.6 | Slice inspector and error distributions | Done (§6) |
| 6.7 | Filter loop, noise sets | Done. Integrity to do |
| 6.8 | The network's masks over the simulated flight, smoke test | Done (§6.1) |

**Scale risk for 6.4.** The network resizes its input to 512 px. A tile is 15 m across (3 cm
per input pixel), a dev flight frame about 210 m (41 cm). Run on whole flight frames it would
mostly measure that 14× change, so flights use tile-sized crops of the ground (§6).

## 8. Open

1. **Predicted covariance.** Keep the tube reset (r3) or carry P(t-1|t-1) forward?
   Recommendation: keep the reset for now. The same tree hides the same road, and a wrong map
   record stays wrong, in every following slice. Carrying the covariance forward would count
   that one error as new evidence each time and make the filter overconfident.
2. **Resolved: junctions without a clean rule.** Where discs overlap on the map or the frame cuts
   one, the measured center can be meters off. In the simulator the error was over 1 m in 10 of 36
   detections with an overlapping disc and 7 of 20 cut by the frame, and in 0 of 26 others. This is
   now part of the causal model (§3) and needs no threshold.
3. **Resolved: N1 forgot the offset from the route.** It put the prediction on the route, which
   dropped any known offset to the side at every step. It now adds the planned displacement to the
   previous estimate, so it moves parallel to the route. Aiming at the next waypoint was considered
   and not chosen (2026-12-31): beside a waypoint it predicts a sharp turn, and on a transition,
   whose points are samples of a curve, it would pull the prediction back onto the path.
4. **Not used yet:** detection scores, and the place along a road where its width changes.
5. **N5 is not a factor graph yet. Return to this when N5 is built.** `localization.fuse` is a
   Kalman update of one slice. The plan is a factor graph over the chain of slices in the sense of
   Dellaert and Kaess, *Factor Graphs for Robot Perception*: one variable per slice's state, motion
   factors between consecutive slices, landmark factors from N4's IDs, and a choice of solver
   (batch, fixed-lag smoothing, incremental). It also differs from the Phase 3 plan §6.6:
   - §6.6 measures every sample point of a centerline through the candidate state; the code uses
     one offset at the detection's middle, plus the width;
   - §6.6 multiplies N4's probability by N5's fit; the code scores position once, inside N4;
   - §6.6 has integrity outputs (PL, I); the code has only P_CA;
   - neither §6.6 nor the code links slices: both reset the prior to the tube. Item 1 belongs to
     this work.
6. **One missed road in several frames.** A road the network misses repeatedly looks occluded in
   the carried state, because misses are taken as independent between slices.
7. **Height. Return to this when N5 is built.** The update removes most of the horizontal error and almost
   none of the height error (§6.1). Only road width and the spread of several measurements over the
   frame say anything about height, and one width is good to 7 to 8 %, no better than the prediction.
   N5's factor graph changes what is measured and links the slices, so the cause is looked into then.
