# N4 design: causal diagram, occlusion, traceability

**Status (2026-12-24), revision 2.** Decisions 1, 2 and 4 are made (§1). Decision 3, how
the update weighs its evidence, is explained in §4 and waits for confirmation. Built so
far: the tile-overlap setting and the labelling of road pieces (§5). N4 itself is not
built. Symbols follow the Phase 3 plan §6.1. "The screenshot" is the V5 map of calibration
block 101726_42311, current vintage; the test fixture `skewed_cross` is the same block.

## 1. Decisions

| # | Decision | Outcome |
|---|---|---|
| 1 | What is a landmark? | **One CSJ row (`OBJECTID`)**, so row lengths and `FOCWIDTH` changes can be used |
| 2 | May a clean but incomplete stretch set position? | **Yes** |
| 3 | Compute the CSJ IDs as the model's posterior in one inference, not r3's two formulas | Open: §4 |
| 4 | Overlapping tiles, and correct labelling of pieces, before fitting | **Yes, as DVC settings.** Built (§5); the rerun is still to do |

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

```mermaid
flowchart TD
  prev([Updated State, slice t-1]) --> pred([Predicted State])
  attitude[/Attitude, ground height/]
  xprev(x_t-1) --> x(x_t)
  noise_x[Motion Noise] --> x

  x --> FoV(FoV_t) --> Image(Image)
  attitude --> FoV
  segment(CSJ Row) --> Image
  cause[Trees, paint, lean] --> occ(Occlusion) --> Image
  Image --> Label(Label)
  noise_L[Label Noise] --> Label

  pred --> hat_FoV([FoV Estimate])
  attitude --> hat_FoV
  hat_FoV --> presence([Object Presence])
  segment --> presence
  Label --> presence

  segment --> loc(Centerline)
  segment --> FoC(Face of Curb Distance)
  segment --> bearing(Bearing)
  segment --> inter(Intersection)
  FoC --> radius(Intersection Radius)
  inter --> radius
  inter --> legs(Number of Legs)
  inter --> center(Intersection Center)

  loc --> loc_hat([Centerline Estimate])
  noise_loc[Localization Noise] --> loc_hat
  FoC --> FoC_hat([FoC Estimate])
  noise_FoC[FoC Noise] --> FoC_hat
  bearing --> bearing_hat([Bearing Estimate])
  noise_bearing[Bearing Noise] --> bearing_hat
  center --> center_hat([Center Estimate])
  noise_center[Center Noise] --> center_hat
  radius --> radius_hat([Radius Estimate])
  noise_radius[Radius Noise] --> radius_hat
  legs --> legs_hat([Number of Legs Estimate])
  noise_legs[Legs Noise] --> legs_hat

  presence --> meas{{"for every estimate: Label, Object Presence, Predicted State"}}
  Label --> meas
  pred --> meas
  meas --> loc_hat & FoC_hat & bearing_hat & center_hat & radius_hat & legs_hat

  loc_hat & bearing_hat & center_hat --> upd([Updated State, slice t])
  presence --> upd
  FoC_hat & legs_hat --> upd
  pred --> upd

  classDef noise fill:#eeeeee,stroke:#777777,color:#000
  classDef state fill:#dff0d8,stroke:#3c763d,color:#000
  class noise_x,noise_L,noise_loc,noise_FoC,noise_bearing,noise_center,noise_radius,noise_legs,cause noise
  class prev,pred,upd state
```

Rounded boxes are the world, stadium shapes are what the software computes, grey is noise.
The hexagon is only a drawing aid: it stands for its three inputs going to each of the six
estimates.

**Additions to the proposed diagram, and why:**

| Edge or node | Reason |
|---|---|
| Predict and update | x̂(t\|t-1) sets the FOV estimate, x̂(t\|t) is the answer. As one node the graph has a loop: state → FOV → presence → state |
| Object Presence → every estimate | Presence says which mask belongs to which row. Without the edge, nothing says which mask Sharks Way's width is measured on |
| Predicted State → every estimate in meters | Pixels become meters through the predicted height, so one height error scales all widths together |
| Occlusion | It has to be a cause of its own to explain "present, but in pieces" |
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
junction. Seeing where a width changes fixes the position *along* the road, which a
centerline alone never does. Between two rows of equal width nothing is visible, so the
split of W St John St adds bookkeeping but no evidence.

## 4. Solving the model for the CSJ IDs (decision 3)

**The answer N4 gives is the causal model's own posterior**, P(Object Presence | everything
measured in the slice). The most probable CSJ IDs are its maximum. "Weight" below is that
probability for one complete set of IDs; it is not a second score added to the model. The
probability of one CSJ row is the sum over the sets that contain it.

The steps of §4.2 are how it is computed. The true position x_t is a hidden cause shared by
every road estimate, so it has to be summed out for each set of IDs. For Gaussian position
noise that sum has a closed form, and it is the Kalman update. DoWhy-GCM fits the mechanisms
but has no query that returns the posterior of a hidden node, so this step is our code.

### 4.1 Is position really counted twice?

Not by the diagram. There, Centerline Estimate is one node, and inference on the whole
graph uses it once. The fault is in how r3 *splits* that inference into two formulas:
- N4 computes P(θ | f), which already includes how well each road's offset fits (§6.5);
- N5 multiplies that by exp(-J_θ/2), which scores the same centerline again (§6.6).

With one road, a 60 m tube and two candidates 10 m and 40 m away, the evidence for the
nearer one is 3.5 to 1. r3 gives 3.5², or 12 to 1. The fix is to make the code do what the
diagram says.

### 4.2 How it works

This is the standard multiple-hypothesis Kalman filter. A **hypothesis** θ is one complete
answer for Object Presence: which detection shows which row.

1. **Propose.** Rank hypotheses with the per-pair scores of §6.5 and keep the best K
   (Murty). The scores are used only to choose which hypotheses to look at.
2. **Update once per hypothesis.** Run the Kalman update with θ's clean detections. This
   gives a state x̂_θ, a covariance P_θ and the innovation ν_θ (measured minus predicted)
   with its covariance S_θ.
3. **Position evidence.** How probable that innovation was:
   $`\ln Z_\theta = -\tfrac12(\nu_\theta^{\top} S_\theta^{-1}\nu_\theta + \ln\lvert 2\pi S_\theta\rvert)`$.
   Centerline, bearing and junction center are used here and nowhere else.
4. **Other evidence, at the updated state.** Width, leg count and score, plus the terms for
   missed rows and false positives.
5. **Occluded roads, at the updated state.** Each piece asks: with the aircraft at x̂_θ, is
   there a road under me? It scores the density for lying on a row (centroid across the
   road, uniform along its visible length), mixed with the density of clutter, averaged
   over P_θ. **No update is run on pieces, so they cannot move x̂_θ.**
6. **Weight.** Add the logs of 3, 4 and 5 and normalize over the K hypotheses. The largest
   gives the updated state, and its weight is P_CA.

Each observed quantity appears in exactly one step, and a test enforces it: in the linear
case the weight must equal the brute-force solution of the model. In code, steps 1 and 6 are
`causal_model/association.py`, steps 2 and 3 are `localization.py`, step 4 is
`mechanisms.py`, and step 5 is a new function in `association.py`.

Neighbouring centerline points share their error, so they enter with a covariance that has
a common shift as well as independent noise. Otherwise 40 points would count as 40
measurements.

### 4.3 Worked example

A computed toy case: two clean roads, one of which fits three parallel candidates 30 m
apart, and an occluded third road seen as two pieces. Values are natural logs, pieces
relative to clutter. Step 4 is the same for all three and left out.

| Hypothesis | State error | Step 3: position | Step 5: two pieces | Total | Weight | Weight without pieces |
|---|---|---|---|---|---|---|
| Right road | 0.5 m | -8.32 | **+3.37** | -4.95 | **0.999** | 0.51 |
| Wrong, 30 m one side | 30 m | -9.31 | -3.22 | -12.53 | < 0.001 | 0.19 |
| Wrong, 30 m other side | 30 m | -8.83 | -3.22 | -12.04 | < 0.001 | 0.30 |

- Solving the same model by brute force, summing over a grid of true positions with no Kalman
  step, gives 0.9987 with the pieces and 0.507 without.
- The clean roads alone cannot decide. The occluded road does: only the right hypothesis
  puts a road under its pieces.
- The state of each hypothesis is the same with and without the pieces.
- Counting position twice, as r3 does, would report 0.67 where 0.51 is correct.

Over 4000 random draws of a two-candidate version, the mean probability of the right match
went from 0.64 to 0.996. The scene is favourable (independent pieces of a mapped road, no
other road nearby), so this shows the mechanism, not the gain to expect.

### 4.4 "Clean", and the setting that controls it

A detection is **clean** for a row when all of these hold. All but the width check use
numbers Stage A already reports.

```yaml
causal_model:
  association:                 # planned, step 6.3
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

1. **`SliceDAGSpec`** holds the diagram of §2 once: node, kind, parents, mechanism, units.
   It exports `to_networkx()` and `to_mermaid()`. The README diagram is generated from it,
   and a test fails if the two differ.
2. **`SliceTrace`**, one JSON file per slice, is the diagram filled in: one copy per CSJ row
   and detection, each node with its value, parents and mechanism. It also stores the table
   of §4.3 for that slice, one line per hypothesis and one named term per piece of evidence.
3. **The slice viewer** (V1 and V11) opens one slice: the filled-in diagram; observed,
   expected and true value of each node; the hypothesis table; a switch that removes one
   road and shows the new weights; a link to the slice on the V4 map.

`causal_model` may not import `sim`, so the trace holds no truth. The visualization script
joins the true values from the simulated track.

**DoWhy-GCM** holds and fits the diagram for one (detection, row) pair. DoWhy 0.14 samples
from interventions but has no function for the density of an observation, so likelihoods
come from our own mechanism densities and are checked against its samples.

## 7. Build order (replaces step 6 of the plan's §11)

| Step | Work | Status |
|---|---|---|
| 6.0 | Tile overlap, seam-break measure, piece labels | Code done, rerun to do |
| 6.1 | `SliceDAGSpec`, Mermaid export, README block, `SliceTrace` | |
| 6.2 | Split detections along CSJ rows | |
| 6.3 | `clean` rule and `occluded_roads` setting; a break-up mode in `NoisyOracleSource` | |
| 6.4 | `extract_slice_features` rows, mechanism fits, V3 | Needs the rerun |
| 6.5 | Hypotheses and the update of §4. Includes the solve from step 7, not the integrity flag | Needs decision 3 |
| 6.6 | Slice viewer | |

**Scale risk for 6.4.** The network resizes its input to 512 px. A tile is 15 m across (3 cm
per input pixel), a dev flight frame about 210 m (41 cm). Fits on Mask2Former flight frames
would mostly measure that 14× change, so start with the noisy oracle at break-up rates
measured on the calibration windows.

## 8. Open

1. **Decision 3**: the update of §4.
2. **Predicted covariance.** Keep the tube reset (r3) or carry P(t-1|t-1) forward?
   Recommendation: keep the reset for now. The same tree hides the same road, and a wrong
   map record stays wrong, in every following slice. Carrying the covariance forward would
   count that one error as new evidence each time and make the filter overconfident.
