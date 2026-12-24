# N4 design review: causal diagram, occlusion, traceability

**Status (2026-12-24): proposal, not confirmed. Nothing here is built.** It reviews
§6.5-§6.6 of `phase3_feature_extraction_plan.md` (r3) and the N4 causal diagram
proposed on 2026-12-24. Once the decisions in §7 are made, the accepted parts move
into the Phase 3 plan and the UML, which stay the source of truth.
Symbols follow the Phase 3 plan §6.1. "The screenshot" is the V5 map of calibration block
101726_42311, current vintage; the test fixture `skewed_cross` is the same block.

## 1. What has to change before N4 is built

| # | Finding | Evidence | Consequence |
|---|---|---|---|
| A | **The proposed diagram has no identity node.** It wires each road straight to its own estimates. | Diagram | Which detection is which road is the question N4 answers. It must be a latent node, κ_d |
| B | **r3 cannot use an occluded road the way we want.** N4's score is a product over detections. Unless detections share the position error, a fragment of San Pedro multiplies every hypothesis by the same number. N5 does share it, but a fragment used there also moves the state. | Toy scene (§4): P(right identity) stays at 0.64 with or without the fragments, and rises to 0.996 with the change proposed here | Presence has to enter the hypothesis weights but not the position solve |
| C | **r3 allows one detection per road.** The second piece of San Pedro has to be a false positive or a wrong road. | §6.5, "no candidate given to two detections" | Pieces need a many-to-one rule |
| D | **The fitting data would call the pieces false positives.** True identity needs IoU ≥ 0.5 with the whole road (`Mask2FormerSource.segment`). | The screenshot's block, true masks cut to 25-40 % of their tiles: 102 of 106 pieces fail the test. In the screenshot, the clean half of W St John St is already drawn as a false positive | λ_FP is fitted too high, and N4 learns to ignore occluded roads. The 531 unmatched pieces of §5 are counted the same way |
| E | **Some of the "occlusion" is the 15 m tile, not trees.** | In the screenshot, mask cuts fall on x = 702, 802, 1004, 1204 and y = 208, 308, 508, 609, 710, 809. The window's 10 × 10 tile grid predicts each within 1 px. W St John St stops at one of them, with open asphalt beyond | Measure and reduce this first, or N4 learns a tiling artefact as occlusion |
| F | **A candidate is a CSJ row, but a detection is a run.** Labels merge contiguous rows of one street with the same width. | In the screenshot's block W St John St is rows 29244 **and 69100**, one ribbon. The diagram lists only 29244 | One row is always "missed". Identity must be the run |
| G | **r3 counts position evidence twice.** The offset and position terms are in P(θ \| f), then again in J_θ inside w_θ. | §6.5 and §6.6. Toy scene: the log-odds of right against wrong are off by 0.9 nats on average (a factor of 2.5) | P_CA is wrong, against a limit of ε_CA = 0.001 |
| H | **J_θ enters w_θ without its Gaussian normalizers**, so hypotheses that identify different numbers of roads are not comparable. | 40 centerline points at σ = 0.3 m: 11 nats dropped | Biased between "this is a road" and "false positive" |

A to D and F to H are design faults, cheap to fix now. E needs a rerun on the machine
that has the checkpoint and imagery.

## 2. Feedback on the proposed diagram

What it gets right, and is kept:
- the world (road, pose) causes the image, and the image causes the label;
- every measured feature has its own noise term;
- the *estimated* FOV decides which roads are expected;
- object presence is a node of its own, separate from the geometric features.

| Issue | Change |
|---|---|
| No identity (finding A) | Add latent κ_d per detection. It selects which road's attributes the features come from |
| `State Estimate` is one node with two jobs. It is the prediction that sets the FOV, and also the answer. Used as both, the graph has a cycle | Split into x̂_t (N1, from slice t-1) and x_t (N5 output). x_t is currently missing |
| `x_t → State Estimate` makes the prediction a sensor reading of the true state | x̂_t comes from x_{t-1}. The true state differs from it by the tube error Σ̂_t |
| x̂_t does not reach the width, radius or center estimates | Add those edges. Pixels become meters through x̂_t, so one height error scales *every* width. This shared cause is why features of different roads are not independent |
| One shared `Bearing`, `FoC` and `Intersection` node with every road as parent | Use a plate: one copy per road. Otherwise no value can be traced to one road |
| No position feature for roads | Add offset / centerline. It is the main evidence for N5 |
| No visibility node. Occlusion is hidden in `Label Noise` | Add V_k (clear, partial, hidden) per road, with canopy, markings and building lean as its causes |
| One `Label Noise` | Split into miss, break-up, false positive, class swap and edge error. They have different causes and are fitted separately |
| `San Pedro St → 30207, 30209` | Keep the street as a grouping label. The rows are 21.1 ft and 48.4 ft wide, so they are two runs and two landmarks. They still support each other, through position and the shared junction |
| CSJ `OBJECTID` causes the image | The real road causes the image, and also the CSJ record. A wrong width or a shifted centerline is a map error, not a label error. In the screenshot the Sharks Way and W St John St detections both lie about 2-3 m north of the CSJ line (read off the image) |
| Radius independent of width | The label disc radius is max(3 m, half the widest road). Add `width → radius`, and do not count radius as separate evidence |
| Attitude, ground height, pinned manifest missing | Add as known inputs |
| Small | `noise_legs` has no label; `Label → FoC_hat` appears twice |

## 3. Proposed diagrams

There are two graphs, and the first diagram mixed them. The **causal graph** says how the
world produces the measurements: it is what we fit and query. The **computation graph**
(N1-N5) says in what order the software runs. Each causal node names the step that
computes or infers it.

### 3.1 Template: one road run k, one detection d

```mermaid
flowchart TD
  prev[/"x(t-1), N5 of slice t-1"/] --> xhat["x̂_t prediction (N1)"]
  xhat --> xtrue(("x_t true state"))
  tube{{"tube error Σ̂_t"}} --> xtrue
  att[/"attitude, ground height"/] --> img
  xtrue --> img["Image"]

  subgraph RUN["plate: each candidate road run k"]
    road(("real road k")) --> rec["CSJ record: width, bearing, centerline (N2)"]
    maperr{{"map error, age"}} --> rec
    occ{{"canopy, markings, building lean"}} --> vis(("V_k: clear / partial / hidden"))
  end
  road --> img
  vis --> img
  xhat --> cand["candidate set (N2)"]
  rec --> cand

  subgraph DET["plate: each detection d"]
    kappa(("κ_d: which run, or none"))
    label["mask d (N3)"] --> feat["width, bearing, offset, score (N3)"]
    label --> role["role: localize / support (N4)"]
  end
  img --> label
  segn{{"miss, break-up, false positive, swap, edge"}} --> label
  cand --> kappa
  kappa --> label
  xhat --> feat
  att --> feat

  feat --> theta["hypothesis weights w_θ (N4 + N5)"]
  cand --> theta
  role --> theta
  theta --> post[/"x_t estimate, P_t, I_t (N5)"/]
  feat -- "localize only" --> post

  classDef latent fill:#fde2e2,stroke:#b03030,color:#000
  classDef noise fill:#eeeeee,stroke:#777777,color:#000
  classDef out fill:#dff0d8,stroke:#3c763d,color:#000
  class xtrue,road,vis,kappa latent
  class tube,maperr,occ,segn noise
  class prev,post out
```

Red circles are latent (known only in simulation), grey hexagons are noise, green are
slice inputs and outputs. Intersections are a second plate of the same form, with
position and leg count in place of width, bearing and offset.

### 3.2 The same template on the screenshot's block

```mermaid
flowchart LR
  subgraph runs["Candidate runs (N2)"]
    P1["N San Pedro St: 30209, 48.4 ft"]
    S["Sharks Way: 29539, 44.3 ft"]
    M1["N Market St: 31117, 72.9 ft"]
    J["W St John St: 29244 + 69100, 54.2 ft"]
    P2["N San Pedro St: 30207, 21.1 ft"]
    M2["N Market St: 29260, 75 ft"]
    J2["W St John St: 35644, 44.3 ft"]
  end
  subgraph det["Detections (N3)"]
    d1["d1 clean"]
    d2["d2 clean"]
    d3["d3 clean"]
    d4["d4 clean, stops at a tile seam"]
    d5["d5 piece"]
    d6["d6 piece"]
    d7["d7 narrow, bent"]
  end
  P1 --> d1
  S --> d2
  M1 --> d3
  J --> d4
  P2 -. support .-> d5
  P2 -. support .-> d6
  M2 -. support .-> d7
  J2 -.-> none["not detected"]
  d1 ==> state["position x_t"]
  d2 ==> state
  d3 ==> state
  d4 ==> state
  d1 & d2 & d3 & d4 --> w["hypothesis weight"]
  d5 & d6 & d7 --> w
  none --> w
  w --> state
```

Drawn by hand from the screenshot and the block's CSJ rows. It shows the assignments we
want N4 to return, not a computed result; small stray pieces and the two junctions are
left out. The proposed diagram listed four of these eight rows: 69100, both N Market St
rows and 35644 were missing.

## 4. Occlusion: presence without position

Each road detection gets a **role** from its measurement quality alone, before any
identity is considered:
- **localize**: a centerline, no poor-fit flag, and a visible stretch at least a set
  number of road widths long;
- **support**: anything else.

Pieces need this because their own centerline is not usable. On the screenshot's block, pieces of
otherwise perfect masks have a bearing error of 3.8° median and 34° at the 90th
percentile. A support piece is therefore compared by where its pixels lie, never by its
fitted bearing or width.

**Association.** θ maps *localize* detections one-to-one to runs, as in r3. Support
pieces are not enumerated in θ. Each road k produces pieces at a rate μ_k per frame, so
several pieces of one road are normal, and each piece is a mixture over "some road" and
"clutter".

**Weights.** One joint expression replaces the separate N4 and N5 products:

```math
w_\theta \propto
\underbrace{T(\theta)\prod_{d \in \theta} P_D\,p_{\mathrm{id}}(f_d \mid k)\prod_{\text{missed}}(1-P_D)\prod_{\varnothing}\lambda_{\mathrm{FP}}\,p_{\mathrm{clutter}}}_{\text{identity: width, bearing, score, legs, topology}}
\cdot \underbrace{Z_\theta}_{\text{position, once}}
\cdot \underbrace{\int \prod_{s \in S_t}\Big[\lambda_{\mathrm{FP}}\,p_{\mathrm{clutter}}(s) + \sum_k \mu_k\,p(s \mid k, x)\Big]\,\mathcal{N}(x;\tilde{x}_\theta, P_\theta)\,dx}_{\text{support pieces } S_t}
```

- $`Z_\theta = p(z_L \mid \theta)`$ is the marginal likelihood of the *localize* positions:
  r3's Laplace term with its normalizers restored. The offset and position terms leave
  $`p_{\mathrm{id}}`$, which fixes findings G and H. They are still used for gating and to
  rank hypotheses for Murty, followed by rescoring with $`w_\theta`$.
- $`p(s \mid k, x)`$ is the density of the piece's centroid: uniform along road $`k`$'s
  visible length, normal across it. The integral is taken over a few points of
  $`\mathcal{N}(\tilde{x}_\theta, P_\theta)`$.
- The Poisson factor $`\exp(-\sum_k \mu_k)`$ over runs in view is left out above. It is
  included in code, because the runs in view can differ between hypotheses.
- $`\tilde{x}_\theta, P_\theta`$ come from *localize* detections only. **A support piece
  can change which hypothesis wins, but never moves the solution of a hypothesis.**

So San Pedro's pieces raise the weight of every hypothesis whose position puts a road
under them, and through it the identities of the other landmarks. The clutter term limits
what one piece can cost a hypothesis.

**Toy check** (linear, Gaussian, 4000 draws): dev tube of 60 m, one clean cross street,
one clean road that fits two parallel candidates 30 m apart, and an occluded third road
seen as two pieces with σ = 3 m.

| Use of the two pieces | Mean P(right identity) | Wrong candidate wins |
|---|---|---|
| Ignored | 0.64 | 26.5 % |
| r3's N4 product | 0.64 | 26.5 % |
| Support, as above | 0.996 | 0 % |

This shows the mechanism, not the gain to expect. The scene is favourable: the pieces are
independent, belong to a mapped road, and no other road lies near their wrong position.

**Limits.**
- The same tree hides the same road in the next frame, and a wrong map record stays
  wrong. Visibility therefore persists between slices, and §6.7's statement that slices
  are independent given x_t holds for the algorithm but not for the world. Evidence must
  not be accumulated across slices as if independent. r3 does not, because Σ̂_t is
  reset to the tube every slice. Record this before P_{t-1} is ever used.
- Support raises P_CA without improving the position. Every slice reports P_CA with and
  without support, so an integrity pass that depends on it is visible.

## 5. Traceability

One definition, three views:

1. **`SliceDAGSpec`** (`causal_model/slice_dag_spec.py`) holds the template: node, kind,
   parents, mechanism, units. It exports `to_networkx()` and `to_mermaid()`. The README
   diagram is generated from it between two markers, and a test fails if they differ, so
   the drawing cannot drift from the code.
2. **`SliceTrace`**, one JSON file per slice, holds the template filled in for that slice:
   every run, junction and detection as its own node, with its value, parents, mechanism
   and parameters. It also holds a **ledger**: for each hypothesis, log w_θ as a sum of
   named terms ("30207 support +4.1"). A test checks that the terms add up to the weight
   used.
3. **The slice viewer** (V1 and V11, `viz/causal_view.py`) opens one slice at a time:
   - the filled-in graph, with unlikely candidates collapsed;
   - click a node for *observed*, *expected from x̂_t*, *expected from x_t* and *true*;
   - a hypothesis selector with its ledger;
   - a switch that removes one landmark and shows the weights again, which answers "what
     did San Pedro contribute?";
   - a link to the same slice on the V4 map and frame.

**Truth stays out of the runtime.** `causal_model` may not import `sim`, so the trace holds
no truth. The visualization script joins it from the simulated track, by slice id and
detection id. The viewer takes a bounded selection of slices, as V4 does.

**What DoWhy-GCM does.** It holds and fits the template for one (detection, run) pair,
with κ_d set. It cannot hold the filled-in graph, whose nodes change every frame.
DoWhy 0.14 offers `interventional_samples` but no function for the density of an
observation under an intervention, so likelihoods come from our own mechanism densities
and are checked against its samples (§10 test 5).

## 6. Build order (replaces step 6 of §11)

| Step | Work | Done when |
|---|---|---|
| 6.0 | Label pieces by the share of *their own* pixels inside a true road, not IoU. Rerun V5 with overlapping tiles, and count breaks at tile seams separately from the others | The 531 pieces are split into pieces of real roads and false detections |
| 6.1 | `SliceDAGSpec`, Mermaid export, README block, `SliceTrace` | Drift test passes |
| 6.2 | Candidate runs, chained by `street_topology.street_runs` (existing owner) | 29244 + 69100 is one candidate; 30207 and 30209 are two |
| 6.3 | Roles, and a break-up mode in `NoisyOracleSource`, which today can only miss a road whole | A simulated occluded road gives several support pieces |
| 6.4 | `extract_slice_features` rows and mechanism fits, with V3 | Changing `noise_priors.json` changes P_D and λ_FP |
| 6.5 | Association, and the joint weight shared with N5 | The §10 tests, plus: support changes weights but no hypothesis's x̃_θ; the ledger adds up; the weight equals the exact evidence in the linear case |
| 6.6 | Slice viewer | A slice over this block can be inspected node by node |

6.5 needs $`\tilde{x}_\theta`$, so N5's least-squares solve moves into step 6. The
integrity flag stays in step 7.

**Scale risk for 6.4.** The network resizes its input to 512 px. A training tile is about
15 m across (3 cm per input pixel), and a dev flight frame about 210 m (41 cm). Fitting on
Mask2Former flight frames now would mostly measure that 14× change. Start with the noisy
oracle, at break-up rates measured on the stitched windows, and treat the fit as
provisional until the network is run or trained at flight scale.

## 7. Decisions

| # | Decision | Recommendation |
|---|---|---|
| 1 | Landmark identity is the run, not the CSJ row (F) | Yes. The trace still lists the rows |
| 2 | May a clean but incomplete stretch fix position, like W St John St in the screenshot? | Yes: role follows measurement quality, not completeness. The 2-3 m shift of §2 shows a clean stretch can still be off, so σ_o must be fitted on such stretches too. If any break should disqualify a road, more slices will fail integrity |
| 3 | Replace r3's separate N4 and N5 weights with the joint weight of §4 (B, C, G, H) | Yes |
| 4 | Do step 6.0 before fitting (D, E) | Yes. The rerun needs the GPU machine; 6.1 to 6.3 do not wait for it |
