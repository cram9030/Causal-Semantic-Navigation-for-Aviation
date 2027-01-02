# Plan: a slice solver that is a structural causal model

**Status (2027-01-01).** Built: graph files, the causal model of a slice, both engines, one interface over all
solvers, and a toy script. Stage A of the go/no-go check (§5) is done: `bnlearn` passes, `chirho` is too slow. Stage B is ready to run.
**`solve_slices` and the filter loop still use the multi-hypothesis solver.**

## 1. Why

The N4 solver that runs today (`association.py`) is a hand-written multi-hypothesis Bayesian solver. Its probabilities
are written from cause to effect, but the graph in `slice_dag_spec.py` is only drawn: removing an edge
changes the picture and not the answer. It has no `do(...)` and no counterfactual. That is not the
structural causal model (SCM) this project is about.

**What the causal model is for.** To say *why* integrity is lost. It allocates the protection level to causes (a feature or a
system), so that the output shows which one is growing and how fast. That informs time to alert, and decisions such as taking
an alternative route. Localization alone does not need a causal model.

The chain:
1. The causal model gives the uncertainty of each landmark: whether it exists, which CSJ ID it is, and where it is.
2. The factor graph (N5) propagates that into the uncertainty of the position, and so into the protection level (PL).
3. An alert is raised when the PL exceeds the alert limit (AL) set for the navigation error.

**What the replacement must do**

| # | Need |
|---|---|
| R1 | The graph and its mechanisms are the model. The solver, the diagram and the inspector all read that one object |
| R2 | Infer hidden states (position, identities, occlusion of rows, streets and intersections) from partial evidence |
| R3 | Answer `do(...)` |
| R4 | Answer counterfactuals: same slice, same noise, one thing changed |
| R5 | **The graph is an input.** Nodes and edges can change without changing code, to study how connection density and the choice of nodes affect the results |
| R6 | Run on real slices in acceptable time and memory |
| R7 | **Allocate the protection level to causes**, per slice and over time. Added 2027-01-01: the survey and the go/no-go checks were written without it |

## 2. Survey

Searched on 2027-01-01: PyPI, the published software of the Peters and Schölkopf groups, and papers
on SCM and counterfactual software. "Tested" means run on our toy slice (§3). The rest is from
documentation. No survey paper comparing SCM libraries was found, so this list may still miss some.

**Can solve a known model with hidden states**

| Library | R2 hidden states | R3 `do` | R4 counterfactual | Notes | Verdict |
|---|---|---|---|---|---|
| [ChiRho](https://basisresearch.github.io/chirho/tutorial_i.html) on Pyro | yes, tested | yes, tested | yes, tested | Mechanisms are functions. Last release 2025-04. Runs on our Python 3.10 | **Go/no-go** |
| [bnlearn](https://pypi.org/project/bnlearn/) (Python, on pgmpy) | yes, tested | yes, tested | no function; our engine gives it a model that holds both worlds | Mechanisms are tables. 1.3.0 to 1.3.3 run on our Python 3.10 | **Go/no-go** |
| [pgmpy](https://github.com/pgmpy/pgmpy) directly | as bnlearn | as bnlearn | none found | Also has networks whose mechanisms are Pyro functions | Reached through bnlearn |
| [pyAgrum](https://pyagrum.readthedocs.io/en/3.0.0/CausalInference.html) | yes, discrete | yes, tested on 3 nodes | yes, tested on 3 nodes | Needs Python 3.11 | Reserve; can check the other two |
| [bnlearn for R](https://www.bnlearn.com/examples/interventions/) | yes | yes | Gaussian networks only | Our identities and occlusion are discrete | No |
| NumPyro, PyMC | yes | yes | none found | Need newer Python | Reserve for Pyro |
| [WhatIf for ProbLog](https://arxiv.org/pdf/2305.15318) | yes, discrete | yes | yes, exact | Models are logic programs; position would be awkward | No |
| [CREDICI](https://credici.readthedocs.io/) | discrete | yes | yes, with bounds | Java. For models whose mechanisms are not fully known | No |
| [Omega.jl](https://github.com/zenna/Omega.jl) | yes | yes | yes | Julia research code; no sign of recent releases found | No |
| [R6causal](https://search.r-project.org/CRAN/packages/R6causal/index.html) | by simulation | yes | by simulation | R | No |
| [Semi-analytical SCM inference](https://arxiv.org/pdf/2610.28103) | yes, continuous | - | - | 2026 paper; no released code found | Watch |
| GTSAM | yes | no | no | | N5's factor graph, not the SCM |

**Peters and Schölkopf.** Their software mostly answers an earlier question: *which graph does the
data support?* We need to solve a graph we already have. So it does not replace ChiRho or bnlearn,
but it fits R5:

| Tool | From | Use here |
|---|---|---|
| [DoWhy-GCM](https://jmlr.org/papers/v25/22-1258.html) | Janzing and colleagues; he co-wrote *Elements of Causal Inference* with Peters and Schölkopf | **R7:** `intrinsic_causal_influence` attributes the variance of a variable to the noise input of each of its causes, and `attribute_anomalies` an unusual value. Both work from samples of complete variables, not from one slice with hidden states; no query for hidden states was found |
| [Invariant causal prediction](https://web.math.ku.dk/~peters/code.html) | Peters (R) | Which causes of a detection error hold in every environment. Our imagery vintages are such environments |
| [Structural intervention distance](https://web.math.ku.dk/~peters/code.html) | Peters (R) | How different two graphs are in their predictions about interventions: an axis for R5 besides edge count |
| [Causal Chambers](https://arxiv.org/abs/2404.11341v1) | Gamella, Peters, Bühlmann | Real data with a known causal graph, to test a method. Not navigation |
| [sempler](https://github.com/juangamella/sempler) | Gamella, Bühlmann and others | Samples from an SCM; no inference of hidden states found |
| DiBS, AVICI | Lorch, Schölkopf and others | Learn a graph from data. Possible later: compare with the expert graph |
| [DeepBC](https://github.com/rudolfwilliam/DeepBC) | Kladny, von Kügelgen, Schölkopf, Muehlebach | Backtracking counterfactuals with neural mechanisms; research code |
| [Causal normalizing flows](https://github.com/psanch21/causal-flows) | Javaloy, Sánchez-Martín, Valera | Learned mechanisms; the repository calls itself outdated |

*Elements of Causal Inference* is [free to download](https://library.oapen.org/handle/20.500.12657/26040).

## 3. What the toy slice showed

`csnav/sim/toy_slice.py`: five CSJ rows, of which three are look-alike streets 30 m apart. Run it with:

```
uv run python scripts/toy_causal_models.py
```

**Same localization.** With pieces and intersections seen, `chirho` and `bnlearn` agree, and both are close to the
multi-hypothesis solver. Row O was seen only in pieces.

| Solver | Best IDs | P | East, north (m) | P(O partly covered) | Time |
|---|---|---|---|---|---|
| `multi_hypothesis` | right | 0.9943 | 6.79, -5.20 | 0.9957 | 0.3 s |
| `chirho` | right | 0.9931 | 6.83, -5.13 | 0.9955 | 3.0 s |
| `bnlearn` | right | 0.9931 | 6.83, -5.13 | 0.9955 | 3.2 s |

An independent sum over every assignment (`_brute_force` in the tests) agrees with both on this slice within 0.003 for
the IDs, on positions 1 m apart (0.004 at 2 m). That is looser than the 0.001 of §5, check 1. The hard slice below is off by up
to 0.010 at 2 m, and has not been checked at 1 m: bnlearn ran out of time or memory there. The cause of the rest is not known yet.

**The graph matters, when the slice is hard.** "Hard" is without pieces and intersections. P(A1) is the probability
of the right CSJ ID for road detection 1.

| Graph | Edges | Table cells | P(A1), hard | P(A1), full | P(O partly covered), hard |
|---|---|---|---|---|---|
| `base` | 87 | 3.85 million | 0.378 | 0.998 | 0.535 |
| `no_map_error` | 83 | 1.98 million | 0.378 | 0.998 | 0.535 |
| `no_street` | 82 | 3.85 million | 0.497 | 0.998 | 0.650 |
| `no_occlusion` | 62 | 3.33 million | 0.497 | 0.998 | - |
| `one_street` | 87 | 3.85 million | 0.494 | 0.997 | 0.377 |
| `no_row_to_disc` | 87 | 3.85 million | 0.378 | 0.998 | 0.535 |

Edges are without the noise inputs.

- **The map error changes no answer here**, as it should: with one look at each CSJ ID it only names a part of the noise that was
  there before. It matters once a CSJ ID is seen more than once: over a flight, in N5.
- The connection from street to row lowers P(A1): O is on A1's street and was missed.
- **Occlusion nodes that link no rows change no identity.** `no_street` and `no_occlusion` agree.
- The easy slice does not tell the graphs apart. A study of topology needs hard slices. Edge counts are of the
  hard slice, which has no intersection detections, so `no_row_to_disc` changes nothing there.

**Table size is a property of the topology more than of the library.** In an earlier spike, "seen" depended directly on
every detection's identity: with four detections that took 370 million cells. Counting nodes
(`row_count`, `disc_count`) give the same answer with far fewer. Both engines build the same tables.

**Causal questions.** Each changes the world with `do(...)`. 30 frames are drawn from the causal model under each change,
and the multi-hypothesis solver localizes in them without being told of the change:

| What if | Median error | 90 % below | Over 10 m |
|---|---|---|---|
| as predicted | 1.1 m | 3.5 m | 0 % |
| the last estimate was 50 m off | 1.2 m | 10.6 m | 13 % |
| CSJ ID X is not there | 3.9 m | 8.6 m | 10 % |
| CSJ ID X is totally covered | 4.2 m | 8.6 m | 7 % |

30 frames are few: read these as an example of the method, not as results.
The counterfactual: CSJ ID O was found only in pieces; had it been clear, it would have been found with probability 0.931.

## 4. The graph as an input

One YAML file per graph, in `configs/slice_graphs/`. `base.yaml` lists every kind of node and edge. A variant:

```yaml
extends: base
remove_edges: [[street_state, row_state]]
```

1. `scm/slice_model.py` lays out a slice: one copy of a kind of node per street, row, intersection or detection,
   each with its mechanism as a table. The values come from the noise sets.
2. `scm/model.py` `build` keeps only the nodes and edges of the graph file. An edge no mechanism can use is refused,
   and so is one that is missing without having been removed on purpose.
3. `scm/engines.py` hands that model to ChiRho or bnlearn. The engines see nothing else. A test removes each edge
   in turn and checks that it is gone from the model that is solved.
4. `solvers.py` `make_solver(name, ..., graph)` chooses the solver: `multi_hypothesis`, `chirho` or `bnlearn`.
   The first can only localize and refuses both a graph and causal questions.

**To look at the graphs**, run `uv run python scripts/preview_graphs.py` and open `out/phase3/graphs.html`. It draws the files as
`GraphSpec` reads them, marks what one removes or adds compared with another, and says if the solver refuses one. Run it again
after changing a file. The slice inspector's diagram is another one: the multi-hypothesis solver's.

**A removed edge** needs no separate rule: the new topology says it. Without street → CSJ ID, the occlusion of CSJ ID O comes
only from its remaining input, its own noise. The code gives that noise the distribution O had on average.

**Assumptions are in the graph.** Every variable that chance has a part in has a noise input in the graph file: motion, street,
occlusion, map, label (the segmenter), location, bearing, width, center and legs. `build` refuses a graph in which something
is left to chance without one. Queries sum the noise out. A noise input becomes a variable of its own when a question names it
(`noise of O seen`): it can then be asked for, or set with `do(...)`. Those of continuous measurements cannot yet; they are for N5.

**Where a landmark is** (`row_map_error`, `disc_map_error`). Each CSJ ID has a hidden error across the road, and each
intersection one per axis. Their sizes are `map_sigma_m` in the graph file: 0.5 m for a CSJ ID, 0.25 m for an intersection.
- **Both are expert placeholders**, to be measured (§4.1). They join the noise sets when `solve_slices` uses a causal solver.
- The noise values hold the segmenter's and the map's error together, so the map's is taken out:
  $`\sqrt{1.0^2 - 0.5^2} = 0.87`$ m is left for the segmenter on a CSJ ID in the `expert` set, 0.41 m in the `measured` set. A whole
  disc's center keeps 1.48 m and 0.45 m. Intersections have the smaller value because their measured total is only 0.511 m: 0.5 m
  would leave the segmenter 0.11 m. A map error above the total is refused.
- Errors of different CSJ IDs, and of an intersection and the CSJ IDs that meet there, are independent: an assumption, as the graph shows.
- A piece's noise is not split. A detection over several CSJ IDs measures the one under its middle.

**Approximations and differences from the multi-hypothesis solver**
- An intersection cut by the frame edge is found in proportion to its share in view (§5, stage A).
- Positions are on a grid (`GridSettings`, 2 m).
- States that the evidence all but rules out are left out: at most a share of 1e-5 by an upper bound (`CausalEngine.negligible`).
- A row matched by two clean detections counts once as a stretch, and curved roads are laid out at the predicted position only.
- A counterfactual needs to know how a mechanism uses its noise, which probabilities alone do not say. We
  assume one noise per variable, and that it orders the states as listed (`noise_form`). Queries and `do(...)` do not depend on this.

**The later study** compares graphs by edges per node, largest table, and structural intervention
distance, against identity log loss, position error, NEES, occlusion scores on the hand labels, and
time. It needs harder slices: the smoke test already gets 210 of 210 identities right.

### 4.1 Allocating the protection level (R7)

*Design. Only the landmark uncertainties are built.*

| Uncertainty of a landmark | In the model today |
|---|---|
| Existence | yes: the state `absent` of a CSJ ID (`absent_rate`) |
| Which CSJ ID a detection shows | yes |
| Location | yes: a hidden map error per CSJ ID and intersection (§4). `scripts/toy_causal_models.py --parts landmarks` shows all three |

The map error matters for the size of the PL. It is the same each time a CSJ ID is seen, so looking longer does not average it
out. As independent noise per frame, the PL would shrink too far over a flight.

**Continuous causes** (motion, segmenter location and bearing, map location). In the factor graph the position error is linear in
these noises, so its covariance is a sum with one term per cause $`c`$, $`P_t = \sum_c P_{t,c}`$, earlier slices included. In the worst
horizontal direction $`v`$, with $`\sigma^2 = v^\top P_t v`$:

```math
\mathrm{PL}_t = K_{\mathrm{md}}\,\sigma = \sum_c \mathrm{PL}_{t,c},\qquad
\mathrm{PL}_{t,c} = K_{\mathrm{md}}\,\frac{v^\top P_{t,c}\,v}{\sigma}
```

The shares add up to the PL exactly. A system's or a feature's share is the sum over its noises.

**Discrete causes** (a CSJ ID that is absent or covered, a false or missed detection) act through wrong IDs: the second term of the PL
in `phase3_feature_extraction_plan.md` §6.6. Here the causal model is needed: the PL is compared with the PL under
`do(...)` that removes the cause. Such differences need not add up to the total. What is left over is reported as
interaction, not spread over the causes. Shapley values would add up, at a cost that doubles with every cause.

**Over time.** $`\mathrm{PL}_{t,c}`$ per slice gives each cause's growth rate, and $`(\mathrm{AL} - \mathrm{PL}_t)`$ over the total rate a
predicted time to alert. The same calculation on simulated slices of an alternative route compares routes.

**Order**
1. This PR, done: noise inputs and the landmark's map error as nodes of the graph file, read by the solver.
2. N5 implementation, **not this PR**: a factor graph that takes landmarks with their existence, ID and location uncertainty, and keeps
   one covariance term per cause.
3. After N5: the allocation, first on the toy slice: inflate one noise, and its share must grow and no other cause be blamed.

## 5. Go/no-go check

Both back ends, the same graph file, the same evidence, the existing `expert` noise values.
It uses the interface of §4, in one environment (`uv sync --extra scm`).

| Stage | Slice | Runs |
|---|---|---|
| A | Real San José streets from the test fixtures: 5 rows, 3 streets, 2 intersections, 3 road and 2 intersection detections; masks without errors | in this repository, no download |
| B | The fullest slice of the dev flight, with the network's masks (about 12 rows) | needs the evidence of one slice exported on the project machine |

Stage B starts only if at least one library passes A. The model includes what the toy left out:
intersections, partial detections, one detection showing several rows, and height.

| # | Check | Pass (approved) |
|---|---|---|
| 1 | **Right answer.** Against an independent brute-force sum on stage A | every identity and state probability within 0.001 |
| 2 | **Fine enough.** Halving the position and height spacing | no identity probability moves by more than 0.01 |
| 3 | **Fits.** Peak memory, stage B | at most 8 GB; for stage B measured first, without a limit (2027-01-01) |
| 4 | **Time**, stage B, CPU | at most 10 s per slice; for stage B measured first, without a limit (2027-01-01) |
| 5 | **The graph is the model.** The graphs of §3 from files alone | answers change where the graph says they should, and only there; both libraries agree within 0.001 |
| 6 | **Intervention.** `do(a row is clear)` and `do(identity of d = k)` | equals the brute-force sum with that mechanism replaced |
| 7 | **Counterfactual.** "Would the missed row have been detected if clear?" given the whole slice | equals a hand-built twin model |
| 8 | **Inspectable.** Every number shown for a node | read from the model, not computed beside it |
| 9 | **Allocation** (R7, added later; pass value proposed). Needs N5, so it is checked then, not in the go/no-go. One noise input made larger, or one CSJ ID removed | the cause that was changed gets the largest increase; shares of continuous causes add up to the PL |

**Decision**
- Both pass: prefer bnlearn if the study stays discrete, because its tables can be read directly;
  prefer ChiRho if learned or continuous mechanisms are wanted soon.
- One passes: use it.
- Exact inference fails 3 or 4 in both: test ChiRho with identity sets proposed by the current search
  and scored by the causal model. Whether that is acceptable is a decision for the project owner,
  not a fallback to be taken silently.
- Neither answers 5 to 7: **no-go**. Return to the survey (pyAgrum, NumPyro) before any custom solver.

The report gives every check for both libraries, including failures, and the current solver's answer
for the same slice.

### Stage A: results

On the fullest slice of the fixture: 5 CSJ IDs, 2 intersections, 4 road and 2 intersection detections, `expert` noise.
The brute-force sum (`tests/causal_model/reference.py`) is written from the formulas and shares no geometry or probability
code with the solvers. `tests/integration/test_causal_solvers.py` repeats checks 1, 2, 6 and 7 in CI with `bnlearn`.

| # | Check | `bnlearn` | `chirho` |
|---|---|---|---|
| 1 | Right answer | pass: within 0.0001 on six slices, in IDs, states and position | pass: same answers as `bnlearn` |
| 2 | Fine enough | pass: 0.002 at 1 m and 0.005 height (brute-force sum) | same grid |
| 3 | Memory (limit is for stage B) | 1.0 GB | 3.2 GB |
| 4 | Time (limit is for stage B) | 3.5 s | **43 s, over the limit already here** |
| 5 | The graph is the model; libraries agree | pass: 1e-14 apart; `no_street` and `one_street` change a probability by 0.12 and 0.13 | pass; one of the six graphs, `no_street`, was stopped at 100 s |
| 6 | Intervention: a missed CSJ ID set to clear, to absent | pass: within 0.001 | not run on a real slice; passes on small models |
| 7 | Counterfactual: would it have been detected if clear? | pass: within 0.001 of the value by hand | as 6 |
| 8 | Inspectable | not done: the inspector does not read a causal solver yet (§6) | as `bnlearn` |

**What the brute-force sum found.** Before it, `bnlearn` was off by up to 0.04 in an ID and 0.32 in a state. Two causes, both fixed:
- The length of a CSJ ID in view was measured with points 4 m apart, which misjudges whether a road was seen whole. It is now exact. The
  multi-hypothesis solver uses the same function, so **the results of `solve_slices` change and it must be rerun.**
- The share of an intersection in view assumed one straight frame edge. It is now the exact area.

**Which solver is closer.** The two treat an intersection at the frame edge differently, so each was compared with a brute-force sum under its
own rule. The best IDs are the same everywhere. Six slices, largest difference:

| | a set of IDs | a CSJ ID's state | position |
|---|---|---|---|
| `bnlearn` | 0.0001 | 0.0001 | 0.00 m |
| `multi_hypothesis` | 0.14 | 0.28 | 3.2 m |

**Size.** `bnlearn` at 1 m needs up to 7.5 GB, and over 12 GB with the height step halved too. Some slices with few detections
are slower than the fullest one, up to 22 s, because fewer positions can be ruled out.

### Stage B: how to run it

On the project machine, with the flight data of `solve_slices` in place. It changes nothing but its own folder. Every
run is left to finish, to see how long it takes. Only one that needs more than 80 % of the machine's memory fails. `report.json` is
written after every run, so stopping the command keeps what was done.

```bash
uv sync --extra dev --extra viz --extra ml --extra dvc --extra causal --extra scm
```
```bash
uv run dvc repro --single-item check_causal_solvers
```
```bash
git add dvc.lock out/phase3/causal_check && git commit -m "Stage B of the causal solver check" && git push
```

It takes the slice with the most CSJ IDs, intersections and detections, from the simulator's stored prediction. `report.json` has checks 2 to 5.
Check 1 cannot be repeated there: the brute-force sum grows fourfold with each CSJ ID. Instead the two libraries check each other.

## 6. After a go

1. `solve_slices` and the filter loop take a `SliceSolver`, and `params.yaml` names the solver and its graph file.
   A run can then compare solvers and graphs as it compares noise sets today.
2. Guards, as tests: the inspector's graph is the solver's graph; one intervention and one counterfactual on a real slice.
3. The multi-hypothesis solver stays selectable, for localization only: it shows that if localization
   is the only objective, the two are equivalent.
4. `phase3_n4_math.md`, `INTEGRATION_PLAN.md` §3.5 and §7, and `CLAUDE.md` decision 6 are rewritten to match.
5. The topology study (§4).
6. N5 as a factor graph, connected to the causal model as in §4.1.

**Comparison solvers.** The current solver uses nearly the same probabilities, so it checks the new one
but cannot show that causal modelling helps. That needs a conventional baseline without hidden
occlusion or street links, and the planned SLAM baseline.

## 7. Decisions

| # | Decision | Recommendation | Answer |
|---|---|---|---|
| 1 | The pass limits of §5, above all 8 GB and 10 s | as proposed | approved |
| 2 | What a removed edge means (§4) | - | not a separate decision: the new topology says it. The node keeps its remaining inputs |
| 3 | A departure from a planned method needs an explicit decision, as a rule in `CLAUDE.md` | add it | added |
| 4 | The noise assumption behind counterfactuals (§4) | keep it, and state it with every counterfactual | yes; assumptions are to be explicit in the graph |
