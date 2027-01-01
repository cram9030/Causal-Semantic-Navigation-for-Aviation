# Plan: a slice solver that is a structural causal model

**Status (2027-01-01): plan, nothing built.** Decisions in §7 are open. No code is written before they are made.

## 1. Why

The N4 solver in `causal_model/` is a hand-written multi-hypothesis Bayesian solver. Its probabilities
are written from cause to effect, but the graph in `slice_dag_spec.py` is only drawn: removing an edge
changes the picture and not the answer. It has no `do(...)` and no counterfactual. That is not the
structural causal model (SCM) this project is about.

**What the replacement must do**

| # | Need |
|---|---|
| R1 | The graph and its mechanisms are the model. The solver, the diagram and the inspector all read that one object |
| R2 | Infer hidden states (position, identities, occlusion of rows, streets and intersections) from partial evidence |
| R3 | Answer `do(...)` |
| R4 | Answer counterfactuals: same slice, same noise, one thing changed |
| R5 | **The graph is an input.** Nodes and edges can change without changing code, to study how connection density and the choice of nodes affect the results |
| R6 | Run on real slices in acceptable time and memory |

## 2. Survey

Searched on 2027-01-01: PyPI, the published software of the Peters and Schölkopf groups, and papers
on SCM and counterfactual software. "Tested" means run on our toy slice (§3). The rest is from
documentation. No survey paper comparing SCM libraries was found, so this list may still miss some.

**Can solve a known model with hidden states**

| Library | R2 hidden states | R3 `do` | R4 counterfactual | Notes | Verdict |
|---|---|---|---|---|---|
| [ChiRho](https://basisresearch.github.io/chirho/tutorial_i.html) on Pyro | yes, tested | yes, tested | yes, tested | Mechanisms are functions. Last release 2025-04. Runs on our Python 3.10 | **Go/no-go** |
| [bnlearn](https://pypi.org/project/bnlearn/) (Python, on pgmpy) | yes, tested | yes, tested | no function; tested with a twin node added by hand | Mechanisms are tables. Needs Python 3.12 | **Go/no-go** |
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
| [DoWhy-GCM](https://jmlr.org/papers/v25/22-1258.html) | Janzing and colleagues; he co-wrote *Elements of Causal Inference* with Peters and Schölkopf | Testing a graph against data and attributing changes. No query for hidden states was found |
| [Invariant causal prediction](https://web.math.ku.dk/~peters/code.html) | Peters (R) | Which causes of a detection error hold in every environment. Our imagery vintages are such environments |
| [Structural intervention distance](https://web.math.ku.dk/~peters/code.html) | Peters (R) | How different two graphs are in their predictions about interventions: an axis for R5 besides edge count |
| [Causal Chambers](https://arxiv.org/abs/2404.11341v1) | Gamella, Peters, Bühlmann | Real data with a known causal graph, to test a method. Not navigation |
| [sempler](https://github.com/juangamella/sempler) | Gamella, Bühlmann and others | Samples from an SCM; no inference of hidden states found |
| DiBS, AVICI | Lorch, Schölkopf and others | Learn a graph from data. Possible later: compare with the expert graph |
| [DeepBC](https://github.com/rudolfwilliam/DeepBC) | Kladny, von Kügelgen, Schölkopf, Muehlebach | Backtracking counterfactuals with neural mechanisms; research code |
| [Causal normalizing flows](https://github.com/psanch21/causal-flows) | Javaloy, Sánchez-Martín, Valera | Learned mechanisms; the repository calls itself outdated |

*Elements of Causal Inference* is [free to download](https://library.oapen.org/handle/20.500.12657/26040).

## 3. What the toy slice showed

Scratch code, not in the repository. Five CSJ rows, two clean detections, no intersections, 7,056
positions. **One** description of the graph was given to both libraries. Each mechanism receives
only the parents the graph gives it. P(A1) is the probability that the first detection is row A1;
P(O partial) that the missed row O is partly covered.

| Graph | Edges | Table cells | P(A1) | P(O partial) | ChiRho | bnlearn |
|---|---|---|---|---|---|---|
| Base | 29 | 10 million | 0.390 | 0.538 | 0.9 s | 0.5 s |
| No street → row edges | 24 | 10 million | 0.510 | 0.650 | 0.6 s | 0.4 s |
| No occlusion or street nodes | 19 | 2.7 million | 0.510 | - | 0.2 s | 0.1 s |
| All rows share one street | 29 | 10 million | 0.507 | 0.376 | 0.8 s | 0.5 s |
| Base, with counting nodes | 39 | 1 million | 0.390 | 0.538 | 0.8 s | 0.1 s |

- Both libraries gave the same numbers to four decimals for every graph.
- **The topology matters.** Street edges move P(A1) from 0.51 to 0.39.
- **An occlusion node that is not linked to other rows changes no identity.** Rows 2 and 3 agree.
- **More edges can mean smaller tables.** "Seen" depends on every detection's identity. A chain of
  nodes that counts a row's detections gives the same answer with a tenth of the cells.
- With four detections (the two used twice) the base graph needs 370 million cells. bnlearn was not
  tried, and ChiRho ran out of its 14 GB limit. **ChiRho's functions do not avoid this by
  themselves:** exact enumeration builds the same table. With counting nodes both solved it:
  bnlearn in 2 s, ChiRho in 16 s.

So table size is a property of the topology more than of the library. ChiRho's
remaining advantages are continuous variables, approximate inference and built-in counterfactuals.

Not shown yet: intersections, height, partial detections in both libraries, a real slice.

## 4. The graph as an input

One YAML file per graph, in `configs/slice_graphs/`, chosen by `params.yaml`:

```yaml
name: no_street
extends: base
remove_edges: [[street_state, occ]]
```

`base.yaml` lists every node with its plate (slice, street, row, intersection, detection), its
mechanism's name, whether it is hidden or observed, and its parents.

1. **One builder** expands the plates for a slice into a `networkx.DiGraph` with a mechanism on each node.
2. **Mechanisms** are functions in one registry, with values from the existing noise sets. A mechanism
   declares which parents it can use. A graph that gives it an unknown parent is refused.
3. **Two thin back ends** turn that graph into a ChiRho model (calls the function) or a bnlearn model
   (evaluates the function into a table). Neither holds causal knowledge of its own.
4. **The diagram and inspector** are drawn from the same expanded graph.

**What a removed edge means** has to be fixed, or variants cannot be compared. Proposal: the child
keeps its average behavior, with the missing parent averaged out over its prior. The comparison then
shows only the lost dependency. Refitting the child's mechanism to data is a second, separate mode.

**The later study** compares graphs by edges per node, largest table, and structural intervention
distance, against identity log loss, position error, NEES, occlusion scores on the hand labels, and
time. It needs harder slices: the smoke test already gets 210 of 210 identities right, so counting
right answers would not tell graphs apart.

## 5. Go/no-go check

Both back ends, the same graph file, the same evidence, the existing `expert` noise values.
Code lives in `experiments/scm_go_no_go/` and is deleted or replaced afterwards.
bnlearn runs in its own Python 3.12 environment and reads the evidence from a file.

| Stage | Slice | Runs |
|---|---|---|
| A | Real San José streets from the test fixtures: 5 rows, 3 streets, 2 intersections, 3 road and 2 intersection detections; masks without errors | in this repository, no download |
| B | The fullest slice of the dev flight, with the network's masks (about 12 rows) | needs the evidence of one slice exported on the project machine |

Stage B starts only if at least one library passes A. The model includes what the toy left out:
intersections, partial detections, one detection showing several rows, and height.

| # | Check | Pass (proposed) |
|---|---|---|
| 1 | **Right answer.** Against an independent brute-force sum on stage A | every identity and state probability within 0.001 |
| 2 | **Fine enough.** Halving the position and height spacing | no identity probability moves by more than 0.01 |
| 3 | **Fits.** Peak memory, stage B | at most 8 GB |
| 4 | **Time**, stage B, CPU | at most 10 s per slice |
| 5 | **The graph is the model.** The five graphs of §3 from files alone | answers change where the graph says they should, and only there; both libraries agree within 0.001 |
| 6 | **Intervention.** `do(a row is clear)` and `do(identity of d = k)` | equals the brute-force sum with that mechanism replaced |
| 7 | **Counterfactual.** "Would the missed row have been detected if clear?" given the whole slice | equals a hand-built twin model |
| 8 | **Inspectable.** Every number shown for a node | read from the model, not computed beside it |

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

## 6. After a go

1. Graph files, mechanism registry, builder and the chosen back end in `causal_model/`.
2. Guards, as tests: removing any edge of a used graph changes the solver's model; the inspector's
   graph is the solver's graph; one intervention and one counterfactual on a real slice.
3. `solve_slice` uses the causal model. The current solver stays as a comparison only.
4. `phase3_n4_math.md`, `INTEGRATION_PLAN.md` §3.5 and §7, and `CLAUDE.md` decision 6 are rewritten to match.
5. The topology study (§4).
6. N5 as a factor graph. How it stays connected to the causal model is designed before it is built.

**Comparison solvers.** The current solver uses nearly the same probabilities, so it checks the new one
but cannot show that causal modelling helps. That needs a conventional baseline without hidden
occlusion or street links, and the planned SLAM baseline.

## 7. Decisions needed

| # | Decision | Recommendation |
|---|---|---|
| 1 | The pass limits of §5, above all 8 GB and 10 s | as proposed |
| 2 | What a removed edge means (§4) | average the parent out first; refit as a second mode |
| 3 | A departure from a planned method needs an explicit decision, as a rule in `CLAUDE.md` | add it |
