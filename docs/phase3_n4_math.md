# The slice solver, step by step

Every formula the N1-N5 code evaluates today, in the order it evaluates them, with the function
that does it. [`phase3_n4_design.md`](phase3_n4_design.md) has the diagram and the reasons;
[`phase3_feature_extraction_plan.md`](phase3_feature_extraction_plan.md) §6 has the original plan.
Where they differ, this page describes the code. Change it in the same commit as the code.

Code is in `src/csnav/causal_model/`: `slice_problem.py` arranges the evidence, `hypothesis_search.py`
proposes sets of IDs, `hypothesis_score.py` scores each, and `association.py` `solve_slice` turns the
scores into probabilities (`solution.py`). Settings are `causal_model:` in `params.yaml`:
`mechanisms` (shared) and `noise_sets` (one value per set).

- [1. Notation](#1-notation)
- [2. N1: prediction](#2-n1-prediction)
- [3. Streets and rows before the frame](#3-streets-and-rows-before-the-frame)
- [4. What a set of IDs is](#4-what-a-set-of-ids-is)
- [5. Position from the matched detections](#5-position-from-the-matched-detections)
- [6. Rows: what is seen given the state](#6-rows-what-is-seen-given-the-state)
- [7. Intersections](#7-intersections)
- [8. Partial detections](#8-partial-detections)
- [9. Putting it together](#9-putting-it-together)
- [10. What is reported](#10-what-is-reported)
- [11. Searching the sets of IDs](#11-searching-the-sets-of-ids)
- [12. The two-stage variant](#12-the-two-stage-variant)
- [13. Approximations](#13-approximations)

## 1. Notation

Frame: slice ENU, meters, origin on the ground below the predicted position.

| Symbol | Meaning |
|---|---|
| $`t`$, $`\Delta t`$ | slice, and seconds since the previous one |
| $`k`$, $`j`$, $`d`$, $`q`$ | CSJ row, mapped intersection, road detection, junction detection |
| $`\delta = (e, n, s)`$ | true position minus prediction: east and north (m), and $`s = h/\hat h - 1`$, the relative error of the height above ground |
| $`T_\delta(p) = (1+s)\,p + (e,n)`$ | where a ground point projected to $`p`$ through the prediction really is (flat ground) |
| $`\theta`$ | a set of IDs: which detections show which rows and intersections |
| $`g`$, $`g(k)`$ | street, and the street of row $`k`$: its `STREETMASTERID`, else its name (`ExpectedRoad.street`) |
| $`S_g, O_k`$ | hidden state of a street and of a row: clear, partial, hidden, or absent (not there as mapped) |
| $`O_j`$ | hidden state of an intersection: clear, partial or hidden |
| $`V_k(\delta)`$ | meters of row $`k`$ inside the camera footprint if the error is $`\delta`$: the exact length of its straight pieces |
| $`L_d, W_d, \beta_d, m_d`$ | a detection's length, median width, bearing, and the point halfway along its centerline |
| $`W_k, \beta_k`$ | a row's recorded `FOCWIDTH` and bearing |
| $`\lambda_{road}, \lambda_{int}`$ | false detections per m² (`fp_road_per_m2`, `fp_junction_per_m2`) |
| $`U = \frac{1}{180}\cdot\frac{1}{W_{max}-W_{min}}`$ | density of the bearing and width of a detection that is not matched (`width_range_m`) |

## 2. N1: prediction

`scene_graph/predict.py`. Simple kinematics: the previous estimate plus the planned velocity
times the elapsed time. $`\tau(s)`$ is the point of the active route at arc length $`s`$,
$`\Pi_\tau`$ the arc length of the route's nearest point, $`v_\tau`$ the planned speed.

```math
s_{t-1} = \Pi_\tau(\hat x_{t-1|t-1}),\qquad s_t = s_{t-1} + v_\tau(s_{t-1})\,\Delta t
```
```math
\hat x_{t|t-1} = \hat x_{t-1|t-1} + \big(\tau(s_t) - \tau(s_{t-1})\big)
```

The bracket is velocity times time on a straight leg, and the planned displacement across a turn.
Any point inside the tube is a valid state, so an offset to the side of the route, or in height, is
kept: the prediction moves parallel to the route. The planned direction sets where the footprint
is centered; its rotation comes from the measured attitude. $`s_t`$ is used only for the velocity
and to pick the manifest window.

```math
P_{t|t-1} = \mathrm{diag}(\sigma_{lat}^2, \sigma_{lat}^2, \sigma_v^2),\qquad
\sigma_{lat} = r_{tube}/2.448,\qquad \sigma_v = r_{vert}/1.960
```

The covariance is the tube's in every slice; $`P_{t-1|t-1}`$ is not carried forward (design note
§8, item 1). In $`\delta`$, the prior is $`\mathcal N(0, \Sigma)`$ with
$`\Sigma = \mathrm{diag}(\sigma_{lat}^2, \sigma_{lat}^2, (\sigma_v/\hat h)^2)`$.

## 3. Streets and rows before the frame

`streets.py` `StreetBelief`, `Mechanisms.row_rates`, `row_given_street`, `row_later`.

**A row on its own.** With $`a`$ = `absent_rate` and $`\pi(W_k)`$ the hand-labeled rates for the
row's width (`occlusion_prior`):

```math
\pi^+_k = \big((1-a)\,\pi_{clear},\ (1-a)\,\pi_{partial},\ (1-a)\,\pi_{hidden},\ a\big)
```

**A row given its street.** With probability $`\gamma`$ = `row_follows_street` the row is in the
state of its street, else in one drawn for itself:

```math
P(O_k = o \mid S_{g(k)} = s) = \gamma\,\mathbf 1[o=s] + (1-\gamma)\,\pi^+_k(o)
```

A street not known from an earlier slice starts from the mean of $`\pi^+_k`$ over its candidate
rows. A street with one row changes nothing for that row. Given their streets, rows are
independent, so everything one row says about another of its street goes through $`S_g`$.

**From slice to slice.** What is handed on is $`P(S_g)`$ and the table $`P(O_k\mid S_{g(k)})`$, both
after the frame. The street's condition does not change. With $`c`$ = `occlusion_change_per_s`, a
row's occlusion stays as it was with probability $`(1-c)^{\Delta t}`$ and is otherwise drawn again
given its street. Whether the row is there never changes. For $`o \ne`$ absent:

```math
P_t(o\mid s) = (1-c)^{\Delta t}\,P_{t-1}(o\mid s) + \big(1-(1-c)^{\Delta t}\big)\,\big(1-P_{t-1}(absent\mid s)\big)\,
\frac{P(O_k=o\mid S=s)}{\sum_{o'\ne absent}P(O_k=o'\mid S=s)}
```

$`c = 0`$ freezes the occlusion, $`c = 1`$ forgets it. A row that was not a candidate before starts
from $`P(O_k\mid S_{g(k)})`$, so it already profits from what earlier slices found of its street.
The row's prior in this slice is $`\pi_{k,t}(o) = \sum_s P(S_{g(k)}=s)\,P_t(o\mid s)`$.

## 4. What a set of IDs is

**Rows that look like one road** (`slice_problem.group_runs`, `street_topology.street_runs`). CSJ rows of one street
with the same width whose ends are within 0.5 m are joined into a run, because the segmenter
draws them as one ribbon. Row $`k`$ occupies $`[a_k, b_k]`$ along its run.

**Match.** A detection is matched to rows *first..last* of one run. Its middle is projected onto
the run at arc length $`c_d`$, so it lies on $`[c_d - L_d/2,\ c_d + L_d/2]`$. If the error is
$`\delta`$ instead of the one used for the projection, it slides by

```math
u_d(\delta) = \mathbf t\cdot\big(T_\delta(m_d) - T_{\delta_0}(m_d)\big)
```

with $`\mathbf t`$ the run's direction there. The rows are the right ones if the slide falls in a
window $`[u_{lo}, u_{hi}]`$ in which the first row holds the detection's start and the last row its
end. The detection is first shortened at both ends by `end_tolerance_m`, so it may run past a
row's end by that much. Row boundaries are softened with $`\sigma_e = 2`$ m.

**Who may be matched.** `CleanRule` (design note §4.3) decides whether a detection may be matched
and so set position. `occluded_roads: localize` lets every detection be matched. Every road
detection with a centerline that is not matched, clean or not, is in the **pool** (§8).
Two matches may not overlap on a run by more than `end_tolerance_m`.

**Intersections.** Each junction detection shows one mapped intersection, or is false. No
intersection is shown twice.

**Topology.** If a road detection touches a junction detection in the image, its row must meet
that intersection on the map. Each violation multiplies by $`\epsilon_T`$ = `topology_penalty`:

```math
T(d, K) = \prod_{q \text{ touched by } d,\ q \to j} \begin{cases}1 & \text{a row of } K \text{ meets } j\\ \epsilon_T & \text{otherwise}\end{cases}
```

It applies to matches ($`K`$: the matched rows) and to pieces ($`K`$: the one row).

## 5. Position from the matched detections

`localization.py`, `SliceProblem.fit`, `hypothesis_score._locate`. Each measurement is linear,
$`z = H\delta + \varepsilon`$. $`\mathbf n`$ is the row's normal and $`p_k`$ the foot point of the
detection's middle on it.

| Measurement | $`z`$ | $`H`$ | Standard deviation |
|---|---|---|---|
| Offset across the road | $`\mathbf n\cdot(p_k - m_d)`$ | $`(\mathbf n^\top,\ \mathbf n\cdot m_d)`$ | `localization_sigma_m` |
| Width | $`W_d/W_k - 1`$ | $`(0, 0, -1)`$ | `width_rel_sigma` |
| Intersection center | $`q_j - m_q`$ | $`(I_2,\ m_q)`$ | `center_sigma_m` if seen whole, `center_part_sigma_m` if seen in part |

Each is added with a Kalman update, which gives the belief and the density of the measurement:

```math
\nu = z - H\mu,\quad S = H P H^\top + R,\quad K = P H^\top S^{-1},\quad \mu' = \mu + K\nu,\quad P' = P - K H P
```
```math
\ln p(z) = -\tfrac12\big(\nu^\top S^{-1}\nu + \ln|S| + \dim(z)\ln 2\pi\big)
```

Because the measurements are linear, their order does not matter. Roads that curve are projected
again once from the updated position. The sum of the $`\ln p(z)`$ is the term "position, width".

The bearing says nothing about position, so it is a separate factor, as is the change of units of
the width:

```math
F_d = \mathcal N(\beta_d - \beta_k;\ 0,\ \sigma_\beta^2)\cdot\frac{1}{W_k}
```

For a row with no recorded width, the width's density is $`1/(W_{max}-W_{min})`$ and it gives no
measurement.

> **To do for N5.** This is a Kalman update of one slice, not a factor graph. See the design
> note §8, item 5.

**Averaging over position.** What follows depends on where the aircraft is. It is averaged over a
grid of positions $`\delta_g`$ with weights $`w_g`$ covering the belief: `piece_sigma_m` apart,
out to 3 standard deviations, height at its mean given east and north (`belief_nodes`).

## 6. Rows: what is seen given the state

`hypothesis_score._row_evidence`. A row is in view at $`\delta_g`$ if $`V_k \ge`$ `min_visible_m`. The matches that
include it cover $`c_k`$ meters of it.

| Seen of the row | When | Factor, by state $`o`$ |
|---|---|---|
| whole | one match, $`c_k \ge`$ `whole_coverage` $`\cdot V_k`$ | $`P(\text{whole}\mid o)`$ |
| a stretch | $`n \ge 1`$ matches, otherwise | $`P(\text{stretch}\mid o)^n`$ |
| none | no match | $`P(\text{none}\mid o)`$ |

The probabilities are the noise set's `outcomes`. Each is multiplied by $`e^{-r_o}`$, with
$`r_o`$ = `piece_rate[o]`: the part of the Poisson probability of the pieces that does not depend
on where they are (§8). Out of view, the factor is 1 with no match and $`10^{-9}`$ with one.
Nothing is ever detected of an absent row: "none" has probability 1, the others $`10^{-9}`$.
Call the result $`\ell_k(o; \delta_g)`$.

**The street** (`RowStates`). Each row says $`m_k(s) = \sum_o \ell_k(o)\,P_t(o\mid s)`$ about its
street. Together, for a street $`g`$ with rows $`K_g`$:

```math
Z_g(\delta) = \sum_s P(S_g=s)\prod_{k\in K_g} m_k(s),\qquad
P(S_g = s) \leftarrow \frac{P(S_g=s)\prod_{k\in K_g} m_k(s)}{Z_g}
```

A row's state takes in its own evidence and what the *other* rows say about the street:

```math
P_k(o) \propto \ell_k(o)\sum_s P_t(o\mid s)\;P(S_g=s)\prod_{k'\in K_g,\,k'\ne k} m_{k'}(s)
```

So a detected row rules out that its street is absent, which lowers $`P(absent)`$ of every other row of
the street, at most by the factor $`1-\gamma`$ before the frame's own evidence on that row. Rows that
are all missed raise each other's $`P(absent)`$.

A matched detection also has to lie at its rows, anywhere along their visible length:

```math
M_d(\delta_g) = \frac{\Phi\big((u_{hi}-u_d)/\sigma_e\big) - \Phi\big((u_{lo}-u_d)/\sigma_e\big)}{\max\big(\sum_{k} V_k,\ L_d\big)}
```

## 7. Intersections

This is how rows affect each other. An intersection has no threshold of its own: whether its
center can be trusted follows from the state of the rows that meet there.

**State given the rows** (`SliceProblem._junction_model`). With probability $`\alpha`$ =
`junction_follows_rows` the disc is covered like one of its $`n_j`$ rows, picked at random;
otherwise it is clear. An absent row covers it like a hidden one. Then it is raised to at least $`o^{map}_j`$, the state for the share of its
disc that other discs cover *on the map* (`state_cutoffs`: 15 % makes it partial, 75 % hidden):

```math
P(O_j = o \mid \{O_k\}) = (1-\alpha)\,\mathbf 1\big[o = \max(\text{clear}, o^{map}_j)\big] + \frac{\alpha}{n_j}\sum_{k \in j} \mathbf 1\big[o = \max(O_k, o^{map}_j)\big]
```

A row that is not a candidate takes part with the prior for an unknown width.

**What is seen given the state.** $`P(x \mid O_j)`$ for $`x \in`$ {whole, part, none} is the noise
set's `junction_outcomes`. The outcome decides how well the center is measured (§5). A detection
whose disc is cut by the frame edge was seen in part; for the others both are possible and both
are solved. Each combination over the matched intersections is a **variant** with its own
position (`hypothesis_score._variants`; up to 8 are kept, dropping those $`e^{7}`$ times less likely than the best).

Together these are linear in the rows' states:

```math
P(x_j \mid \{O_k\}) = b_j(x_j) + \sum_{k\in j} g_{jk}(x_j, O_k),\qquad
g_{jk}(x, o) = \frac{\alpha}{n_j}P\big(x \mid \max(o, o^{map}_j)\big)
```

An intersection counts as in view when it is at least `min_visible_m` inside the footprint. Out of
view, "none" has probability 1.

**Legs.** Read right with probability `legs_exact`; each of the 4 other counts from 1 to 5 is
equally likely. A cut disc's count has probability 1/5 whatever the map says. A false junction
detection costs $`\lambda_{int}/5`$.

## 8. Partial detections

Every road detection in the pool is either a piece of one row or false. A row in state $`o`$
produces a Poisson number of pieces with mean $`r_o`$, spread evenly along its visible length, each
offset across the road by $`\mathcal N(0, \sigma_p^2)`$, $`\sigma_p`$ = `piece_sigma_m`. False
detections are Poisson with density $`\lambda_{road}`$. So detection $`d`$ has density

```math
D_d(\{O_k\};\delta_g) = U\Big[\lambda_{road} + \sum_k r_{O_k}\,\underbrace{\frac{\mathcal N\big(\mathrm{dist}(T_{\delta_g}(m_d), k);\,0,\,\sigma_p^2\big)}{\max(V_k, 1)}\,T(d,\{k\})}_{\rho_{dk}}\Big]
```

A row out of view contributes nothing. Like an intersection, $`D_d`$ is linear in the rows'
states. This is what a partial detection does:
- it raises the probability of positions, and so of sets of IDs, that put a row under it;
- it raises the probability that this row is partial, which through §7 changes what is expected
  of the row's intersections, and through them the other rows;
- if it touches a matched intersection, $`\epsilon_T`$ favors the rows that meet there.

Its middle is never a measurement in §5, so it does not move the position of a set of IDs.
Its width and bearing are not used either: they enter only through the constant $`U`$, because the
width and direction of a broken piece are unreliable. With `occluded_roads: ignore` detections
that are not clean are dropped and $`r_o = 0`$.

## 9. Putting it together

At each $`\delta_g`$, start from $`P_k(o)`$ (§6) and take in the factors one at a time
(`RowStates.absorb`): first every intersection, then the pool, clean detections first. For a factor
$`f = b + \sum_k g_k(O_k)`$ over rows with current probabilities $`P_k`$:

```math
E_k = \sum_o P_k(o)\,g_k(o),\qquad Z_f = b + \sum_k E_k,\qquad
P_k(o) \leftarrow P_k(o)\,\underbrace{\frac{Z_f - E_k + g_k(o)}{Z_f}}_{\text{message } \mu_{f\to k}(o)}
```

After each factor the streets of its rows are worked out again (§6), so the next factor sees the
effect on the other rows of those streets.

The rows' states are then settled (`RowStates.settle`): twice over all factors, each message is worked out
again from everything else known about its rows. That passes what a piece said about one row on to
the rows that meet it at an intersection, and to the rest of its street. It changes the reported states, not $`Z_f`$.

The probability of a set of IDs is

```math
P(\theta\mid\text{evidence}) \propto \underbrace{\prod p(z)}_{\S5}\ \prod_{d\ \text{matched}} F_d\,T(d)\ \prod_{q}\text{legs or false}\ \cdot
\sum_g w_g \prod_{d\ \text{matched}} M_d \prod_{\text{streets}} Z_g \prod_j Z_j \prod_{d\ \text{in pool}} U Z_d
```

The page shows its logarithm split into the terms of `Hypothesis.terms`, which add up:

| Term | Contents |
|---|---|
| position, width | $`\ln p(z)`$ of the best variant |
| bearing | $`\ln F_d`$ |
| rows seen or missed | $`M_d`$ and the streets' $`Z_g`$ |
| intersections | $`Z_j`$, legs, false junctions, $`T`$ of the matches, the other variants |
| clean but unmatched | clean detections in the pool |
| partial detections | the other detections in the pool |

The weights are normalized over the sets kept by the search. The best set gives
$`\hat x_{t|t}`$, and its probability is $`P_{CA}`$.

## 10. What is reported

**P(this row \| detection).** For a matched detection, the matched rows. For one in the pool, its
probability is shared out by what each row contributes to its density, with its own message taken
out of the rows' states first (`RowStates.without`):

```math
P(d \text{ is a piece of } k \mid \theta) = \Big\langle \frac{E_k}{Z_d}\Big\rangle,\qquad
P(d \text{ is false}\mid\theta) = \Big\langle\frac{\lambda_{road}}{Z_d}\Big\rangle
```

where $`\langle\cdot\rangle`$ averages over the posterior grid. Both are then averaged over
$`\theta`$ (`row_probability`, `false_probability`). A detection with no fitted centerline has
none: it carries no evidence.

**What one partial detection changed.** Its density given everything else is a harmonic mean over
the posterior, $`\text{support}_d(\theta) = \ln U - \ln\langle 1/Z_d\rangle`$. Taking detection
$`d`$ out multiplies each set's weight by $`e^{-\text{support}_d}`$ and normalizes again
(`SliceSolution.without`). Taking out all of them drops the term "partial detections".

**Row state.** $`P_k(o)`$ after all factors, averaged over the grid and the sets where the row is in
view. **The row alone** (`occlusion_alone`) is the same with $`P(S_g=s)`$ as it was before the frame in
place of what the street's other rows say. **Street state.** $`P(S_g)`$ after all factors. **Intersection state.** The first formula of §7 applied to the rows' states without the
intersection's own message, times $`P(x_j\mid O_j)`$, normalized.

**Whole or in part.** The posterior share of the variants in which the disc was seen whole.

## 11. Searching the sets of IDs

`hypothesis_search.search`. Scoring every set is not possible, so a beam search proposes `beam_width` partial sets
and `max_hypotheses` complete ones, which §5-§9 then score in full.

1. **Gate.** A match is considered if its offset and its bearing error are within
   $`\sqrt{\chi^2_{1,P_G}}`$ standard deviations and its rows have probability above
   $`10^{-4}`$ under the prediction. An intersection: $`\nu^\top S^{-1}\nu \le \chi^2_{2,P_G}`$,
   with the noise of a disc seen in part. $`P_G`$ = `gate_probability`.
2. **Junction detections in turn**: each candidate intersection, or false.
3. **Road detections, longest first**: each considered match, or the pool.
4. After each detection, the best `beam_width` partial sets are kept. The score is $`\ln p(z)`$,
   $`F_d`$, $`T`$, legs, and approximations of the rest: $`\ln\frac{1-P(none)}{P(none)}`$ per
   matched row or intersection from the prior, and the pool's density averaged over the prior.

The approximations decide only which sets are looked at, not their final probability.

## 12. The two-stage variant

`solver.mode: two_stage`. Each detection is judged against the prediction alone:
- "position, width" is the sum of each road's $`\ln p(z)`$ under the prior, not of all together;
- every factor of §6-§8 is averaged over the prior $`\mathcal N(0,\Sigma)`$ separately, instead of
  sharing one grid position;
- position is computed as in §5 once the best set is chosen.

So roads cannot confirm each other's place, and a partial detection says little: the prior is tens
of meters wide.

## 13. Approximations

- **Flat ground, known attitude.**
- **Height is barely corrected.** Width is the only measurement that says much about height, and its noise
  (7 to 8 %) is larger than the prior's 6 % on the dev flight. With the network's masks the height error stays near the
  prediction's (design note §8, item 7).
- **No loops** (§9). The solution is exact as long as the streets, rows, intersections and pieces form
  no loop. A city block with all four intersections in view is one. A brute-force sum over positions,
  the states of rows and streets, and piece origins agrees within 0.01 on the IDs and 0.02
  on the states and piece origins (`tests/causal_model/test_association.py`).
- **On real slices the error is larger than that.** Against a brute-force sum (`tests/causal_model/reference.py`) on six slices of
  the San José fixture, the best IDs are always the same, but the probability of a set of IDs is off by up to 0.14, a
  row's state by up to 0.28 and the position by up to 3.2 m. Where it comes from has not been traced. The causal
  solvers have none of it (`phase3_scm_plan.md` §5).
- **The search can miss a set.** Probabilities are relative to the sets that were kept.
- **A piece's width and bearing are ignored** (§8).
- **A network that misses a road in one frame probably misses it in the next.** The carried state
  (§3) reads that as occlusion, because label noise is taken as independent between slices.
- **Only streets and rows are carried**, not intersections: their state follows from the rows.
- **What rows share is put down to their street.** Frames of one season or place have more in common
  than that, so `row_follows_street` is measured somewhat too high (design note §4.4).
- **A road missed again and again looks absent**, as it looks occluded.
- **Detection scores, disc radius, and where along a road its width changes are not used.**
