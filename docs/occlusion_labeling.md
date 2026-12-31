# Labeling road occlusion by hand

**Status (2026-12-30).** All four steps are built and tested: sampling, statistics and imagery fetching
(1-2), the labeling page (3, §10), the summary stage and the feature-map layer (4, §11). The pooled rates are
the causal model's occlusion prior ([`phase3_n4_design.md`](phase3_n4_design.md) §4.2). They are copied into
`params.yaml` by hand; `tests/causal_model/test_association.py` fails when the summary moves away from them.

| Module (`src/csnav/occlusion_labels/`) | Holds |
|---|---|
| `config.py` | settings, width classes, states |
| `rows.py` | rows and junctions of a window, outlines, covered share |
| `statistics.py` | the model, stopping rule, forecast, agreement; plain numbers only |
| `storage.py` | label files |
| `sampler.py` | group samples, next window |
| `tiles.py` | finding and fetching a window's imagery |
| `project.py` | all of these set up from `params.yaml`; what changed under a saved label |
| `summary.py` | what the finished labels say, as numbers |
| `server.py` | the page's local JSON API; the page itself is `viz/occlusion_labeler.py` |

**Purpose.** The slice causal model gives every CSJ row in view (one record of CSJ Streets, keyed by
`OBJECTID`) a hidden occlusion state: `clear`, `partial` or `hidden`. Its prior is measured here.
Neither the ground truth (drawn from CSJ geometry, blind to trees) nor the segmenter (a hidden road
and a missed one look the same) can supply it. A person looking at the image can.

**These labels are evaluation data.** They never reach the panoptic ground truth, the split manifest,
or segmentation training or evaluation. `segmentation` sits below `occlusion_labels` in the import
order and the runtime path is barred from it, so `tests/test_architecture.py` fails on either import.

## 1. Sampling

| | Rule |
|---|---|
| Window | A spatial-test block plus a one-cell ring, about 150 m across, as in `segmentation/windows.py`. It must lie wholly inside `occlusion_labels.aoi` |
| Held out | Test blocks only, and a ring no wider than `buffer_tiles`, so no cell was trained on; hold-out vintages only |
| Order | `window_rank`: the stable hash the calibration windows use, the same in both vintages. Location alone decides it |
| Counted row | At least `min_visible_m` (10 m) of centerline in the window, outside junction circles. Rows merged into one road in the labels stay separate |
| Group | Vintage x width class of the recorded curb-to-curb width. Rows without a recorded width are in no group and are listed separately |
| A group's sample | The windows containing that group, in hash order, without gaps, up to the first point where the stopping rule holds |
| Next window | The first in hash order that an unfinished group still needs, one vintage after the other, so the same place is not seen in both years back to back |

Details that keep the rates unbiased:

- **The sample is recomputed from the files, never stored.** Replaying a group's windows in order gives
  the same stopping point every time, also after a label is changed.
- **A window can only be skipped for missing imagery.** There is no "skip, too hard" button: hard
  windows are often the occluded ones. Use "unsure" on the row instead.
- **Neighbouring windows share ground.** 306 of the 597 windows share an edge with another test
  window, and the two then overlap by a strip two cells (30 m) wide. A row with more than half
  its visible length inside a window that comes earlier in the order is shown but not counted again.
- **The vintages show the same places.** Per-vintage groups are unaffected. In the pooled summary, one
  place counts as one cluster, not two.

## 2. What is available

Computed here, from location alone:

| AOI | Whole test windows |
|---|---|
| Dev `aoi:` | 6 |
| Pilot AOI (`occlusion_labels.aoi`) | **597** (633 test blocks touch it; the brief's estimate was about 420) |

**Windows per group** depend on the CSJ street rows. This command fetches and counts them, in a few minutes:

```bash
uv run python scripts/count_occlusion_groups.py --params params.yaml \
    --fetch-streets --probe-imagery 100 --edges-m 12.5 18.5
```

It pins the street snapshot at `data/occlusion_labels/streets.geojson` (track it with `dvc add`, see the README), requests 100 single tiles per
vintage without keeping them, and fetches no other imagery. It prints the width histogram, windows and
rows per class for these cut-offs and for equal thirds, how many windows must be opened, and
the imagery coverage and tile size of each vintage. The same numbers go to
`out/occlusion_labels/group_counts.json`.

**Which imagery.** Windows are read from the archived GeoTIFFs in `occlusion_labels.geotiff_dir`
(`data/raw/dpw_imagery`), and missing tiles are fetched as GeoTIFFs into `occlusion_labels.imagery_dir`.
The pipeline's own imagery is stored differently (native JPEG/PNG, `imagery.output_dir`) and is not used:
a label's imagery fingerprint is a hash of its GeoTIFF files' bytes, so reading other files would mark
every finished label as changed.

**Download.** A window is 100 tiles. The committed 2026 window takes 8.0 MB as the compressed GeoTIFFs
the project stores (19.1 MB uncompressed). It was JPEG-compressed once already, so expect somewhat
more from the server.

| Windows per vintage | Disk, both vintages |
|---|---|
| 50 | about 0.8 GB |
| 100 | about 1.6 GB |
| 597 (every window) | about 10 GB |

`scripts/fetch_occlusion_imagery.py --windows 20` shows the size of the next batch, and downloads it when
`--yes` is added. Tiles already on disk are reused; new ones go to a directory of their own. The probe replaces this estimate with measured sizes.

## 3. Width classes

| Class | Curb to curb | In feet | Meant to hold |
|---|---|---|---|
| narrow | under 12.5 m | under 41 | alleys and local streets |
| medium | 12.5 to 18.5 m | 41 to 61 | collectors, downtown streets |
| wide | 18.5 m and over | 61 and over | arterials |

On the one downtown window committed here, recorded widths fall into three separate clumps (17-36, 44-54
and 69-73 ft), and these cut-offs run between them. For another area, choose them from the histogram the
command in §2 prints. Cut-offs belong in its gaps, not on a common width: a street recorded at 40 ft should
not change class over an inch. They are fixed **before labeling starts**; the page does not start while
`width_class_edges_m` is `null`.

## 4. From polygons to states

Covered share = area of (row outline ∩ union of polygons) / area of the row outline, inside the window,
outside junction circles, in local ENU meters. Junctions use their circle instead, and only circles wholly
inside the window. A row marked `shifted` uses its shifted outline, and one marked
`wrong width` its real width.

| State | Covered share | Why there |
|---|---|---|
| `clear` | under 15 % | The solver on `claude/loving-bell-theooq` counts a road as seen whole from 80 % of its length, and as clean up to 25 % width error. 15 % leaves room on both |
| `partial` | 15 % to 75 % | |
| `hidden` | 75 % and over | Stage A needs a clean stretch of 1.5 road widths. On a typical row (60 m visible, 11 m wide) that is 27 % of it, so with 75 % covered none is left |

Polygons are stored, so both cut-offs can change without relabeling.

## 5. When a group is done

**In short.** For each group (one vintage and one road width class) we want three numbers: how often its roads
are clear, partial and hidden. Labels from a sample of windows give an estimate and a range around it.
Labeling a group stops once that range is narrow enough. The one complication is that roads in the same window
tend to look alike, so 80 rows from 20 windows tell us less than 80 rows from 80 places. The method below
measures how alike they are and widens the range to match.

The settings named here are under `occlusion_labels.precision` in `params.yaml`; the code is `statistics.py`
and `sampler.py`.

**Two words used throughout this section:**

- **Row:** one piece of road in one window. CSJ Streets stores each street as many short centerline segments,
  one record (`OBJECTID`) each. A row is the part of one such segment that lies inside the window, covered or not,
  outside the intersection circles, with its full curb-to-curb width. It is one entry in the page's list of
  roads, and gets one state. So a street made of three segments in a window is three rows, and a long segment that runs
  through two windows is normally one row in each (§1 has the exception for windows that overlap). A row is
  never a line of a table, a polygon or a pixel. For the intersections group, read "intersection" for "row".
- **Point:** a percentage point, the plain difference between two percentages. From 20 % to 30 % is 10
  points. "±10 points" means that the widest of the three intervals spans at most 20 points, for example 18 %
  to 38 %. It does not mean 10 % of the rate, and it has nothing to do with the points of a polygon.

### 5.1 What goes in

Each window of a group's sample (§1) contributes one line: its number of clear, partial and hidden rows in
that width class, for example `(2, 1, 1)`. Left out of those counts:

| Row | Why | Still reported |
|---|---|---|
| under `min_visible_m` in view | too little to judge | no |
| already counted in an earlier window | one road, one count | no |
| marked unsure | no state to count | yes, with a warning above `unsure_warn_share` (10 %) |
| map error with no usable outline (§6, rule 10) | a share of the wrong outline means nothing | yes |

A window whose rows are all left out stays in the sample but adds no information, and does not count toward
the minimum number of windows.

### 5.2 Why rows cannot simply be added up

A leafy street shades every row in its window, and one image shows one season. If the first row in a window is
hidden, the next probably is too. Here are two made-up groups with **the same totals**: 20 windows of 4 rows,
40 clear, 20 partial, 20 hidden.

| | Rows in each window | ρ found | Clear | Partial | Hidden | Precision | Done? |
|---|---|---|---|---|---|---|---|
| Mixed | `(2, 1, 1)` in all 20 | 0.03 | 49 % (40-58) | 26 % (18-34) | 26 % (18-34) | ±9 | yes |
| Alike | `(4, 0, 0)` in 10, `(0, 4, 0)` in 5, `(0, 0, 4)` in 5 | 0.89 | 49 % (32-66) | 26 % (12-41) | 26 % (12-41) | ±17 | no |

In the second group each window really gives one answer, repeated four times. Adding up its rows (a "plain
Dirichlet") would claim ±9 for both.

### 5.3 The model

It is a hierarchical Dirichlet-multinomial. For window *w* with *n_w* counted rows:

```
rates    p   ~ Dirichlet(1, 1, 1)              clear, partial, hidden
sharing  ρ   ~ Beta(1, 3)                      how alike rows in one window are
window   θ_w ~ Dirichlet(p · (1/ρ - 1))        this window's own rates
counts   k_w ~ Multinomial(n_w, θ_w)
```

- **p** is the answer: the group's three rates, which add up to 1.
- **θ_w** says that every window has rates of its own, scattered around p. A leafy window has a high hidden
  rate, an open one a low rate.
- **ρ** (rho, 0 to 1) sets how far they scatter. It is the correlation between two rows of one window. At 0
  every window has the group's rates and rows are independent; at 1 all rows in a window are copies.
- **k_w** is what was labeled.

ρ is not a setting: it is estimated from the labels together with p. As a rule of thumb, *n* rows in one
window are worth *n* / (1 + (*n* - 1) ρ) independent ones. At ρ = 0.4, 4 rows are worth 1.8. That is why
another window helps more than more rows in the same one.

**Starting assumptions (priors).** Before any label, every mix of the three rates is equally likely
(`prior_alpha: 1`), which weighs about as much as three rows. For ρ, low to moderate values are more likely
than high ones (`rho_prior: [1, 3]`, average 0.25). Neither decides the result: on a made-up group of 20
windows and 80 rows, Beta(1, 1) or Beta(1, 9) for ρ, or 0.5 or 2 for `prior_alpha`, moved no rate by more than
about 1 point and left the precision between ±10.3 and ±10.9.

### 5.4 From the model to an estimate and an interval

1. List every combination of p (steps of 1 %) and ρ (steps of 5 %).
2. For each one, work out how probable the labeled counts would be. θ_w never has to be guessed: it is
   averaged over by an exact formula.
3. Multiply by the priors and scale the results to add up to 1. This is the posterior: how plausible each
   combination is, given the labels.
4. For each state, the **estimate** is the average rate. The **90 % interval** (`ci`) runs from the
   5th to the 95th percentile: 5 % of the probability lies below it and 5 % above.

There is no random sampling in this, so the same labels always give the same numbers, in milliseconds.

**How to read it.** "Hidden 26 % (18-34)" means: given these labels and this model, the group's hidden rate is
between 18 % and 34 % with 90 % probability. It is a statement about the group, not about one window or one
road, and it holds for each state separately, not for all three at once.

### 5.5 The stopping rule

A group is done when all of these hold:

- **Precise enough.** Precision is half the width of the widest of the three intervals, and must be at most
  ±10 points (`target_half_width`). Near 0 % or 100 % an interval is lopsided, so its width is tested, not its
  distance from the estimate.
- **Enough windows.** At least 8 with a usable row (`min_windows`). A handful of windows cannot show how alike
  rows are, and a lucky start would look certain.
- **Enough of each state,** only if `min_rows_per_state` is set (off by default).

For example, 8 windows of 6 clear rows each are just enough: clear 92 % (79-99), ±9.9.

**Which windows count.** Windows are taken in the fixed order of §1. After each one the rule is checked, and
the sample ends at the first window where it holds. Three things follow:

- Windows finished out of order wait until the gap before them is filled.
- Windows after the one where the sample ends, opened for another group, are not used for this one.
  Otherwise the amount of data would depend on what the other groups needed.
- The replay runs again whenever labels change, so correcting a label can move the end of the sample or reopen
  a finished group.

### 5.6 Does a "90 %" interval hold the truth 90 % of the time?

Stopping as soon as the numbers look good could favour lucky samples. This was tested by simulation: choose
true rates and a true ρ, invent labels from them, apply the stopping rule, and check whether the interval
holds the true rate. Each line is 1000 such runs, and the percentages are averaged over the three states.

| True rates | ρ | Rows per window | This model | Plain Dirichlet | Windows needed (10-90 %) | Rows |
|---|---|---|---|---|---|---|
| 60 / 25 / 15 | 0 | 4 | 92 % | 90 % | 20 (16-22) | 77 |
| 60 / 25 / 15 | 0.15 | 4 | 90 % | 81 % | 24 (20-28) | 95 |
| 60 / 25 / 15 | 0.4 | 4 | 89 % | **68 %** | 34 (28-40) | 136 |
| 60 / 25 / 15 | 0.4 | 1.5 | 89 % | 84 % | 50 (43-56) | 75 |
| 85 / 10 / 5 | 0.15 | 4 | 89 % | 85 % | 16 (12-22) | 65 |
| 85 / 10 / 5 | 0.4 | 1.5 | 91 % | 88 % | 29 (18-38) | 43 |
| 40 / 30 / 30 | 0.4 | 4 | 90 % | 70 % | 34 (28-38) | 135 |

Over all 18 cases tried, this model held the truth 89-94 % of the time and the plain one 68-93 %. In the third
line, the plain model's "90 %" interval misses the truth about one time in three.

The table comes from a prototype made before labeling. `test_statistics.py` repeats two of its settings on the
built code with 250 runs each, and fails if coverage leaves 85-96 %. The simulated labels follow the model's
own assumptions, so this checks the method and the stopping rule, not whether real windows behave like that.

**What to expect:** about 15 to 50 windows and 40 to 135 rows **per group**. One window often serves several
groups. Classes with few rows per window (probably the wide roads) need the most windows.

### 5.7 The forecast of windows still needed

For an unfinished group, the page simulates 100 possible futures:

1. Draw rates and ρ from the current posterior.
2. Invent labels for the windows next in the queue. Their real row counts are used, reduced by the share of
   rows lost to unsure and map errors so far.
3. Find where the stopping rule would first hold.

The range shown runs from the 10th to the 90th percentile of those 100 answers. If the queue would run out
first, the page warns and gives the precision it would reach. Early forecasts are rough, and get better with labels.
The forecast never affects the estimates or the stopping rule.

### 5.8 Intersections and pooled numbers

- **Intersections** use the same model, one group per vintage. They are reported but never hold up the six
  road groups, so their precision may miss the target.
- **Pooled over vintages:** the two vintages show the same places, so a place's rows from both are added into
  one line and count as one window. Pooled numbers have no stopping rule of their own.

### 5.9 What the intervals do not cover

- **Labeling mistakes.** The model takes every state as correct. Repeats (§8) measure consistency separately.
- **Rows left out.** If hidden roads are marked unsure more often than clear ones, the hidden rate comes out
  too low. Hence the warning on the unsure share.
- **Similar neighbouring windows.** Rows within a window may be alike, but windows are treated as independent.
  Adjacent ones can share a street's trees, which would make the intervals somewhat too narrow.
- **Other places and seasons.** The rates describe the pilot area in these two vintages, at native image
  resolution.
- **Typical window or typical row.** The model estimates the rate of a typical window. If windows with many
  rows are more or less occluded than others, that differs from the plain share of rows. An extreme example:
  15 windows of 3 clear rows and 3 windows of 20 hidden rows give a hidden rate of 18 %, though 57 % of all
  rows are hidden. The summary (§11) gives both numbers; where they are far apart, look at the windows before
  using either as a prior.


### 5.10 References

No source was found that combines all of these parts, or that applies them to road occlusion; the simulation in
§5.6 is the direct evidence for the combination. The sources were checked by abstract or excerpt, not read in
full, so confirm a detail in the original before quoting it.

**Closest to the whole model**

- Population genetics uses the same structure (the Balding-Nichols model): subpopulations are our windows,
  allele frequencies our rates, and F_ST our ρ. [Course slides](https://si.biostat.washington.edu/sites/default/files/modules//slides_popgen.pdf)
  with λ = 1/F_ST - 1, which is our `1/ρ - 1`; [overview](https://en.wikipedia.org/wiki/Balding%E2%80%93Nichols_model).
- Steele, Court & Balding (2014), [worldwide F_ST estimates](https://discovery-pp.ucl.ac.uk/id/eprint/1456511/1/Balding.ahg12081.pdf),
  *Annals of Human Genetics*: the version with several categories on real data, reported as posterior percentiles.
- Thorson, Johnson, Methot & Taylor (2017), [effective sample size with the Dirichlet-multinomial](https://repository.library.noaa.gov/view/noaa/54865),
  *Fisheries Research* 192: how many independent samples a set of correlated ones is worth.
- Harrison, Calder, Shastry & Buerkle (2020), [Dirichlet-multinomial modelling of ecological counts](https://www.biorxiv.org/content/10.1101/711317v3.full.pdf),
  *Molecular Ecology Resources* 20(2).

**Each part**

| Part | Source |
|---|---|
| Dirichlet-multinomial (§5.3) | Mosimann (1962), [compound multinomial distribution](https://doi.org/10.1093/biomet/49.1-2.65), *Biometrika* 49 |
| The same for clustered samples (§5.2) | Brier (1980), [contingency tables under cluster sampling](https://doi.org/10.1093/biomet/67.3.591), *Biometrika* 67 |
| Dirichlet as average rates times a strength (§5.3) | [Stan User's Guide, reparameterizations](https://mc-stan.org/docs/2_27/stan-users-guide/reparameterizations.html) |
| Written with ρ, two states (§5.3) | [VGAM `betabinomial`](https://search.r-project.org/CRAN/refmans/VGAM/html/betabinomial.html) |
| *n* / (1 + (*n* - 1) ρ) (§5.3) | Kish (1965), *Survey Sampling*; [design effect](https://en.wikipedia.org/wiki/Design_effect) |
| Hierarchical model on a grid (§5.4) | Gelman et al., *Bayesian Data Analysis*, ch. 5, rat tumor example; [grid code](https://www2.stat.duke.edu/courses/Spring98/sta215/computing/hier.s) |
| Stopping at a set precision (§5.5) | [Kruschke (2013)](https://doingbayesiandataanalysis.blogspot.com/2013/11/optional-stopping-in-data-collection-p.html), [Gelman (2014)](https://statmodeling.stat.columbia.edu/2014/02/13/stopping-rules-bayesian-analysis/); a caution about default priors: [de Heide & Grünwald](https://arxiv.org/abs/1708.08278) |

The `Beta(1, 3)` prior on ρ is a choice made here, supported by the sensitivity check in §5.3, not by a source.

**The limits in §5.9**

- Labeling mistakes: Dawid & Skene (1979), [observer error rates](https://ideas.repec.org/a/bla/jorssc/v28y1979i1p20-28.html);
  Rogan & Gladen (1978), [prevalence from an imperfect test](https://pubmed.ncbi.nlm.nih.gov/623091/).
- Rows left out: Little & Rubin (2019), *Statistical Analysis with Missing Data*, 3rd ed., ch. 15 (missing not at random).
- Similar neighbouring windows: Roberts et al. (2017), [cross-validation for structured data](https://doi.org/10.1111/ecog.02881),
  *Ecography* 40(8), on dependence between nearby places.
- Typical window or typical row ("informative cluster size"): Hoffman, Sen & Weinberg (2001), *Within-cluster
  resampling*, *Biometrika* 88; Williamson, Datta & Satten (2003), *Biometrics* 59.

**In remote sensing**

- Stehman (1997), [standard errors under cluster sampling](https://doi.org/10.1016/S0034-4257(96)00176-9), *Remote
  Sensing of Environment*: treating clustered map-accuracy samples as independent can understate standard errors
  by 20-70 %. This is the problem of §5.2 with classical formulas.
- [Seeing the roads through the trees](https://arxiv.org/abs/2401.06762) (2024): a road model finds 84 % of
  unoccluded road but 63.5 % of road under tree canopy.

## 6. Labeling rules

![The 2026 test window with the CSJ outlines](figures/occlusion_example_v2026.jpg)

*The committed 2026 window, stretched from its native proportions. Yellow: counted parts of rows.*

**The one question behind every rule: at this spot, can you see the road surface in this vintage's
image?** If not, it is covered. Never use the 2025 basemap or your memory of the place to decide.

1. **Tree crowns.** Draw round the crown as a whole; don't trace gaps between leaves.
2. **Bare or see-through crowns.** Covered if branches hide at least half of the surface inside the
   crown outline. The brown crowns over S 1st St (left of centre) count. A crown you see lane markings
   through does not.
3. **Shadow.** Not covered while you can still follow the curb or the lane markings. W Santa Clara St
   (top left) lies entirely in shadow with readable markings: **clear**. Covered only where the shadow is
   so dark that neither can be followed.
4. **Vehicles.** Every vehicle counts, moving or parked, cars included. A row of parked
   cars may be one polygon where the gaps are shorter than a car.
5. **Buildings, bridges, awnings, tents.** Covered wherever they hide the surface, including by the
   camera's lean.
6. **Lamp posts and garbage bins.** Covered wherever they hide the surface.
7. **Paint, patches, puddles, roadworks.** Not covered: the surface is visible, it only looks different.
8. **Precision.** About half a meter at the road's edge is enough. Outside the outlines it doesn't matter.
9. **Unsure.** When you can't tell whether the surface is visible, not when the share is merely near a
   cut-off. Add a note.
10. **Map outline first, polygons second.** `shifted` from about 1 m: move the outline, and the row counts.
    `wrong width` from about a quarter of the width: give the real width, and move the outline if it is
    off-centre too; the row then counts, in the class of its recorded width, which is what the causal model
    knows. Left out of the rates, because a share of the wrong outline means nothing: `wrong width` without
    a real width, `wrong shape` when moving it sideways does not make it fit, `not there` when no
    road exists in this image. An intersection whose circle is in the wrong place is left out too.
    *(Changed 2026-12-30: `wrong width` rows used to count.)*

**What rule 4 means for the rates.** Cars parked along both curbs of an 11 m street cover about 4 m of its
width, or 36 %, so a residential street with full curbs is `partial`. Read `partial` as "partly covered by
anything", parking included. No cause is recorded, so changing this rule later means relabeling.

## 7. Storage

One JSON file per vintage and window under `annotations/occlusion/`, tracked by git and replaced
atomically. As well as the polygons, row and junction fields and status, each file keeps the centerline
and width of every row it shows. The street snapshot is tracked by DVC, not git, so without them a clone that cannot
reach the DVC remote could not use the labels. The imagery and street fingerprints then only have to trigger the warning. No names
or email addresses are stored.

## 8. Repeats

Of finished windows, 5 % (`repeat_share`) are offered again without the first answer, each once at least
10 others (`repeat_after_windows`) have been finished since. Second answers are stored under `repeats/`. The summary reports the share
of rows given the same state, the same corrected for chance (Cohen's kappa), and the typical difference
in covered share. Repeats never count as samples.

## 9. Decisions

| Decision | Value | Changing it later |
|---|---|---|
| Vehicles (§6, rule 4) | every vehicle covers the road (2026-12-28) | means relabeling: no cause is recorded |
| Lamp posts and bins (§6, rule 6) | cover the road; applied to every label | means relabeling |
| Width classes (§3) | 12.5 and 18.5 m, set in `params.yaml` before labeling | moves rows between groups; no relabeling |
| State cut-offs (§4) | 15 % and 75 % | recomputed from the polygons; no relabeling |
| Shared strips (§1) | a row counts once, in the earlier window | recorded in each label file |

## 10. The labeling page

```
uv run python scripts/label_occlusion.py --params params.yaml     # --port, default 8765
```

It prints an address on `127.0.0.1`; in the dev container, forward the port. It has no accounts, so it
listens on this machine only. Ctrl+C stops it.

**Map view.** Every window of the labeling area by status, the next one marked, filters by vintage, status
and road width, the CSJ centerlines and junction circles, and the progress of every group. Each vintage shows the
windows done and about how many are still to go, here and in the labeling view, which also shows
each group's precision against the target. Imagery is
downloaded only when a button is pressed, `fetch_batch_windows` at a time, with the estimated size on it.

**Labeling view.** The window's own imagery over the 2025 basemap, the CSJ outlines, the polygons, and a list
of roads and intersections with their covered share. Opening a window writes nothing; every change after
that is saved at once. Only "Window done" makes a window count, and a finished one is locked until it is
reopened. No segmenter output is shown anywhere.

| Key | Does | Key | Does |
|---|---|---|---|
| D | draw | R | hide or show the CSJ roads |
| Enter, double click | close the polygon | I | this vintage's imagery or the 2025 basemap |
| Backspace, Delete | last point, or selected polygon | E, U | selected road: map error, unsure |
| Esc | drop the draft, stop drawing | W | window done |
| Ctrl+Z, Ctrl+Shift+Z | undo, redo | N, M | next window, back to the map |

Click a polygon to select it, then drag it, its corners, or the small dots between them (a new corner);
Shift+click removes a corner. For a `shifted` road, drag the round handle or type the distance: positive
is to the left of the direction CSJ digitized the row in.

**When streets or imagery change.** A label keeps the rows it was drawn against. At start, every saved label
is compared with what is on disk, and those that differ are flagged; they still count. "Update and check
again" takes over today's rows, keeps the polygons and reopens the window.

**Browser test.** `tests/viz/test_occlusion_labeler.py` needs Playwright for node and skips without it.
`CSNAV_LEAFLET_DIR` points it at a local copy of Leaflet, `CSNAV_REVIEW_DIR` keeps its screenshots.

## 11. The summary and the feature-map layer

```
uv run dvc repro summarize_occlusion
```

It reads the finished labels and writes two files beside `feature_map.html` in `out/phase3/features/`:

- **`occlusion_summary.json`** (a DVC metric, tagged `native_6cm`). For every vintage and road group, and for
  intersections: rows per state, rates with their intervals, the plain shares, the precision and whether the
  target is reached, unsure rows and map errors. `pooled` puts the vintages together, with one place counting
  as one window however many vintages show it; never quote it without the per-vintage numbers. `agreement`
  compares second looks with first ones. `windows` counts windows done, started, without imagery, done but
  not used (out of order, or past the stopping point), and labeled on streets that have changed since.
- **`occlusion_layer.js`**: polygons and road states of the finished windows. The feature map loads it when it
  is there and offers the layers bottom right, switched off. It is a separate file so that new labels never make
  DVC rerun `calibrate_features`; reload the page after running the stage.

**What the numbers depend on.** Two things besides the labels decide a group's sample:

- Windows skipped for lack of imagery. They are recorded in `annotations/occlusion/unavailable.json`.
- The pinned street snapshot (`occlusion_labels.streets`), which says which windows hold which roads. It is
  tracked with `dvc add`: get it with `dvc pull`, never by downloading it again, because a new download may
  differ. Its origin and SHA-256 are in `streets.source.json` beside it. The summary records the SHA-256 too, and
  the stage stops with a message if labels exist but the snapshot does not. It is not declared as a dependency of
  the stage, because that would break `dvc repro` on a clone that has not pulled it.
