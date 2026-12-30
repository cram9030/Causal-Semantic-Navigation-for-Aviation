# Labeling road occlusion by hand

**Status (2026-12-30).** All four steps are built and tested: sampling, statistics and imagery fetching
(1-2), the labeling page (3, §10), the summary stage and the feature-map layer (4, §11). Labeling is under way;
setting the causal model's prior from the summary has not started.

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
`OBJECTID`) a hidden occlusion state: `clear`, `partial` or `hidden`. Its prior is set by hand today.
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
  window, and the two then overlap by a strip two cells (30 m) wide. Proposed: a row with more than half
  its visible length inside a window that comes earlier in the order is shown but not counted again.
- **The vintages show the same places.** Per-vintage groups are unaffected. In the pooled summary, one
  place counts as one cluster, not two.

## 2. What is available

Computed here, from location alone:

| AOI | Whole test windows |
|---|---|
| Dev `aoi:` | 6 |
| Pilot AOI (`occlusion_labels.aoi`) | **597** (633 test blocks touch it; the brief's estimate was about 420) |

**Windows per group: not known yet.** They need the CSJ street rows, and this session cannot reach
the San José server. This command gets them, in a few minutes:

```bash
uv run python scripts/count_occlusion_groups.py --params params.yaml \
    --fetch-streets --probe-imagery 100 --edges-m 12.5 18.5
```

It pins the street snapshot at `data/occlusion_labels/streets.geojson`, requests 100 single tiles per
vintage without keeping them, and fetches no other imagery. It prints the width histogram, windows and
rows per class for the proposed cut-offs and for equal thirds, how many windows must be opened, and
the imagery coverage and tile size of each vintage. The same numbers go to
`out/occlusion_labels/group_counts.json`.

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

## 3. Width classes (proposed)

| Class | Curb to curb | In feet | Meant to hold |
|---|---|---|---|
| narrow | under 12.5 m | under 41 | alleys and local streets |
| medium | 12.5 to 18.5 m | 41 to 61 | collectors, downtown streets |
| wide | 18.5 m and over | 61 and over | arterials |

On the one downtown window committed here, recorded widths fall into three separate clumps (17-36, 44-54
and 69-73 ft), and these cut-offs run between them. One window is not a distribution, so
`width_class_edges_m` stays `null` until you have seen the histogram. Cut-offs belong in gaps of the
histogram, not on a common width: a street recorded at 40 ft should not change class over an inch.
They must be fixed **before labeling starts**.

## 4. From polygons to states (proposed)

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

**Model.** For window *w* of a group, with *n_w* counted rows:

```
rates    p   ~ Dirichlet(1, 1, 1)              clear, partial, hidden
sharing  ρ   ~ Beta(1, 3)                      how alike rows in one window are
window   θ_w ~ Dirichlet(p · (1/ρ - 1))        this window's own rates
counts   k_w ~ Multinomial(n_w, θ_w)
```

θ_w is integrated out exactly and (p, ρ) is evaluated on a grid: no sampling noise, and milliseconds per
update. ρ = 0 is the plain Dirichlet over pooled rows; ρ = 1 means rows in one window are copies.

**Rule.** Done when the widest of the three 90 % intervals is at most 20 points wide (±10) **and** the
group has at least 8 windows. An interval near 0 % or 100 % is lopsided, so its width is what is tested.

**Does a "90 %" interval hold the truth 90 % of the time, when labeling stops as soon as it looks good?**
A prototype, 1000 simulated labeling runs per line, averaged over the three states (the built version is held to this in `test_statistics.py`):

| True rates | ρ | Rows per window | This model | Plain Dirichlet | Windows needed (10-90 %) | Rows |
|---|---|---|---|---|---|---|
| 60 / 25 / 15 | 0 | 4 | 92 % | 90 % | 20 (16-22) | 77 |
| 60 / 25 / 15 | 0.15 | 4 | 90 % | 81 % | 24 (20-28) | 95 |
| 60 / 25 / 15 | 0.4 | 4 | 89 % | **68 %** | 34 (28-40) | 136 |
| 60 / 25 / 15 | 0.4 | 1.5 | 89 % | 84 % | 50 (43-56) | 75 |
| 85 / 10 / 5 | 0.15 | 4 | 89 % | 85 % | 16 (12-22) | 65 |
| 85 / 10 / 5 | 0.4 | 1.5 | 91 % | 88 % | 29 (18-38) | 43 |
| 40 / 30 / 30 | 0.4 | 4 | 90 % | 70 % | 34 (28-38) | 135 |

Over all 18 cases tried, this model held the truth 89-94 % of the time and the plain one 68-93 %.

**What to expect:** about 15 to 50 windows and 40 to 135 rows **per group**, more than the 35 to 70 rows
first guessed whenever rows in a window are alike. One window often serves several groups. Classes with
few rows per window (probably the wide roads) need the most windows.

**Also reported:**
- windows still needed, as a range, by simulating the next windows in the queue with their real row counts;
- if the queue would run out first, a warning with the precision it would reach;
- rows found per state, with an optional `min_rows_per_state` (off by default);
- unsure rows (left out of the rates, warning above 10 %) and map errors (left out, counted). The forecast
  assumes as many coming rows will be lost to these as so far;
- intersection rates per vintage, which never hold up the six groups.

**One limit.** The model's rate is that of a typical window. If windows with many rows are
systematically more or less occluded, it differs from the plain share of rows. The summary gives both, so
a gap is visible.

## 6. Labeling rules (proposed)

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
4. **Vehicles.** *(Decided.)* Every vehicle counts, moving or parked, cars included. A row of parked
   cars may be one polygon where the gaps are shorter than a car.
5. **Buildings, bridges, awnings, tents.** Covered wherever they hide the surface, including by the
   camera's lean.
6. **Paint, patches, puddles, roadworks.** Not covered: the surface is visible, it only looks different.
7. **Precision.** About half a meter at the road's edge is enough. Outside the outlines it doesn't matter.
8. **Unsure.** When you can't tell whether the surface is visible, not when the share is merely near a
   cut-off. Add a note.
9. **Map outline first, polygons second.** `shifted` from about 1 m: move the outline, and the row counts.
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
and width of every row it shows. `data/` is not in git, so without them a lost street snapshot would make
the labels unusable. The imagery and street fingerprints then only have to trigger the warning. No names
or email addresses are stored.

## 8. Repeats

Of finished windows, 5 % (`repeat_share`) are offered again without the first answer, each once at least
10 others (`repeat_after_windows`) have been finished since. Second answers are stored under `repeats/`. The summary reports the share
of rows given the same state, the same corrected for chance (Cohen's kappa), and the typical difference
in covered share. Repeats never count as samples.

## 9. To confirm before labeling starts

Decided 2026-12-28: every vehicle counts as covering (§6, rule 4).

1. **Counts:** the output of the command in §2.
2. **Width classes:** 12.5 and 18.5 m, or other cut-offs after seeing the histogram (§3).
3. **State cut-offs:** 15 % and 75 % (§4). Can still change later.
4. **Bare crowns and shadow:** the half-hidden test and the "can you follow the curb" test (§6, rules 2-3).
5. **Shared strips:** count a row once, in the earlier window (§1).

Only 1 and 2 are needed: the page does not start until `width_class_edges_m` is set. 3 can change at any
time without relabeling, and 4 is guidance for the person drawing; no code depends on it.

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
- The pinned street snapshot (`occlusion_labels.streets`), which says which windows hold which roads. It is in
  neither git nor DVC, so **keep a copy**: a new download may differ. The summary records its SHA-256, and the
  stage stops with a message if labels exist but the snapshot does not. It is not declared as a DVC dependency,
  because that would break `dvc repro` on a clone that has no labels.
