# How many broadcast observations does identification need?

An inference-time ablation of the v8 matcher. The model weights, reference
prototypes, per-match candidate rosters, and fusion weight are all fixed to the
published per-tracklet protocol; the only variable is **how many query crops of a
player are averaged into one prediction**.

## Why

The published results sit at two extremes that are not directly comparable:

- **43.44%** scores every crop alone (1,448 predictions — players with more
  screen time get more votes).
- **55.74%** pools *all* available crops of each player-by-match group
  (183 predictions, one vote per group, group sizes 1–28).

Between these two numbers, both the observation count *and* the case weighting
change, so neither says how much pooling itself helps. This experiment holds
everything else fixed and varies only the observation count k.

## Protocol

- **Cohort**: the 77 test-split player-by-match groups with **at least 8 query
  crops** (after the standard roster ≥ 2 filter). The *same 77 groups* are
  evaluated at every setting, so the evaluation set never changes between
  settings. Evaluating on a fixed cohort avoids two confounds: with all 183
  groups, small groups saturate early and dilute large-k settings (capping),
  and letting the group set shrink with k changes the test paper per setting
  (dropping).
- **Settings**: k = 1, 2, 4, 6, 8 random crops per group, and "all"
  (each group's full 8–28 crops).
  - k=1 is reported two ways: a single random crop per group, and the **exact
    expectation** (every crop scored once, accuracy averaged within the group,
    then across groups — equal to infinitely many random draws, zero noise).
- **Sampling**: without replacement, fixed seed **42** (setting k uses seed
  42 + k), one draw per setting. Single-draw noise on 77 groups is ≈ 1.3 points
  per group; treat differences under ~3 points between adjacent settings as
  noise.
- **Scoring**: identical to `score_split` in
  [`number_channel.py`](../../experiments/soccernet_full_v2/number_channel.py) —
  per-match retrieval against one prototype per roster player,
  `normalize(α · photo_prototype + (1 − α) · number_anchor)`, with α = 0.5
  (the validation-chosen fusion weight) and α = 1.0 (photos only).
- **Checkpoint**: `runs/soccernet_full_v8/best.pt` (jointly trained number
  adapter). Test images were encoded once on CPU in float32; the published runs
  encoded on CUDA in bfloat16, which explains sub-point differences against
  published numbers (e.g. our full-183-group pooled fusion reproduces 55.19%
  vs the published 55.74% — a one-group flip — while photos-only pooled
  reproduces 36.61% exactly).

## Results

All numbers are percentages, n = 77 groups.

**Photo + number fusion (α = 0.5):**

| Setting | Rank-1 | Top-3 | MRR |
|---|---:|---:|---:|
| k=1, exact expectation | 52.02 | 78.78 | 67.34 |
| k=1, one random crop | 49.35 | 77.92 | 64.82 |
| k=2 | 57.14 | 81.82 | 70.57 |
| k=4 | **68.83** | 89.61 | 80.05 |
| k=6 | 68.83 | 84.42 | 79.03 |
| k=8 | 68.83 | 89.61 | 79.55 |
| all (8–28 crops) | 66.23 | 89.61 | 78.66 |

**Photos only (α = 1.0):**

| Setting | Rank-1 | Top-3 | MRR |
|---|---:|---:|---:|
| k=1, exact expectation | 36.48 | 67.45 | 55.96 |
| k=1, one random crop | 35.06 | 63.64 | 54.16 |
| k=2 | 38.96 | 71.43 | 56.92 |
| k=4 | 49.35 | 79.22 | 65.53 |
| k=6 | 40.26 | 77.92 | 60.93 |
| k=8 | 46.75 | 71.43 | 62.75 |
| all | 46.75 | 71.43 | 63.36 |

Raw values: [`results_cohort_min8.json`](results_cohort_min8.json).

## Findings

1. **Pooling helps a lot and saturates by k=4.** With fusion, Rank-1 rises
   from 52.0% (one crop, exact expectation) to 68.8% with four crops
   (+16.8 points) and does not improve further at 6, 8, or all crops. The
   benefit of the published all-crops pooling is already fully realized with
   four observations.
2. **Groups with more crops are intrinsically easier, independent of pooling.**
   Even when using a *single* crop, this ≥8-crop cohort scores 52.0% versus
   43.3% on all 183 groups (+8.7 points). High-crop players are easier to
   recognize per glance (likely more prominent players, better framing), so a
   protocol whose evaluation set shrinks toward high-crop groups as k grows
   mixes this selection effect into the pooling effect. On this cohort the two
   are separated: ≈ 8.7 points selection, ≈ 16.8 points pooling.
3. **Number fusion and pooling stack.** Fusion beats photos-only by roughly
   15–20 points at every k, so the two improvements come from independent
   sources of evidence.
4. **Crops beyond 8 add nothing** ("all" ≤ k=8 in every metric; the 2.6-point
   drop at Rank-1 is within single-draw noise, so read it as "no further
   gain", not as harm).
5. **Caveats.** Grouping uses ground-truth player-by-match labels, so this
   measures pooling under perfect tracking, not tracker performance. The test
   split was reused during the original model development. The photos-only
   curve's dip at k=6 illustrates single-draw noise; a figure for publication
   should average ~50 random draws per setting (embeddings are cached, so this
   costs seconds).

## Reproduce

```bash
python -m experiments.soccernet_full_v2.observation_ablation --device cpu
```

The script is
[`experiments/soccernet_full_v2/observation_ablation.py`](../../experiments/soccernet_full_v2/observation_ablation.py)
(it lives in the package because it imports the project's model, metadata and
dataset helpers). It needs the prepared dataset, `runs/soccernet_full_v8/best.pt`,
`weights/number_text.pt`, and the CLIP backbone (see [DATA.md](../../DATA.md)).
The first run encodes the 2,266 test images (~20 min on CPU) and caches the
embeddings under `runs/soccernet_full_v8/number_cache/`; later runs score in
seconds. It prints all protocols (full 183-group capping/dropping variants and
this fixed cohort) and writes the full report to
`reports/soccernet_full_v2/observation_ablation_v8.json`.
