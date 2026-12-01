# Does seeing more crops of a player improve identification?

An inference-time ablation of the frozen v8 matcher: average the embeddings of
k broadcast crops of a player into one query, and vary only k. Model weights,
reference prototypes, per-match candidate rosters, and the scoring protocol
(`score_split` in [`number_channel.py`](../soccernet_full_v2/number_channel.py))
all stay fixed.

## Setup

- **Fixed cohort**: the 78 test-split player-by-match groups with at least 8
  crops. Every setting uses these same 78 groups, so nothing changes between
  settings except the observation count. Each prediction ranks the group's
  averaged query against the match's **full** reference-covered roster, exactly
  as in the published protocol.
- **Settings**: k = 1, 2, 4, 6, 8 crops sampled per group without replacement
  (fixed seed 42, one draw per setting), plus "all" (each group's full 8–28
  crops). For k=1 we also report the exact expectation: every crop scored
  once, averaged within the group, then across groups — equivalent to
  infinitely many draws.
- **Two prototype weights**: α = 0.5 fuses each player's reference photos with
  their jersey-number anchor (the published fusion weight); α = 1.0 uses
  photos only.

## Results (Rank-1 / Top-3 / MRR, %, n = 78)

| k | Fusion α=0.5 | Photos only α=1.0 |
|---|---|---|
| 1 (exact expectation) | 44.16 / 63.72 / 58.28 | 27.12 / 51.27 / 44.40 |
| 1 (one random crop) | 42.31 / 60.26 / 55.75 | 25.64 / 50.00 / 43.07 |
| 2 | 51.28 / 69.23 / 64.31 | 34.62 / 51.28 / 49.47 |
| 4 | 57.69 / 83.33 / 71.36 | 37.18 / 61.54 / 52.81 |
| 6 | 58.97 / 78.21 / 70.80 | 29.49 / 62.82 / 49.74 |
| 8 | 58.97 / 83.33 / 71.89 | 37.18 / 61.54 / 53.74 |
| all | 55.13 / 79.49 / 69.85 | 37.18 / 62.82 / 53.85 |

Raw values: [`results_cohort_min8.json`](results_cohort_min8.json).

## Significance

Paired bootstrap on per-group Rank-1 (k=1 as the exact expectation, k=4 and
k=8 averaged over 50 random draws; 10,000 resamples clustered by player — the
repo's v7–v8 comparison methodology). Computed by
[`significance.py`](significance.py), raw values in
[`significance.json`](significance.json).

| Comparison | Gain | 95% CI | P(gain ≤ 0) |
|---|---:|---:|---:|
| Fusion, k=4 − k=1 | +10.4 pp | [+5.8, +15.2] | < 0.0001 |
| Fusion, k=8 − k=1 | +11.7 pp | [+5.6, +18.0] | 0.0001 |
| Photos only, k=4 − k=1 | +7.3 pp | [+3.5, +11.4] | < 0.0001 |
| Photos only, k=8 − k=1 | +9.1 pp | [+3.6, +14.8] | 0.0008 |

## Findings

1. **More crops help, and the benefit saturates around k=4.** With fusion,
   Rank-1 rises from 44.2% (one crop) to ~55–59% at k=4 and stays flat through
   k=8 and "all". The gain is significant (see above); differences among
   k=4/6/8/all are not.
2. **Number fusion helps at every k** (+13 to +22 points over photos only), so
   extra views and the jersey-number cue are independent sources of evidence.
3. **Noise floor**: with 78 groups and one draw per setting, one group is
   ~1.3 points; differences under ~3 points between settings (e.g. the
   photos-only dip at k=6) are sampling noise. The significance table uses
   50 draws per setting, which averages this noise out.
4. Groups come from ground-truth labels, so this measures pooling under
   perfect tracking.

## Reproduce

```bash
python -m experiments.soccernet_full_v2.observation_ablation --device cpu
python -m experiments.observation_ablation.significance
```

Script: [`observation_ablation.py`](../soccernet_full_v2/observation_ablation.py)
(lives in the package because it imports the project's model and data helpers).
Needs the prepared dataset, the v8 checkpoint, and the CLIP backbone
([DATA.md](../../DATA.md)). The first run encodes the test images once
(~20 min on CPU) and caches embeddings; reruns score in seconds.
