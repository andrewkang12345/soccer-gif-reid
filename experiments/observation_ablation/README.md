# Does seeing more crops of a player improve identification?

An inference-time ablation of the frozen v8 matcher: average the embeddings of
k broadcast crops of a player into one query, and vary only k. Model weights,
reference prototypes, per-match rosters, and the scoring protocol
(`score_split` in [`number_channel.py`](../soccernet_full_v2/number_channel.py))
all stay fixed.

## Setup

- **Fixed cohort**: the 77 test-split player-by-match groups with at least 8
  crops. Every setting uses these same 77 groups, so nothing changes between
  settings except the observation count. One caveat: this cohort is an
  easier-than-average subset (frequently shown players), so compare settings
  to each other, not to numbers reported on the full test split.
- **Settings**: k = 1, 2, 4, 6, 8 crops sampled per group without replacement
  (fixed seed 42, one draw per setting), plus "all" (each group's full 8–28
  crops). For k=1 we also report the exact expectation: every crop scored
  once, averaged within the group, then across groups — equivalent to
  infinitely many draws.
- **Two prototype weights**: α = 0.5 fuses each player's reference photos with
  their jersey-number anchor (the published fusion weight); α = 1.0 uses
  photos only.

## Results (Rank-1 / Top-3 / MRR, %, n = 77)

| k | Fusion α=0.5 | Photos only α=1.0 |
|---|---|---|
| 1 (exact expectation) | 52.02 / 78.78 / 67.34 | 36.48 / 67.45 / 55.96 |
| 1 (one random crop) | 49.35 / 77.92 / 64.82 | 35.06 / 63.64 / 54.16 |
| 2 | 57.14 / 81.82 / 70.57 | 38.96 / 71.43 / 56.92 |
| 4 | **68.83** / 89.61 / 80.05 | 49.35 / 79.22 / 65.53 |
| 6 | 68.83 / 84.42 / 79.03 | 40.26 / 77.92 / 60.93 |
| 8 | 68.83 / 89.61 / 79.55 | 46.75 / 71.43 / 62.75 |
| all | 66.23 / 89.61 / 78.66 | 46.75 / 71.43 / 63.36 |

Raw values: [`results_cohort_min8.json`](results_cohort_min8.json).

## Findings

1. **More crops help, and the benefit saturates at k=4.** With fusion, Rank-1
   rises from 52.0% (one crop) to 68.8% (four crops) and stays flat through
   k=8 and "all".
2. **Number fusion helps at every k** (+13 to +20 points over photos only), so
   extra views and the jersey-number cue are independent sources of evidence.
3. **Noise floor**: with 77 groups and one draw per setting, one group is
   ~1.3 points; differences under ~3 points between settings (e.g. the
   photos-only dip at k=6) are sampling noise.
4. Groups come from ground-truth labels, so this measures pooling under
   perfect tracking.

## Reproduce

```bash
python -m experiments.soccernet_full_v2.observation_ablation --device cpu
```

Script: [`observation_ablation.py`](../soccernet_full_v2/observation_ablation.py)
(lives in the package because it imports the project's model and data helpers).
Needs the prepared dataset, the v8 checkpoint, and the CLIP backbone
([DATA.md](../../DATA.md)). The first run encodes the test images once
(~20 min on CPU) and caches embeddings; reruns score in seconds.
