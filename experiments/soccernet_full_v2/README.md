# SoccerNet player ReID

Current state and full history: [EXPERIMENT_STATUS.md](../../reports/EXPERIMENT_STATUS.md).
The clean run is `runs/soccernet_full_v8/`. Older auxiliary-pretrained runs contain evaluation
players in other matches; their numbers are historical diagnostics. The October 20 audit is
`reports/soccernet_full_v2/ssl_identity_audit.json`.

The frozen paired subset contains 265 training players, 115 validation players and 182 test
players. References are uncapped screened public photographs, stored as padded person crops.
Training requires three references; evaluation allows one. Source labels remain weak supervision.

V8 starts from pretrained CLIP ViT-L/14 with fresh GIF projection and number-adapter weights,
trains the head first, then the last two CLIP blocks. It uses no auxiliary training images and
adds no blur, downsampling, JPEG or noise degradation. Kit/background/geometry augmentation
remains enabled. The number adapter and optional reference-kit augmentation are inherited from
the later recorded experiments. Selection uses validation only; the existing test is a reused
development benchmark and is not a newly untouched final test.

From `/mnt/data/soccer_gif_reid`:

```bash
.venv/bin/python -m experiments.soccernet_full_v2.status
# After an interruption of the clean run:
bash experiments/soccernet_full_v2/run_identity_disjoint.sh --resume
```

`train_v2.py` selects CUDA, Apple MPS, or CPU in that order. Pass `--device mps` explicitly on
Apple silicon (and reduce `--batch` if needed); the selected accelerator type is recorded in the
run config so checkpoints are not silently resumed with a different numerical backend.

The clean run completed and passed verification on 2026-10-21. Its wrapper trains, scores the
selected checkpoint and baselines, computes validation-selected roster-number fusion, and
independently recounts the saved rankings. See the
[v8 results](../../reports/soccernet_full_v2/results_soccernet_full_v8.md) and
[data and checkpoint setup](../../DATA.md).

`train_v2.py` disables auxiliary pretraining by default. If `--ssl-epochs` is explicitly positive,
it excludes every auxiliary match with a held-out roster ID/name or missing roster metadata.
The source and selected auxiliary-group hashes are recorded. It never initializes from an old
soccer checkpoint on a new run. Checkpoints are atomic and training resumes using `--resume`.

After a checkpoint is selected, photo-only inference is:

```bash
.venv/bin/python -m experiments.soccernet_full_v2.infer \
  --checkpoint runs/soccernet_full_v8/best.pt \
  --roster /path/to/roster --query /path/to/crop_or_tracklet \
  --cache /path/to/roster_features.pt --top-k 5 --output /path/to/ranking.json
```

Use `roster/<player_name>/*.{jpg,png,webp}`. The query may be a crop or genuine track observations,
sampled evenly up to 64 frames. Reference and query embeddings are averaged and normalized.
Roster photographs are detector-cropped by default; use `--no-roster-crop` for prepared crops.

For number fusion, also pass `--roster-numbers /path/to/numbers.json --photo-weight VALUE` with the
run's validation-selected alpha. The JSON maps exact roster folder names to numbers 0–99;
duplicate numbers are allowed. Fusion needs the trained adapter and matching
`weights/number_text.pt`; the anchor hash is checked against the checkpoint. Scores are cosine
similarities, not calibrated probabilities. No production commitment threshold is established.
The finer validation-only fusion sweep selects photo weight `0.45` for a single crop and `0.4`
for a tracklet. The crop refinement raises cached MPS test Rank-1 from 43.58% to 44.00% and MRR
from 58.03% to 58.23%; its clustered interval includes zero, so retain `0.5` as a comparison.

For a directory containing a complete tracklet, the opt-in combination
`--number-margin-weight-beta 20 --crop-area-weight-beta 0.5` weights frames by learned number
confidence and relative crop area. Both values were selected on validation. On the cached MPS
test it kept Rank-1 at 61.20% versus number-only weighting while raising Top-3 from 82.51% to
83.61% and MRR from 73.49% to 74.16%. The player-cluster bootstrap interval includes zero, so
keep ordinary mean aggregation as a comparison and validate this candidate on a new match.

When a batch has exactly one complete tracklet per player, run `infer.py` once per tracklet with
`--top-k` at least as large as the roster, save the JSON results in one directory, then apply the
one-to-one constraint:

```bash
python -m experiments.soccernet_full_v2.assign_tracklets \
  --rankings-dir /path/to/rankings --complete-tracklets --output assignments.json
```

The tool's default `auto` policy uses validation-selected CSLS with two neighbors for legacy or
sparse batches, reducing identities whose scores are spuriously high for many tracks. On the
frozen cached test, CSLS raised independent
tracklet Rank-1 from 61.20% to 74.32%, Top-3 from 82.51% to 92.90%, and MRR from 73.49% to
84.06%; all player-cluster bootstrap intervals were above zero. Pass
`--score-normalization none` to retain raw scores for comparison.
All 12 leave-one-validation-match-out selections also chose two neighbors. A stricter test-match
cluster bootstrap puts the Rank-1 gain at +13.11 points with a 95% interval of approximately
+8.15 to +18.23 points; the Top-3 and MRR intervals also remain above zero.

For a complete or nearly complete batch, run `infer.py` with `--photo-weight 0.4
--score-pool-temperature 10` and no frame-weight beta, then run the assignment command with
`--score-normalization sinkhorn40x20`. The default `auto` policy resolves to the same setting when
these scores cover at least 75% of the roster. The identity-conditioned pooling lets each candidate draw
evidence from its most compatible tracklet frames. This jointly validation-selected recipe reached
93.44% independent cached-test Rank-1, 98.36% Top-3, 96.06% MRR, and 93.99% assignment Rank-1.
It improved independent Rank-1 by 4.92 points over embedding pooling with `sinkhorn40x10`; the
player-cluster interval was above zero, while the stricter match-cluster interval included zero.
Eleven of 12 leave-one-validation-match-out folds selected the exact recipe and one selected ten
rather than twenty Sinkhorn iterations.

With the global/local variant, complete-roster assignment can optionally use separately pooled
photo and jersey-number scores. Generate rankings with `--local-feature-weight 0.4
--photo-weight 0.4 --score-pool-temperature 10
--factorized-assignment-photo-weight 0.3`, then pass `--factorized-assignment-scores` to
`assign_tracklets.py`. Independent rankings still use the ordinary normalized photo+number
prototype; only Sinkhorn and Hungarian assignment use the factorized score. Validation selected
the 0.3 photo weight and raised assignment Rank-1 from 94.83% to 96.55%. Frozen-test independent
Rank-1/MRR therefore remain 96.17%/97.67%, while assignment Rank-1 rises from 96.72% to 97.81%.
The player- and match-cluster intervals are nonnegative but touch zero, so this is an opt-in
candidate for verified complete tracklets, never fragmented video tracks. Reproduce the result
with `evaluate_factorized_assignment.py`; full metrics are in
`factorized_assignment_ablation.json`.

The self-seeded kit-color tie-breaker can refresh its batch-derived team prototypes with
`--self-seeded-team-color-iterations 5`. Refinement stops when top-1 labels stabilize. With the
existing validation-selected color weight `0.1`, validation metrics were unchanged and every
match converged without cycling. Reused-test matrix Rank-1 improved from 96.17% to 96.72% and MRR
from 97.95% to 98.22%; assignment Rank-1 remained 98.91%. This is a one-tracklet ranking gain whose
clustered interval touches zero, not evidence of better final assignment. Reproduce it with
`evaluate_iterative_team_color.py`; full results are in
`iterative_team_color_ablation.json`.

For color-distribution outliers such as goalkeeper kits, add
`--self-seeded-team-color-min-similarity 0.6`. This threshold was selected on train and validation
as the strongest setting with no Rank-1, MRR, or assignment regression. It gated 8 of 183 reused
test tracklets, raising matrix Rank-1 from 96.72% to 97.27% and MRR from 98.22% to 98.50%; final
assignment remained 98.91%. Reproduce the selection with
`evaluate_team_color_outlier_gate.py`; full results are in
`team_color_outlier_gate_ablation.json`.

Newly generated rankings use the `hs18x3_v1` team-color descriptor, which retains three
saturation bands for each hue bin while leaving the realtime video hue cue unchanged. It gained
one Rank-1 tracklet on both train and validation, then raised reused-test Rank-1 from 97.27% to
97.81% and MRR from 98.50% to 98.77%. Assignment remained 98.91%. Reproduce the descriptor and
threshold selection with `evaluate_hs_team_color.py`; full results are in
`hs_team_color_ablation.json`.

A split-clean jersey-number follow-up now reproduces the external-JNR ranking gain without using
the public SoccerNet-overlapping checkpoint. A ViT-S image head was trained only on train-split
torso crops, then self-paced on each train tracklet's four largest true-vs-roster-margin frames.
Validation selected an equal mixture with a train-only factorized ReID-feature head, a `0.5`
train-number-prior correction, and finally a `0.05` soft identity-score weight. Relative to the
accepted HS-color recipe, reused-test Rank-1 rose from 97.81% to 99.45% and MRR from 98.77% to
99.73%; assignment remained 98.91%. The soft cue repaired the Routledge, Drmic, and Paletta
same-team errors, leaving only the equal-number goalkeeper swap. Treat this as an experimental
accuracy candidate rather than a default: the test split has been repeatedly reused, both paired
bootstrap intervals touch zero, and the locally trained checkpoints are not release artifacts.
An additional regret-greedy one-to-one assignment screen did not beat Hungarian on validation,
so the remaining equal-number goalkeeper swap is unchanged.
The low-cost alternative that removed ViT-S and kept only the tiny number head on existing ReID
features was rejected: despite saturating validation, reused-test Rank-1 fell from 97.81% to
96.17% and assignment fell from 98.91% to 97.81%. The 99.45% candidate therefore carries a real
extra image-encoder cost rather than being a free scoring-head change.
Training and integration evidence is in `clean_image_jnr_self_paced.json`,
`clean_jnr_self_paced_ensemble.json`, and `clean_jnr_self_paced_soft.json`.

Do not add this factorized assignment rule to the external-JNR best configuration. With the
frozen hard/soft JNR cues, validation independent retrieval and assignment were already 100%; the
declared pre-constraint tie-breakers also tied and selected photo weight `0.4`. Frozen-test
independent Rank-1 remained 99.45% and assignment remained 98.91%, with an exact zero delta in
both player- and match-cluster bootstraps. The reproducible no-gain comparison is in
`factorized_jnr_assignment_ablation.json`.

An experimental quality bias can be trained directly on top of that deployed score pool with
`python -m experiments.soccernet_full_v2.train_score_quality`. It keeps the encoder and all
prototypes frozen and learns about 99k parameters that add one candidate-independent logit per
frame. Validation selected epoch 2 and scale 1.25. Cached-test independent Rank-1 changed from
93.44% to 95.08%, Top-3 stayed at 98.36%, and MRR rose from 96.06% to 96.92%; assignment Rank-1
was unchanged at 93.99%. The player-cluster MRR interval was above zero, but the stricter
match-cluster interval touched zero and the Rank-1 intervals also touched zero. Treat it as an
opt-in candidate pending a new labelled match, using `--score-pool-temperature 10
--score-quality-head runs/soccernet_full_v8/score_quality_head.pt`, not as the default recipe.
The full training history and clustered intervals are in `score_quality_ablation.json`.

Do not combine that head with global/local features unless it is retrained for the same feature
space. More importantly, the matched retraining experiment also failed to transfer: validation
Rank-1 rose from 94.83% to 95.69%, while frozen-test Rank-1 fell from 96.17% to 93.99% and
assignment Rank-1 from 96.72% to 92.90%. The negative player-cluster interval supports a real
regression rather than noise. `score_quality_global_local_ablation.json` records this rejected
combination; retain plain global/local fusion when using `--local-feature-weight 0.4`.

When the external JNR model is unavailable, add `--local-feature-weight 0.4` for an
accuracy-oriented global/local ReID variant. It encodes each roster and query crop twice: once in
full and once with the bottom 28% removed, then normalizes a 60/40 blend. The weight was selected
on validation MRR. Validation Rank-1/MRR changed from 93.97%/96.70% to 94.83%/97.41%; frozen-test
Rank-1 rose from 93.44% to 96.17%, MRR from 96.06% to 97.67%, and complete-batch assignment
Rank-1 from 93.99% to 96.72%. This roughly doubles CLIP encoding cost. It is not part of the
external-JNR best result: combining it with all hard and soft JNR cues reduced frozen-test
independent Rank-1 from 99.45% to 98.91%, so keep the global-only feature there. Reproduce the
validation selection and test scoring with:

```bash
python -m experiments.soccernet_full_v2.evaluate_global_local \
  --device mps --feature-cache runs/soccernet_full_v8/number_cache_mps
```

A follow-up validation-only search over retained body fractions `0.55, 0.62, 0.72, 0.82,
0.90` and separate query/reference fusion weights did **not** replace this setting. Validation
selected fraction `0.55` with weights `0.2/0.3`, but frozen-test Rank-1 was only `94.54%`, below
the existing fraction-`0.72`, weight-`0.4` result of `96.17%`. This is evidence that the small
12-match validation split can overfit crop selection. The reproducible negative result is in
`body_fraction_ablation.json`; keep the simpler symmetric `0.72/0.4` recipe.

Horizontal-flip test-time augmentation was also rejected. A validation sweep independently
weighted flipped query and reference embeddings from 0 to 1 in 0.1 increments; it selected zero
for both sides. Any query flip weight of at least 0.2 reduced validation Rank-1, and the
flip-only setting fell to 75.86% Rank-1 and 74.14% assignment Rank-1. The selected zero-weight
configuration therefore leaves frozen-test metrics unchanged at 96.17%/97.67% Rank-1/MRR and
96.72% assignment Rank-1. `flip_tta_ablation.json` and `evaluate_flip_tta.py` preserve the full
121-setting sweep; do not pay the additional 2x encoding cost for this checkpoint.

Use that recipe only when at least about 75% of the roster has one reliable complete tracklet. In
deterministic test subsets, its assignment Rank-1 was about 86.1% at 75% coverage, but 75.3% at
50% and 65.8% at 25%; CSLS was safer for the two sparser settings. `inverted20` and
`sinkhorn40x10` remain reproducible comparisons. CSLS remains the default for sparse,
substitute-heavy, or uncertain batches.

Tracker identity switches can inject a minority of crops from another player into an otherwise
useful tracklet. Add `--robust-tracklet-filter` to trim the 30% of frames farthest from the
tracklet medoid only when the minimum medoid similarity is below `0.35`. Both constants were
jointly selected from five keep fractions and eleven thresholds using deterministic 10--30%
same-match validation contamination. The clean-safety gate required every train and validation
rank/assignment decision to remain unchanged and limited clean triggers to 10%. With the current
identity-conditioned pooling and
Sinkhorn recipe, synthetic 20% contamination improved cached-test independent Rank-1 by 2.92
points and assignment Rank-1 by 1.97 points; at 30% the gains were 3.99 and 2.84 points. Clean
test Rank-1, MRR, and assignment were all unchanged. This remains an opt-in synthetic robustness
result, not evidence of end-to-end tracking improvement; validate it on manually labelled mixed
tracks before enabling it by default. It cannot be combined with ReID early stopping.

The same frozen filter also composes safely with the iterative self-seeded team-color recipe
above. Clean validation and reused-test Rank-1, MRR, and assignment again remained exactly
unchanged. Under 20% synthetic same-match contamination it improved reused-test Rank-1 by 0.77
points and assignment by 0.90 points; under 40% contamination the gains were 3.03 and 0.74
points. The smaller assignment gains show that color refinement repairs some mixed-track errors
on its own, while medoid filtering remains complementary. Reproduce the joint stress test with
`evaluate_robust_iterative_team_color.py`; full results are in
`robust_iterative_team_color_ablation.json`.

When a tracklet has several views, `--jnr-tracklet-numbers` optionally runs the external
[uncertainty-JNR](https://github.com/lukaszgrad/uncertainty-jnr) ViT-S model and records a number
only after at least two accepted frames agree. Install `.[jnr]`, clone its official source into
`weights/uncertainty_jnr_source`, and place the public SoccerNet checkpoint at
`weights/uncertainty_jnr_small.pt`; these external CC-BY-SA-4.0 artifacts are intentionally not
vendored. Its published `small16_reid.yaml` trains on `reid_all`, which includes the upstream
SoccerNet ReID train, validation, test, and challenge partitions; results here therefore do not
establish strict unseen-dataset generalization for that external model. The assignment tool
automatically constrains only tracks with a confirmed number and
rejects an impossible set of confirmations instead of silently violating it.

The frozen validation setting is score `>=0.5`, uncertainty `<=0.5`, and two agreeing frames. It
confirmed 72.4% of validation tracklets and 68.3% of test tracklets, with 100% correct confirmed
numbers on both splits. Added to identity-conditioned pooling and Sinkhorn, cached-test independent
Rank-1 rose from 93.44% to 96.72% and complete-batch assignment Rank-1 from 93.99% to 97.81%;
validation changed from 93.97% to 95.69% and from 93.97% to 98.28%, respectively. These numbers
use ground-truth player-match pools and a reused test split. Player- and match-cluster intervals
for the independent Rank-1/MRR gains were above zero; the assignment gain's player interval was
positive while its stricter match interval touched zero. Reproduce on a newly labelled match before
treating the external recognizer as a production dependency.

An opt-in high-confidence fallback accepts one JNR read only at score `>=0.995` and uncertainty
`<=0.05`; pass both `--jnr-single-vote-min-score 0.995` and
`--jnr-single-vote-max-uncertainty 0.05`. These gates were selected on validation after retaining
the ordinary two-vote rule. Validation coverage rose from 72.4% to 77.6% without changing Rank-1,
assignment accuracy, or confirmed-number precision. Frozen test coverage rose from 68.3% to 74.9%
with 100% confirmed precision; independent Rank-1 rose from 96.72% to 97.27%, while assignment
Rank-1 remained 97.81%. This is one additional correct test tracklet on a reused test set, so keep
the original two-vote result as the primary comparison until a new labelled match reproduces it.

For complete batches, a stronger variant lets the roster resolve single-vote conflicts. Generate
rankings with `--jnr-single-vote-min-score 0.97 --jnr-single-vote-max-uncertainty 0.05`, then add
`--capacity-aware-single-votes` to `assign_tracklets.py`. Repeated confirmations are locked first;
single reads are accepted by descending confidence only while that jersey number still has an
unfilled roster slot. Validation coverage reached 81.0% with 100% confirmed precision and no metric
change. Frozen test coverage reached 79.8% with 100% confirmed precision; independent Rank-1 was
97.81% and complete-batch assignment Rank-1 was 98.91%, versus 96.72% and 97.81% for the primary
two-vote result. The match-cluster interval for the assignment gain over the no-JNR baseline still
touches zero, and the same reused-test/external-model caveats apply.

The official ViT-B/8 checkpoint is supported by the same adapter but was rejected as a default
replacement. A validation-only threshold sweep selected score `>=0.3`; it then tied ViT-S/16 on
all final validation/test retrieval and assignment metrics, while confirming 145 rather than 146
test tracklets. In a matched warmed MPS benchmark (batch 4, 128 crops), ViT-B processed 16.95
crops/s versus 185.44 for ViT-S, a 10.94x slowdown. Keep the small checkpoint unless a new domain
shows a measured accuracy gain; see `jnr_base_calibrated.json`.

An additional opt-in tie-breaker uses confirmed numbers that occur on only one roster team to
learn that match's shirt colors. Pass a JSON mapping every roster folder name to its team through
`infer.py --roster-teams /path/to/teams.json`, then add `--team-color-weight 0.05` to
`assign_tracklets.py`. The color score is deliberately soft: it is added before Sinkhorn and never
filters an identity. Hard team filtering was rejected because a roughly 96%-precise color decision
hurt both independent retrieval and frozen test assignment. The weight `0.05` was selected on
validation, where independent Rank-1 rose from 95.69% to 97.41%, MRR from 97.70% to 98.56%, and
assignment Rank-1 from 98.28% to 100%. Frozen test independent Rank-1 rose from 97.81% to 98.36%
and MRR from 98.50% to 99.00%; assignment Rank-1 stayed at 98.91%. This comparison still uses
ground-truth player-match pools, the reused test split, and the external JNR model. If fewer than
two teams receive safe number seeds, the color adjustment is exactly zero.

The JNR adapter also retains its full 0--99 probability vector instead of discarding everything
except top-1. Add `--soft-number-weight 0.05` to assignment to contribute
`0.05 * sum((1 - uncertainty) * (P(number) - 0.01))` to each roster identity before Sinkhorn.
The uniform `0.01` baseline and uncertainty factor make unreadable frames nearly neutral; repeated
high-confidence agreement is still required for a hard number constraint. The weight was selected
on validation after the team-color cue was frozen. Validation independent Rank-1, MRR, and
assignment Rank-1 all reached 100%. On frozen test, independent Rank-1 rose from 98.36% to 99.45%,
Top-3 from 99.45% to 100%, and MRR from 99.00% to 99.73%; assignment Rank-1 remained 98.91%.
The same reused-test and external-model training-overlap caveats apply. Older ranking JSON files
remain valid for ordinary and hard-JNR assignment, but must be regenerated before enabling this
soft cue because they do not contain the probability evidence.

`--jnr-multiview` adds a validation-selected occlusion-resistant number-reading path. It runs the
external JNR model on the original one-sixth-to-two-thirds torso, the top 50%, and the 10%-55%
vertical region. Only the highest-score view contributes one prediction per source frame, so the
three correlated crops never become three votes. On validation, confirmed precision stayed 100%
and labelled frame-level number accuracy rose from 54.36% to 55.23%. On frozen test, confirmed
coverage rose from 79.23% to 81.42% at 100% precision; independent Rank-1/MRR and complete-batch
assignment all reached **100%**. The two corrected assignments belong to one match, so both
player- and match-cluster interval lower bounds remain zero. This triples JNR encoding, uses the
reused test split, and inherits the external model's SoccerNet overlap caveat; keep it opt-in and
validate it on a new match. Reproduce the selection with `evaluate_jnr_multiview.py`; details are
in `jnr_multiview_ablation.json`.

The same policy did not improve the real-video path. On the frozen 1,800-frame reviewed subset,
single- and multi-view both produced 94.39% correct roster frames, zero wrong or off-roster named
frames, and zero duplicate-name frames. Multi-view confirmed one fewer of all 191 tracks and
reduced throughput by 7.25%, so it is not the recommended video default. The paired run is in
`jnr_multiview_video_ablation.json`.

For several tracklets from the same match, use one batch process so the CLIP ReID network and
optional JNR network are loaded only once. Each immediate child directory is treated as one
tracklet, and one ranking JSON is written per child for `assign_tracklets.py`:

```bash
python -m experiments.soccernet_full_v2.infer \
  --checkpoint runs/soccernet_full_v8/best.pt --roster /path/to/roster \
  --queries-dir /path/to/tracklets --output /path/to/rankings \
  --top-k 30 \
  --cache /path/to/roster_features.pt --roster-numbers /path/to/numbers.json \
  --roster-teams /path/to/teams.json \
  --photo-weight 0.4 --score-pool-temperature 10 \
  --jnr-tracklet-numbers --jnr-multiview
```

For the validation-selected complete-batch cue combination, assign those rankings with:

```bash
python -m experiments.soccernet_full_v2.assign_tracklets \
  --rankings-dir /path/to/rankings --complete-tracklets --output assignments.json \
  --capacity-aware-single-votes --team-color-weight 0.05 --soft-number-weight 0.05
```

Reproduce the gated comparison (the JNR predictions are fingerprinted and cached) with:

```bash
python -m experiments.soccernet_full_v2.evaluate_jnr_gating \
  --feature-cache runs/soccernet_full_v8/number_cache_mps \
  --prediction-cache reports/jnr_predictions.json --device mps --batch-size 32 \
  --single-vote-min-score 0.97 --single-vote-max-uncertainty 0.05 \
  --capacity-aware-single-votes --team-color-weight 0.05 --soft-number-weight 0.05 \
  --output reports/jnr_soft_cues.json
```

After normalization, optimal assignment raised validation/test tracklet Rank-1 to
89.66%/89.62%. This result relies on ground-truth player-match grouping. The
tool deliberately requires `--complete-tracklets`; do not use it for fragmented tracker IDs,
edited shots, or a player who appears in multiple input tracks.
With deterministic random subsets and the full roster still available, test Rank-1 changed from
61.35% to 72.82% at 50% tracklet coverage and from 61.12% to 80.84% at 75% coverage after
CSLS plus assignment. At 25% coverage the combined result was 66.62%, so the constraint remains
most useful when the batch is fairly complete.

The batch method was also stressed with roster identities that have references and shirt numbers
but no query tracklet. With 100 deterministic distractor draws per match, adding 5/10/20 such
identities gave raw test Rank-1 of 57.49%/54.66%/51.06% and CSLS Rank-1 of
69.52%/65.21%/59.82%. CSLS therefore remains useful with substitutes or unused roster entries,
although absolute accuracy falls as the candidate roster grows.

CSLS also works without track grouping or one-to-one assignment. For a batch of independent crops,
save one complete-roster `infer.py` JSON per crop and run:

```bash
python -m experiments.soccernet_full_v2.normalize_rankings \
  --rankings-dir /path/to/crop_rankings --neighbors 10 --output normalized.json
```

Ten neighbors were selected on validation crop MRR. Cached MPS test Rank-1 increased from 44.00%
to 46.55%, Top-3 from 64.09% to 67.61%, and MRR from 58.23% to 60.65%. Player- and
match-cluster bootstrap intervals for all three differences were above zero. This is transductive:
all observations in the batch influence each identity's hub correction.

Photo retrieval metrics rank individual reference images. Fusion metrics rank one identity
prototype. The reported player-by-match pooling uses ground-truth grouping and should not be
called McByte++ end-to-end tracking accuracy.

Historical preparation scripts and their audits remain here for provenance. The current manifest
is frozen; collection/screening/repartition/finalize are dataset-building steps, not inference or
training-resume commands.
