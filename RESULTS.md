# Performance and accuracy results

This branch consolidates the final state of `chokoyo/model-performance` onto `origin/main` at
`5ac0de2`. It keeps both accepted changes and negative ablations so that the reported choices are
auditable. Runtime percentages are not additive: later profiles already include earlier changes.

## Consolidated end-to-end result

The final claim now comes from one balanced ViT-L/14 configuration, measured against one baseline
on the same machine, 1,800-frame video, x264 encoding path, and frozen reviewed labels.

| Metric | Baseline | Combined profile | Improvement |
|---|---:|---:|---:|
| Video throughput | 8.32 fps | 10.28 fps | 1.24x; +23.6% |
| Processing time | 216.4 s | 175.1 s | 19.1% lower |
| Correct known-player frame coverage | 48.32% | 96.95% | +48.62 percentage points |
| Majority-correct known tracks | 8 / 22 | 19 / 22 | +11 tracks |
| Wrong-player frames | 0 | 0 | No regression |
| Off-roster false-named frames | 0 | 0 | No regression |

The profile keeps the ViT-L/14 accuracy backbone and combines MPS FP16 and batch-32 ReID,
BoT-SORT without GMC, detector batch 4, CPU NMS, fast cut previews, roster caching, and
asynchronous x264. Its finalized second pass combines conservative distributional JNR, manual
lineup colors, unique visible names, cross-shot video prototypes, long-track photo/team evidence,
goalkeeper-kit linkage, face evidence, anchored number-text evidence, and overlap-only face aliases.
See the
[`combined profile benchmark`](reports/soccernet_full_v2/combined_profile_benchmark.json) for the
exact configuration and evaluation scope.

Accuracy here means correct displayed-frame coverage on a frozen 34-track reviewed subset (22
known players and 12 off-roster people). It does not measure detector recall or claim that all
tracks in the video were labelled. This is a development-video result, not a hardware-independent
benchmark.

An aggressive version also enabled 30-frame cadences, 60/80-pixel crop gates, and JNR early stop.
It reached 14.37 fps but only 83.95% reviewed coverage because several finalized-track adapters no
longer received enough evidence. It is rejected as the final profile.

## Earlier component ablations

The earlier reports measured components and operating points separately. They remain useful as
supporting evidence, but they are not the consolidated headline above.

Additional opt-in changes produced higher operating points:

- Paired pending-number cadence: 27.84 fps on the matched 1,800-frame run.
- Aggressive ViT-B/32: 29.89 fps, with a small accuracy/display tradeoff.
- CPU NMS with ViT-B/32: 31.89 fps with exact tested payloads and MP4 output.
- Fast cut preview with that profile: 35.65 fps, with exact output on the shared recording but a
  requirement to verify cut frames on each new video source.

The main individually accepted runtime changes include adaptive ReID sampling, crop-size gates,
MPS FP16, ReID batching, asynchronous FFmpeg, disabling GMC for continuous shots, detector batch 4,
CPU NMS, fast cut previews, and cached roster prototypes. Detailed paired measurements are in
[`reports/soccernet_full_v2/performance_summary.md`](reports/soccernet_full_v2/performance_summary.md).

## Offline complete-tracklet accuracy findings

The accepted default recipe iteratively refreshes self-seeded kit-color prototypes, rejects color
evidence for outlier tracklets, and uses the validation-selected `hs18x3_v1` hue/saturation
descriptor. On the reused 183-tracklet test set it improved independent Rank-1 from 176/183
(96.17%) to 179/183 (97.81%), and MRR from 97.95% to 98.77%. Final one-to-one assignment stayed at
181/183 (98.91%).

An experimental train-split-only jersey-number cue combines self-paced ViT-S image evidence, a
factorized ReID-feature number head, and train-only prior correction. With a soft weight of 0.05 it
reached 182/183 Rank-1 (99.45%) and 99.73% MRR. It fixed the remaining three same-team,
different-number retrieval errors, but did not fix the equal-number goalkeeper assignment swap.
This result remains experimental because the test set was reused, clustered bootstrap intervals
touch zero, local training checkpoints are not shipped, and the cue adds another image encoder.

Primary evidence:

- [`reports/soccernet_full_v2/hs_team_color_ablation.json`](reports/soccernet_full_v2/hs_team_color_ablation.json)
- [`reports/soccernet_full_v2/clean_jnr_self_paced_soft.json`](reports/soccernet_full_v2/clean_jnr_self_paced_soft.json)
- [`reports/soccernet_full_v2/detector_batch_ablation.json`](reports/soccernet_full_v2/detector_batch_ablation.json)
- [`reports/soccernet_full_v2/detector_cpu_nms_ablation.json`](reports/soccernet_full_v2/detector_cpu_nms_ablation.json)
- [`reports/soccernet_full_v2/fast_cut_detection_ablation.json`](reports/soccernet_full_v2/fast_cut_detection_ablation.json)

## Important negative results

Alternative tracker backends did not beat the selected BoT-SORT screen. YOLO11n was faster but
caused more fragments and duplicate-name frames. Uniform sparse sampling, aggressive JNR skipping,
detector compilation, Core ML ReID, hard internal-number constraints, and several pooling or
assignment variants either regressed output quality or did not provide a meaningful end-to-end
gain. Their reports remain in this branch to document what was tested and avoid repeating the same
experiments.
