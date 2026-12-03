# Soccer GIF ReID

This repository trains a roster-conditioned player matcher and includes a video demo that combines detection, tracking, and name matching. The current matcher is v8, trained on SoccerNet broadcast crops paired with roster photos. The video demo is experimental.

## Install

Run commands from the repository root. Python 3.10+ is required. On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[video,test]"
```

For GPU inference, install a CUDA-enabled PyTorch build in the environment first and check `torch.cuda.is_available()`. Use `--device cpu` if CUDA is unavailable. The optional number reader has separate dependencies in the [demo guide](experiments/soccernet_full_v2/DEMO.md).

## Prepare data

See [DATA.md](DATA.md) for public checkpoint downloads and the frozen SoccerNet archive. For saved dataset examples or training, extract the data archive at the repository root and relocate its paths:

```powershell
.\.venv\Scripts\python.exe scripts/relocate_data.py
```

For a video demo, supply detector weights, a match clip, and cropped reference photos in
`roster/<player name>/<photo>.jpg` for at least two players. Use reference photos from
outside the test clip. The [demo example](experiments/soccernet_full_v2/DEMO_EXAMPLE.md)
shows the folder layout and optional lineup and number files. The
[Arsenal–City bundle](demo_assets/arsenal_city/README.md) includes a clip and its roster photos.

## Show train or validation examples

```powershell
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_predictions --split train --count 3 --device cpu --output reports/demo_predictions
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_predictions --split val --count 3 --device cpu --output reports/demo_predictions
```

Use `--split test` for test examples or `--device cuda:0` on a configured GPU. Outputs are contact sheets and rankings of labelled player crops against reference photos. The selected examples are not split-wide accuracy results and do not test detection or tracking.

## Preview a video

```powershell
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_video `
  --video path/to/video.mp4 --roster path/to/roster --detector path/to/detector.pt `
  --checkpoint runs/soccernet_full_v8/best.pt --device cpu `
  --preview --output path/to/output.mp4
```

Replace the example paths with your own. `--video` is the input clip, `--roster` holds one subfolder per player, `--detector` and `--checkpoint` are weights, and `--output` is the annotated MP4. Choose any output name; the file must not already exist. Press `Q` or `Esc`, or close the preview window, to stop. Processing a video file with a preview window does not guarantee real-time speed.

The basic video path uses roster photos and displays `Unknown` when its heuristic gates fail. Jersey-number OCR and team-color filtering are optional experimental cues. See the [demo guide](experiments/soccernet_full_v2/DEMO.md) for those settings and track review.
For the current local accuracy-oriented recipe, use YOLO11s at 640 pixels and confidence 0.15.
Matched YOLO12s and YOLO26s replacements did not survive the longer video check; see the
[detector ablation](reports/soccernet_full_v2/detector_ablation.json).

## Model and data

V8 starts from OpenAI CLIP ViT-L/14 with a fresh GIF projection and jersey-number adapter.
It trains on paired SoccerNet broadcast crops and external reference photos, first training
the head and then fine-tuning the final two CLIP blocks. Training uses kit and background
augmentation and preserves the source images' native visual quality. The auxiliary
self-supervised stage is disabled. An identity audit found held-out players in v7's auxiliary
training data, so v7 is a historical diagnostic.

| Split | Players | Query crops | Reference photos | Matches |
|---|---:|---:|---:|---:|
| Train | 265 | 9,140 | 2,123 | 286 |
| Validation | 115 | 1,043 | 324 | 12 |
| Test | 182 | 1,448 | 818 | 12 |

Player IDs, normalized names, source matches, and image hashes are disjoint across splits.
The test split was reused during development. This is the named, reference-covered subset
of SoccerNet.

The training command also scores the saved NBA-trained GIF projection on the soccer test set.
Download that checkpoint to reproduce the cross-sport comparison. See
[data and checkpoint setup](DATA.md).

## Photo retrieval and ablations

Photo-only retrieval ranks individual reference photos. Within-match evaluation uses
reference-covered players observed in the labeled match. Whole-split evaluation uses
all 818 test reference photos.

| Model | Within-match Rank-1 | Within-match mAP | Whole-split Rank-1 | Whole-split mAP |
|---|---:|---:|---:|---:|
| Frozen DINOv2 ViT-S/14 | 8.43% | 12.83% | 0.90% | 1.72% |
| Frozen CLIP ViT-L/14 | 14.85% | 19.12% | 3.87% | 4.44% |
| DINOv2 + soccer projection head | 11.12% | 17.22% | 2.56% | 2.85% |
| CLIP + soccer projection head | 22.03% | 26.87% | **8.77%** | 8.92% |
| MuPNIT-trained GIF projection | 14.99% | 23.18% | 2.35% | 4.44% |
| Soccer v8 | **23.07%** | **28.23%** | 7.80% | **8.96%** |

With identical soccer training batches and both backbones frozen, the CLIP projection
head led DINOv2 by 10.91 percentage points in within-match Rank-1 (paired 95% CI
6.59–15.50 points). The full v8 recipe includes augmentation, visual fine-tuning, and
jersey-number supervision. See the [DINOv2 comparison](reports/soccernet_full_v2/dinov2_comparison.md).

Fusion ranks one prototype per identity, combining reference embeddings with CLIP
text embeddings for known roster numbers. The photo weight of 0.5 was selected on validation.

| Evaluation unit | Rank-1 | Top-3 | MRR |
|---|---:|---:|---:|
| Individual crop (1,448) | 43.44% | 64.43% | 57.97% |
| Player-by-match pool (183) | 55.74% | 79.23% | 69.98% |

Pools use ground-truth player and match labels to group observations. See the
[completed v8 results](reports/soccernet_full_v2/results_soccernet_full_v8.md) for verification
and the historical comparison.

The same v8 checkpoint scored 25.90% crop Rank-1 with photo-only identity prototypes and
30.52% with number-only prototypes. The corresponding pooled scores were 36.61% and
40.44%. The v7–v8 comparison used paired bootstrap intervals clustered by player, and
every reported difference had a 95% interval that included zero.

## Run roster inference

Use Python 3.10+ and an appropriate PyTorch installation for your device. Install the
project from the repository root and obtain the v8 checkpoint and number anchors using
[DATA.md](DATA.md).

```bash
python -m pip install -e .
python -m experiments.soccernet_full_v2.infer \
  --checkpoint runs/soccernet_full_v8/best.pt \
  --roster /path/to/roster --query /path/to/crop_or_tracklet \
  --no-roster-crop --roster-numbers /path/to/numbers.json --photo-weight 0.5 \
  --top-k 5 --output /path/to/ranking.json
```

Supply prepared person crops in `roster/<player_name>/*.{jpg,png,webp}` and one query crop
or a folder of observations of one player. The numbers JSON maps exact roster folder names
to jersey numbers from 0 to 99. Omit the two number-fusion arguments for photo-only inference.
The default device is `cuda:0`. Pass `--device cpu` for CPU inference.

For an offline batch in which every input is a verified complete tracklet from a different
player, the validation-selected no-external-JNR recipe is:

```bash
python -m experiments.soccernet_full_v2.infer \
  --checkpoint runs/soccernet_full_v8/best.pt \
  --roster /path/to/roster --queries-dir /path/to/complete_tracklets \
  --roster-numbers /path/to/numbers.json --roster-teams /path/to/teams.json \
  --photo-weight 0.4 --local-feature-weight 0.4 \
  --score-pool-temperature 10 --factorized-assignment-photo-weight 0.3 \
  --top-k 999 --output /path/to/rankings
python -m experiments.soccernet_full_v2.assign_tracklets \
  --rankings-dir /path/to/rankings --output /path/to/assignments.json \
  --complete-tracklets --factorized-assignment-scores \
  --self-seeded-team-color-weight 0.1 \
  --self-seeded-team-color-iterations 5 \
  --self-seeded-team-color-min-similarity 0.6
```

Refreshing the self-seeded kit prototypes until their top-1 labels stabilized preserved all
validation metrics and raised the reused test score-matrix Rank-1 from 96.17% to 96.72% and MRR
from 97.95% to 98.22%. Final Hungarian assignment stayed at 98.91%, so this is a small ranking
improvement, not an assignment gain. All 12 validation and 12 test matches converged without a
cycle; five is only a safety cap. See
[`iterative_team_color_ablation.json`](reports/soccernet_full_v2/iterative_team_color_ablation.json).

The accuracy profile also suppresses color evidence when a tracklet has cosine similarity below
`0.6` to every learned kit prototype. Train and validation selected this as the strongest
non-regressing threshold; on the reused test set it gated 8 of 183 tracklets and raised Rank-1
from 96.72% to 97.27% and MRR from 98.22% to 98.50%. Assignment remained 98.91%, including the
same two swapped goalkeepers, so this is another one-tracklet ranking gain rather than a tracking
or assignment fix. See the
[outlier-gate report](reports/soccernet_full_v2/team_color_outlier_gate_ablation.json).
New rankings use a validation-selected `hs18x3_v1` descriptor that retains three saturation
bands inside each of the 18 hue bins. Relative to the gated hue-only recipe, reused-test Rank-1
rose again from 97.27% to 97.81% and MRR from 98.50% to 98.77%; assignment remained 98.91%.
Train and validation each also gained one Rank-1 tracklet before test was scored. Regenerate
existing ranking JSON to get the new 54-value descriptor. See the
[HS descriptor report](reports/soccernet_full_v2/hs_team_color_ablation.json).
A train-split-only jersey-number experiment also provides a clean alternative to the overlapping
public JNR checkpoint. Self-paced ViT-S image evidence, a factorized ReID-feature number head, and
train-only number-prior correction were combined on validation; adding the resulting distribution
as a `0.05` soft score raised reused-test Rank-1 from 97.81% to 99.45% and MRR from 98.77% to
99.73%, while assignment stayed at 98.91%. It repaired all three remaining same-team/different-
number errors and left only the equal-number goalkeeper swap. This is an experimental candidate,
not the released default: the test split is reused, clustered bootstrap intervals touch zero, and
the local training checkpoints are not shipped. See the
[split-clean soft-number report](reports/soccernet_full_v2/clean_jnr_self_paced_soft.json).
Robust median/medoid/trimmed aggregation did not pass train and validation non-regression.
Moving the sampled torso band from 20%-60% to 25%-65% improved train and tied validation, but
changed no reused-test metric, so the original mean and region remain. See the
[HS follow-up report](reports/soccernet_full_v2/hs_descriptor_followup_ablation.json).
Hard constraints from the model's internal number anchors were also rejected. A margin of `0.22`
gave 100% confirmed precision on train and validation, but coverage collapsed from 17.6% on train
to 6.9% on validation and 1.6% on reused test; all test metrics were unchanged. Useful hard-number
coverage still requires a dedicated non-overlapping JNR model. See the
[internal-number report](reports/soccernet_full_v2/internal_number_constraint_ablation.json).
Query-adaptive softmax pooling over individual reference photos was screened as a possible
replacement for normalized mean prototypes. Across 20 temperature/blend combinations, the only
candidate that passed train and validation non-regression changed no metric; stronger pooling
regressed at least one development metric, so test remained unopened. See the
[reference-pooling report](reports/soccernet_full_v2/query_adaptive_reference_pooling_ablation.json).
Two-stage action-balanced pooling was also rejected. Although it improved both development
splits, reused-test Rank-1 fell from 97.27% to 96.72% and MRR from 98.50% to 98.13%.
Assignment accuracy stayed at 98.91% only because the repaired goalkeeper swap was replaced by a
new Inter-AC Milan identity swap. See the
[action-pooling report](reports/soccernet_full_v2/action_balanced_pooling_ablation.json).

The second command preserves the ordinary independent ranking and applies factorized scores,
one-to-one assignment, and a soft kit-color cue only to the batch assignment. The color cue
learns each team's kit prototype from the batch ranker's initial team predictions; it adds no
model pass and does not use external JNR. On the reused 183-tracklet test set, factorized
assignment scored 97.81% and the self-seeded cue scored 98.91%, while independent Rank-1
remained 96.17%. The paired assignment interval still includes zero, so validate the setting on
a new match. It requires team metadata, at least 75% roster coverage, and the exact complete-
tracklet assumption above. Do not use it on fragmented tracker IDs, repeated player appearances,
or together with the external JNR cue stack. See the
[ablation report](reports/soccernet_full_v2/self_seeded_team_color_ablation.json).

For an otherwise complete tracklet that may contain a minority of crops from an ID switch,
`--robust-tracklet-filter` applies validation-selected medoid trimming. The conservative `0.35`
trigger and 70% keep fraction passed a per-tracklet clean-safety gate on train and validation and
preserved clean test Rank-1, MRR, and assignment exactly. Under synthetic
same-match 20% contamination, test Rank-1 improved by 2.92 points and assignment by 1.97 points.
This remains an opt-in stress-test result, cannot be combined with ReID early stopping, and should
be checked on manually labelled tracker output. See the
[robust-tracklet report](reports/soccernet_full_v2/robust_tracklet_ablation.json).

The same filter was also reselected jointly with the adaptive query/reference views above. It
again chose the `0.35` trigger and 70% keep fraction, preserved every clean test rank and
assignment, and reduced the clean local-query count from 435 to 431. At 20% synthetic
contamination it improved Rank-1 by 2.40 points and assignment by 2.16 points; at 30% the gains
were 3.66 and 2.60 points while local-query views fell from about 738 to 552. Therefore
`--robust-tracklet-filter` can be added to the adaptive-view command when mixed-player tracklets
are plausible. The evidence is still synthetic; see the
[joint robust/adaptive report](reports/soccernet_full_v2/robust_adaptive_ablation.json).

When the external uncertainty-JNR model is available, an accuracy-oriented alternative is to
use the separately validated JNR cue stack. Omit `--local-feature-weight 0.4` and
`--factorized-assignment-photo-weight 0.3` from the inference command above, and add
`--jnr-tracklet-numbers --jnr-adaptive-multiview` plus the validated single-vote gates
`--jnr-single-vote-min-score 0.97 --jnr-single-vote-max-uncertainty 0.05` and tracklet early stop
`--jnr-early-stop-votes 2 --jnr-early-stop-batch-size 4`. Also add ReID early stop with
`--reid-early-stop-checks 3 --reid-early-stop-batch-size 2`; then run
assignment without `--factorized-assignment-scores` or the self-seeded cue, using
`--capacity-aware-single-votes`, `--team-color-weight 0.05`, and `--soft-number-weight 0.05`.
Adaptive multiview evaluates the two alternate torso crops only when
the default crop scores below 0.6 or has uncertainty above 0.4. On the cached test it retained
100% constrained Rank-1 and assignment while using 30.39% fewer crop-view evaluations than full
three-view JNR; it confirmed 148 rather than 149 of 183 tracklets. One warmed 1,448-crop MPS run
reduced the JNR stage from 18.93 to 13.18 seconds (1.44x), but this is not an end-to-end throughput
claim. The external reader also retains its SoccerNet training-overlap caveat. See
the [adaptive multiview report](reports/soccernet_full_v2/jnr_adaptive_multiview_ablation.json).
Stopping after two repeated accepted reads preserved the same test metrics while processing
863/1,448 frames and reduced the adaptive JNR stage from about 13.16 to 9.92 seconds (1.33x). See the
[early-stop report](reports/soccernet_full_v2/jnr_early_stop_ablation.json).
For `--queries-dir`, those active four-frame JNR checks are also round-batched automatically.
The exact same 863 frames and 1,861 crop-view evaluations were retained; one warmed MPS run fell
from 9.78 to 8.40 seconds (another 1.16x). See the
[JNR round-batch report](reports/soccernet_full_v2/jnr_round_batch_ablation.json).
The official ViT-B/8 JNR checkpoint was also tested as a direct model replacement. After selecting
its score gate on validation, it tied ViT-S/16 on every final validation/test retrieval and
assignment metric, confirmed one fewer test tracklet (145 versus 146), and processed only 16.95
versus 185.44 crops/s in a matched warmed 128-crop MPS benchmark. The adapter can load either
official checkpoint, but ViT-S remains the selected default; see the
[ViT-B ablation](reports/soccernet_full_v2/jnr_base_calibrated.json).
The compatible selected video changes were also rerun together as one balanced ViT-L/14
configuration on the same 1,800-frame recording. The timing includes finalized-track adaptation
and a second render pass. Against a same-run streaming/GMC baseline using the same x264 encoding
path, throughput rose from **8.32 to 10.28 fps** (**+23.6%**) and frozen reviewed known-player
frame coverage rose from **48.32% to 96.95%** (**+48.62 points**), with no reviewed wrong-player,
off-roster false-name, or displayed duplicate-name frames. This is the consolidated end-to-end
claim; the higher B/16/B/32 speed and complete-tracklet Rank-1 figures below are separate operating
points. See the
[combined-profile report](reports/soccernet_full_v2/combined_profile_benchmark.json).

For the video path, `--stop-number-reader-after-confirmation` avoids further JNR calls after a
tracker ID's number is confirmed. Paired 600-frame runs retained exactly the same final track
payload while reducing JNR crop evaluations by 25.2%-26.9% and improving one-run MPS throughput
by 1.1%-1.4%. It remains opt-in because freezing the first confirmation prevents later correction;
see the [video JNR early-stop report](reports/soccernet_full_v2/jnr_video_early_stop_ablation.json).
The complementary `--named-sample-every 20` keeps the original ten-frame ReID interval until a
track is confirmed, then samples it less often. It preserved every displayed-frame count in paired
hard-vote and distributional-JNR runs, reduced ReID crop evaluations by 11.9%-12.9%, and improved
one-run MPS throughput by 8.5%-9.6%. A uniform fifteen-frame interval lost 5.12 points of reviewed
correct-frame coverage and was rejected. See the
[video adaptive-sampling report](reports/soccernet_full_v2/reid_video_adaptive_sampling_ablation.json).
An aggressive `--named-sample-every 30` follow-up on top of the other accepted settings preserved
the same 58 track displays, removed another 4.2%-4.3% of ReID evaluations, and added 2.4%-2.5%
throughput. It brings the combined measured gain to 32.9%-34.3% but checks within-team tracker
switches less frequently, so twenty frames remains the conservative recommendation.
For the high-abstention JNR path, `--number-pending-reid-sample-every 30` additionally keeps every
number-reader observation but runs only two adjacent appearance checks per thirty-frame window
after the first three observations. A number confirmed on a skipped-ReID frame triggers immediate
ReID, while the adjacent checks retain the two-frame appearance-reset guard. Paired 600/1,800-frame
runs reduced ReID crops by 25.4%/21.8% and raised throughput by 10.1%/7.4%; their final track
payloads and annotated MP4 files were exact matches. It remains opt-in because appearance-switch
checks are coarser and the validation covers one match; see the
[pending-number cadence report](reports/soccernet_full_v2/pending_number_reid_cadence_ablation.json).
For the included 1080p video, `--min-crop-side 60` additionally skips the smallest 6.4% of sampled
boxes. It preserved every displayed-frame count in both JNR modes, removed another 7%-8% of ReID
and JNR crop evaluations, and improved one-run MPS throughput by another 5.1%. The three video
efficiency flags together measured 15.7%-16.5% faster than the unoptimized runs. The threshold is
resolution-dependent and remains opt-in; see the
[video crop-gate report](reports/soccernet_full_v2/video_crop_gate_ablation.json).
Apple-MPS runs can additionally use `--reid-mps-fp16`. It retained cached-test Rank-1, Top-3,
median rank, and assignment (MRR decreased by 0.027 points), preserved every displayed-frame count
in both video JNR modes, and added 7.2%-7.8% throughput. Combined with the three crop-saving flags,
the paired video runs were 24.7%-25.0% faster than their unoptimized baselines. It remains opt-in;
see the [MPS FP16 report](reports/soccernet_full_v2/reid_mps_fp16_ablation.json).
On the tested MPS machine, `--reid-batch-size 32` adds another 2.6%-2.7% video throughput while
preserving every displayed-frame count. Together, the five accepted video efficiency settings
measured 28.1%-28.2% faster than the unoptimized runs. The larger batch remains opt-in because
memory and optimal size are hardware-dependent; see the
[ReID batch report](reports/soccernet_full_v2/reid_video_batch_ablation.json).
Keeping the base crop gate at 60 and adding `--named-min-crop-side 80` only after confirmation
removes another 2.2%-2.8% of ReID evaluations and adds 1.3%-1.6% throughput with identical
displayed outputs. A uniform 70-pixel gate was rejected because it delayed correct labels. All
six accepted video settings together measured 29.8%-31.0% faster than the unoptimized runs, or
32.9%-34.3% with the more aggressive thirty-frame named-track cadence.
If FFmpeg with `libx264` is available, `--video-writer ffmpeg-x264` replaces only the output
encoder. It preserved the complete semantic prediction payload and all 600 output frames while
adding 8.5%-8.7% end-to-end throughput. With the aggressive cadence, the total measured gain over
the original runs reached 44.5%-45.8%. For offline throughput, `ffmpeg-x264-async` additionally
overlaps pipe writes through a bounded two-frame queue. On the current 1,800-frame fast profile it
raised throughput from 23.62 to 25.86 fps (+9.46%) and reduced full-command time from 78.29 to
71.62 seconds; the synchronous and asynchronous MP4 files had the same SHA-256 and their semantic
predictions were identical. The queue can retain about 50 MB of additional 4K BGR frames. OpenCV
`mp4v` remains the dependency-free default; see the
[video-writer report](reports/soccernet_full_v2/video_writer_ablation.json).
For continuous broadcast shots, `--tracker configs/botsort_no_gmc.yaml` additionally disables
BoT-SORT camera-motion compensation. It reduced matched tracker-only wall time by 31.8%-32.3% and
raised complete-pipeline throughput by 12.5% over 600 frames and 16.9% over 1,800 frames. On the
frozen 34-track reviewed subset, correct named-player coverage rose from 48.32% to 55.18%, with no
wrong or off-roster names, although one unnamed goalkeeper track fragmented. Keep the standard
`botsort.yaml` default for strong pans, zooms, or camera shake until this opt-in profile is checked
on more matches; see the [GMC ablation](reports/soccernet_full_v2/botsort_gmc_ablation.json).
Newer tracker backends were also screened with the same YOLO11s detections. OC-SORT, Deep
OC-SORT, and FastTrack produced 62-68 rather than 57 tracks over 600 frames; TrackTrack recovered
coverage after matching its confidence gates and disabling GMC, but still produced 62 tracks and
was about 12% slower. Raising BoT-SORT's association gate from `0.8` reduced 1,800-frame raw
tracks from 191 to 172/158/145 at `0.82`/`0.85`/`0.9`, but every relaxed setting joined an
Arsenal track to Manchester City number 30; `0.9` also joined the purple goalkeeper to Arsenal
number 6. Longer lost-track buffers changed no output. Keep `match_thresh: 0.8`; fewer tracks are
not an accuracy gain when they come from identity switches. See the
[tracker-backend report](reports/soccernet_full_v2/tracker_backend_ablation.json).
Enabling BoT-SORT's native detector-feature ReID was also rejected in a reproducible paired
600-frame run. It recovered 1.4% more exported person-frames, but increased detected track
fragments from 58 to 75 (+29.3%) and reduced mean track length from 182.1 to 161.3 frames;
stricter spatial and appearance gates increased fragmentation further. The isolated experiment
is retained as `configs/botsort_reid.yaml`, but it is not a recommended inference setting.
Dynamic `torch.compile` was rejected for this ReID path: the loop was 1.0% faster, but the complete
600-frame command was about 12% slower after compile startup.
Detector-side follow-ups were also rejected: reducing YOLO11s from 640 to 608 pixels added only
0.37% throughput and changed 28 common track displays, while MPS FP16 added only 1.06% and changed
downstream tracking. A static ONNX export did run through ONNX Runtime's Core ML execution
provider, but was 4.6% slower over 1,800 frames and changed downstream track association; direct
Core ML export was also blocked by the local TorchScript/Core ML converter combination. The
detector therefore remains native PyTorch/MPS FP32 at 640 pixels; see the
[detector Core ML report](reports/soccernet_full_v2/detector_coreml_ablation.json).
A frozen ImageNet ResNet-50 with a matched soccer-trained projection head was 7.66x faster than
CLIP ViT-L/14 on 128 crops, but test Rank-1/mAP fell from 7.80%/8.96% to 1.17%/2.12%, so it is not
a viable ReID replacement. See the
[ResNet-50 ablation](reports/soccernet_full_v2/resnet50_reid_ablation.json).
An official person-ReID OSNet-x1.0 MSMT17 checkpoint was also tested with the same deterministic
soccer projection-head protocol. It reached only 2.14%/2.67% test Rank-1/mAP. A validation-selected
score fusion with soccer v8 chose an OSNet weight of exactly zero because every nonzero weight
reduced validation mAP, so OSNet was rejected both as a replacement and as a complement. The
external source and checkpoint are explicit inputs to `compare_osnet.py`; see the
[OSNet ablation](reports/soccernet_full_v2/osnet_reid_ablation.json).
CLIP ViT-B/16 is a more useful speed/accuracy trade-off. With the same soccer projection-head
recipe it reached 6.42%/6.82% test Rank-1/mAP and ran 4.31x faster at batch 32. In the optimized
1,800-frame video pipeline, the high-abstention JNR configuration plus `--min-margin 0.15` ran at
22.38 rather than 11.79 fps, kept the frozen clear-track score unchanged, and rejected one
manually reviewed mixed-track false name. This is an opt-in fast profile, not the accuracy
default: retrieval remains 1.38/2.14 points below ViT-L/14 and the stricter streaming threshold
was selected on one development video. Run `compare_clip_vitb16.py` to create the self-contained
checkpoint; see the [ViT-B/16 ablation](reports/soccernet_full_v2/clip_vitb16_reid_ablation.json).
For an aggressive high-abstention profile, the same script also accepts
`--clip-model ViT-B/32 --out runs/soccernet_clip_vitb32`. Its soccer projection reached
4.56%/5.69% test Rank-1/mAP, below B/16's 6.42%/6.82%, but matched crop encoding was 3.31x faster.
With the current number-gated fast settings, 600/1,800-frame throughput rose another 27.1%/7.4%;
all identity labels matched B/16 and the only display difference was seven fewer verified Enzo
Fernandez frames. Keep `--min-observations 3`, `--min-margin 0.15`, and the default appearance
threshold. B/32 remains an opt-in throughput trade-off, not the recommended accuracy or fast
default; see the [ViT-B/32 ablation](reports/soccernet_full_v2/clip_vitb32_reid_ablation.json).
The two CLIP backbones also contain complementary retrieval signal. A validation-selected
ViT-L/14 + ViT-B/16 score ensemble raised matched MPS test whole-split Rank-1/mAP from
7.87%/8.99% to 8.77%/9.98%, and per-match Rank-1/mAP from 22.86%/28.15% to
23.96%/29.16%. Both mAP gains had positive player-clustered paired intervals. A number-aware
adaptive variant invoked ViT-B/16 for 19.1% of test tracklet frames and raised tracklet Rank-1
from 55.19% to 57.38%, but its Rank-1 interval still included zero and Top-3 fell by 2.19 points.
Keep this as a research accuracy candidate rather than an inference default: the full ensemble
adds 23.4% warmed ReID time. Joint calibration with the current local-feature, temperature-10
score-pooling, and factorized-assignment recipe selected a ViT-B/16 weight of exactly zero, so
the ensemble is not exposed in complete-tracklet inference. See the
[CLIP ensemble ablation](reports/soccernet_full_v2/clip_ensemble_ablation.json).
Keep the ordinary `--appearance-threshold 0.35` with the ViT-B/16 profile. Thresholds 0.50 and
0.52 added resets but changed no displayed label; 0.65 lost 92 verified correct frames.
Further fast-profile screening did not produce another safe gain. YOLO11n was 18.3% faster over
600 frames but created 13 more track fragments, two fewer named tracks, and 294 duplicate-name
frames. MPS fast-math added only 0.6% median throughput. A separate 70-pixel JNR crop gate matched
the 600-frame output but lost 119 named frames on the longer run for only 1.0% throughput, so the
flag was not retained. Cross-frame ReID batching saved only 2% of the ReID stage and changed
embeddings with batch shape; moving the person filter after all-class NMS changed complete-pipeline
throughput by only 0.009%. These negative checks are included in the ViT-B/16 ablation.
Detector micro-batching is a separate safe runtime gain on Apple MPS. Add
`--detector-batch-size 4` to the saved-video fast profile; YOLO inference is batched, but BoT-SORT
still updates once per frame and batches stop at shot cuts. It preserved every track boundary,
display count, crop counter, and reset event over both 600 and 1,800 frames while adding
5.8%-6.3% throughput. The complete 1,800-frame profile reached 23.68 fps, 2.35x the original
ViT-L/14/GMC run. The same option is available in `review_tracks.py`; a paired 600-frame export
was 6.0% faster with identical track rows. Use the same nondefault batch size for review and
inference so their fingerprints match. Batch 1 remains the default and is required for preview;
see the [detector batch report](reports/soccernet_full_v2/detector_batch_ablation.json).
On Apple MPS, `--detector-cpu-nms` can additionally retain only the box channels and selected
person score, transfer that reduced detector microbatch once, and run equivalent one-class
Ultralytics NMS on CPU. It preserved every tested box, tracker ID,
prediction field, and annotated-video byte while adding 5.1%-6.8% complete-pipeline throughput.
Removing the unused class logits added another 0.42%-0.65% in matched 600/1,800-frame runs.
With the aggressive ViT-B/32 profile, the 1,800-frame run reached 31.89 fps, about 3.16x the
original ViT-L/14/default-GMC result. Keep the flag opt-in because CPU/GPU balance and transfer
cost are hardware-dependent; see the
[CPU-NMS report](reports/soccernet_full_v2/detector_cpu_nms_ablation.json).
For checked video sources, `--fast-cut-detection` replaces the 96x54 shot-change preview's costly
area resize with linear interpolation. It preserved cut frames, every prediction field, and the
MP4 hash on the shared recording while raising the B/16 600-frame run from 25.97 to 29.70 fps and
the B/32 1,800-frame run from 31.86 to 35.65 fps. Keep it opt-in and inspect reported cut frames on
each new source; interpolation can change a visual-difference heuristic. See the
[fast-cut report](reports/soccernet_full_v2/fast_cut_detection_ablation.json).
Detector box coordinates and track IDs are also transferred from MPS to CPU once per detector
microbatch rather than twice per frame. This reduced the isolated 120-frame transfer stage from
49.1 to 8.0 ms with identical integer rows; the observed full-pipeline gain was below one percent,
so it is enabled automatically rather than exposed as another tuning flag.
For repeated runs with the same roster, add `--roster-cache path/to/roster_features.pt`. The
first run writes content-fingerprinted photo prototypes atomically; later runs load them with
PyTorch's weights-only loader. On the ViT-B/16 MPS profile, the median matcher startup fell from
1.13 to 0.32 seconds, and a paired 600-frame full command fell from 31.83 to 31.00 seconds with
the complete semantic prediction payload unchanged. Checkpoint, roster photos, feature settings,
device type, or PyTorch changes invalidate the cache automatically; see the
[roster-cache report](reports/soccernet_full_v2/roster_cache_ablation.json).
Directly pruning one generic CLIP transformer block while retaining both soccer-finetuned blocks
was also rejected: validation Rank-1/mAP fell by 3.55/2.88 points for only about 4% ReID speedup.
More aggressive pruning caused still larger embedding drift; see the
[block-pruning report](reports/soccernet_full_v2/clip_block_pruning_ablation.json).
Core ML fixed-batch export was numerically stable and reached 29.0 versus 17.9 crops/s in a dense
microbenchmark, but padding sparse video batches made the 1,800-frame loop 7.3% slower and the
complete command 7.8% slower. A later ViT-B/16 batch-8 follow-up became faster only after startup
was amortized over the full 7,255-frame recording, reducing complete-command time by just 1.63%
despite a 167 MiB external package; reset-similarity diagnostics also drifted numerically. The
demo therefore retains PyTorch MPS FP16. The optional
`export_reid_coreml.py` utility reproduces the package for future runtime work; see the
[Core ML ablation](reports/soccernet_full_v2/reid_coreml_ablation.json).
The same precision change was rejected for JNR: full validation/test inference changed 70
top-number decisions and 15 default gates, while the paired video run improved by only 0.53%.
JNR remains FP32; see the
[JNR precision report](reports/soccernet_full_v2/jnr_mps_fp16_ablation.json).
The separate ReID early stop encodes naturally sorted frames two at a time and stops after the
pooled top identity repeats at three checks. The policy matched full-tracklet validation under
six deterministic frame orders. On test it retained both 100% constrained Rank-1 and assignment,
as well as every pre-constraint metric, while encoding 954/1,448 frames. One warmed MPS ReID-stage
run fell from 104.10 to 72.44 seconds (1.44x); this is not end-to-end latency. See the
[ReID early-stop report](reports/soccernet_full_v2/reid_early_stop_ablation.json).
With `--queries-dir`, active tracklets are automatically advanced together so their next
two-frame checks share model batches. This does not change any tracklet's stopping rule. On the
same test paths, it preserved the exact 954-frame set and reduced the warmed ReID stage from
70.44 to 66.47 seconds (another 1.06x). See the
[round-batch report](reports/soccernet_full_v2/reid_round_batch_ablation.json).

## Reproduce v8

Prepare the frozen paired dataset, OpenAI CLIP backbone, number anchors, and NBA baseline
checkpoint using [DATA.md](DATA.md), then run these commands from the repository root.

```bash
python -m experiments.soccernet_full_v2.train_v2 \
  --out runs/soccernet_full_v8_reproduction --ssl-epochs 0 \
  --head-epochs 30 --finetune-epochs 15 --steps 500 --batch 16 --workers 2 \
  --number-weight 2 --flat-kit .2 --number-unknown uniform --select fused
python -m experiments.soccernet_full_v2.number_channel \
  --checkpoint runs/soccernet_full_v8_reproduction/best.pt --workers 2
```

For project layout and experiment status, see [INDEX.md](INDEX.md) and [reports/EXPERIMENT_STATUS.md](reports/EXPERIMENT_STATUS.md). See [README_LEGACY.md](README_LEGACY.md) for historical working notes.
