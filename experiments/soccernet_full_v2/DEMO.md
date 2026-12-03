# Soccer demo

The script `demo_predictions.py` uses the v8 matcher and writes a contact sheet plus JSON rankings. It selects cases in manifest order, without choosing examples by prediction outcome. These are examples for the presentation, not an accuracy estimate.

## Setup

Download and unpack the data and v8 checkpoint archives described in [`DATA.md`](../../DATA.md). Run `python scripts/relocate_data.py` after extraction because the manifest contains paths from the training host. Create a Python environment and install dependencies with `python -m pip install -e ".[test]"`. Check that `runs/soccernet_full_v8/best.pt`, `data/soccernet_full_v2/manifest.jsonl`, and every referenced crop exist.

## Saved dataset examples

From the repository root, run:

```powershell
python -m experiments.soccernet_full_v2.demo_predictions --split train --count 3 --device cpu
python -m experiments.soccernet_full_v2.demo_predictions --split val --count 3 --device cpu
python -m experiments.soccernet_full_v2.demo_predictions --split test --count 3 --device cpu
```

Outputs go to `reports/demo_predictions/<split>/`. Each sheet shows the broadcast crop and the top three reference photos. The JSON records the true name, predicted name, and scores. Train cases are seen identities; validation and test use identities excluded from soccer training. These sheets use a labelled match's reference-covered identities as candidates, which is smaller than a full team roster.

Add `--with-numbers` to the same commands to use known roster numbers and the validation-selected v8 photo weight of 0.5. These predictions go to `<split>_numbers/`; the photo-only and number-fused outputs use the same query cases. The jersey numbers come from the labelled manifest, so this is a controlled comparison, not a number-reading demo.

## Outside images

Prepare `roster/<player name>/*.jpg` with photos unrelated to the query image, then run:

```powershell
python -m experiments.soccernet_full_v2.demo_predictions --query path/to/player_crop.jpg --roster path/to/roster --prepared-roster --device cpu
```

For a folder of genuine observations of the same player, pass the folder as `--query`. The script reports a ranking but cannot score accuracy without an independent identity label. Avoid using a photo of the same moment in both the query and roster.

The example uses `--prepared-roster` because the inference script's default crop-weight path comes from the training host. Crop the player out of each reference photo before running it. To use full photographs instead, install the optional `masks` dependencies and pass `--roster-weights path/to/yolo-seg.pt`. Optional number fusion uses `--roster-numbers path/to/numbers.json --photo-weight 0.5`; JSON keys must match roster directory names and the matching `weights/number_text.pt` must be installed.

The crop-ranking script starts from player crops. Its labelled crop folders are not tracker output.

## Video with detector-generated tracks

`demo_video.py` connects the v8 matcher to YOLO detection and BoT-SORT tracking. It accepts both continuous footage and edited highlights. Start with a short continuous shot so it is easier to check the labels. Put cropped reference photos in `roster/<player name>/<photo>.jpg`; include at least two players. Club, training, and national-team photos can all be used, but check that each crop shows the right player. Do not take reference photos from the video you are testing. You also need a local YOLO detector checkpoint. Ultralytics can download its small public `yolo11n.pt` model when online:

```powershell
python -m pip install -e ".[video]"
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
python -m experiments.soccernet_full_v2.demo_video --video path/to/clip.mp4 --roster path/to/roster --detector yolo11n.pt --device cpu --max-frames 100
```

Add `--preview` to show each annotated frame in a Tk window while inference runs. Press `Q` or `Esc`, or close the window, to stop safely; the MP4 then contains only frames processed so far. `--preview-max-width 960` shrinks the window without changing the saved video resolution. This works with the headless OpenCV build used on this Windows machine because the window uses Tkinter and Pillow, not `cv2.imshow`. It needs a graphical desktop. The window is paced no faster than the input video's frame rate, but slower inference makes playback lag; it does not turn a video file into a live camera feed. Measure model throughput with preview off.

Choose a fresh `--output` path for each run; the script will not overwrite an existing MP4. Without `--output`, it writes to `reports/demo_predictions/video.mp4`.

The basic video path detects and tracks people, then compares sampled crops with roster photos. Number reading, number fusion, and team-color filtering live in `optional_cues.py` and run only when enabled. A photo-only run does not load an OCR or JNR reader. This is a visual demo, not a measured accuracy result.

When using the external reader through `--ocr-numbers --number-reader jnr`, optional
`--jnr-multiview` evaluates the default torso, top 50%, and 10%-55% vertical crop, then keeps one
highest-confidence prediction per source frame. It improved the cached complete-tracklet benchmark
to 100% independent and assignment Rank-1, but triples JNR encoding and has not been independently
validated on another match. On the frozen 1,800-frame video review it changed no scored output,
confirmed one fewer track overall, and reduced throughput from 7.39 to 6.86 fps, so keep it opt-in
and do not enable it in the default video command.

For `infer.py` on verified complete tracklets, `--jnr-adaptive-multiview` is a separate
validation-selected cascade: it runs the two alternate crops only when the default view scores
below 0.6 or has uncertainty above 0.4. It preserved the full multiview cached-test Rank-1 and
assignment while reducing crop-view evaluations by 30.39%; one warmed MPS benchmark made the JNR
stage 1.44x faster. This has not improved the reviewed video path, so the video command
intentionally keeps only the full opt-in flag above.

For complete tracklets, add `--jnr-early-stop-votes 2 --jnr-early-stop-batch-size 4` to stop
after two repeated accepted reads, checking at four-frame intervals. It preserved the adaptive
test metrics while processing 863 instead of 1,448 frames and made the warmed JNR stage another
1.33x faster. Do not use this assumption on a fragmented or identity-switching tracker ID.
With `--queries-dir`, the next four JNR frames of active tracklets are round-batched automatically.
It retained the exact same 863 frames and 1,861 view evaluations while reducing a warmed MPS JNR
stage from 9.78 to 8.40 seconds (1.16x). It does not apply to a single query or live video.

For the same verified complete-tracklet `infer.py` path with identity score pooling at temperature
10, add `--reid-early-stop-checks 3 --reid-early-stop-batch-size 2`. It stops ReID encoding after
the pooled top identity repeats at three checks. Six validation frame-order stresses selected the
policy; it retained the full test metrics while encoding 954 instead of 1,448 frames and reduced a
warmed MPS ReID-stage run from 104.10 to 72.44 seconds (1.44x). This is not enabled in the live
video path and should not be applied across a fragmented or identity-switching tracker ID.
When `infer.py` receives `--queries-dir`, it also round-batches the next two frames of active
tracklets automatically. The benchmark processed the exact same 954 paths as sequential early
stop and reduced its warmed ReID stage from 70.44 to 66.47 seconds (1.06x). This scheduling
optimization does not apply to a single `--query` or to the live video path.

For an accuracy-oriented run without the external JNR dependency, add
`--local-feature-weight 0.4`. This validation-selected option blends the ordinary full-player
embedding with an upper-body embedding and improved cached-test complete-tracklet Rank-1 from
93.44% to 96.17%. It encodes every reference and sampled crop twice, so leave it disabled when
throughput matters. Do not combine it with the full hard/soft JNR stack: that combination was
slightly worse than global-only features on the reused test split.

For accuracy-oriented `infer.py` runs on verified complete tracklets, keep most of that gain at
lower cost by using identity score pooling and adding
`--local-feature-weight 0.4 --adaptive-local-margin 0.03` plus
`--adaptive-reference-similarity 0.8 --reference-local-feature-weight 0.5`. The query gate uses
the global pooled top-1 margin; the reference gate uses leave-one-out global consistency within
each identity. Both were selected on validation only. On the cached test they encoded 435 of
1,448 query local views and 468 of 818 reference local views. Rank-1 rose from 93.44% to 95.63%,
MRR from 96.06% to 97.29%, and assignment Rank-1 from 93.99% to 95.63%. Full two-view inference
reached 96.17%, 97.67%, and 96.72%, respectively. A warmed MPS first run took 233.29 instead of
338.81 seconds (1.45x faster); with reusable roster features it took 126.20 instead of 200.19
seconds (1.59x faster). Do not combine this gate with ReID early stopping until their joint policy
has been calibrated. See
`reports/soccernet_full_v2/adaptive_global_local_ablation.json`.

Do not transfer these adaptive-view thresholds to the streaming photo-only video path. With the
parameters frozen above, a check on 22 clear manually labelled tracks from the 1,800-frame video
scored 6/22 for global photo-only features but 5/22 for both full and adaptive local features.
Adaptive inference used only 12 local crop views, so it saved compute but did not preserve video
accuracy. The live demo therefore keeps its separately evaluated JNR gating path; see
`reports/soccernet_full_v2/adaptive_local_video_check.json`.

`--sample-every 10` and `--min-observations 3` control when a track can first receive a name. The optional `--min-agree 3` requires three of the last five sampled crops to favor that name; the default is 1. A track shows `Unknown` until the checks pass or when the top two matches are too close. After a shot cut or two sharp embedding changes, it loses its name and starts again.

For a lower-cost streaming run, `--named-sample-every 20` retains ten-frame sampling until a
track is named (and its number is confirmed when number reading is active), then checks ReID every
twenty frames. In paired 600-frame hard-vote and distributional-JNR runs, all 58 tracks retained
exactly the same displayed-frame counts while ReID crop evaluations fell by 11.9%-12.9% and
one-run MPS throughput improved by 8.5%-9.6%. Uniformly changing `--sample-every` to 15 was faster
but lost 5.12 points of correct-frame coverage, so it was rejected. The adaptive option remains
off by default because a later tracker identity switch can be detected less quickly. See the
[adaptive sampling report](../../reports/soccernet_full_v2/reid_video_adaptive_sampling_ablation.json).
For a more aggressive throughput setting, `--named-sample-every 30` on top of the other accepted
optimizations retained the same 58 track displays, removed another 4.2%-4.3% of ReID crops, and
added 2.4%-2.5% throughput. The combined gain was 32.9%-34.3% over the original runs. Twenty
frames remains the conservative recommendation because it checks within-team ID switches sooner.

When `--require-ocr-number` is active, `--number-pending-reid-sample-every 30` keeps JNR at the
ordinary ten-frame cadence but reduces appearance encoding after the first three observations.
It retains two adjacent ReID checks per window so the existing two-observation appearance reset
still works, and immediately promotes a crop to ReID when that crop confirms a number. Matched
600/1,800-frame runs reduced ReID crop evaluations by 25.4%/21.8% and improved throughput by
10.1%/7.4%; every final track payload and the annotated MP4 files matched. Keep it opt-in until
the coarser switch checks are reviewed on more matches. See the
[pending-number cadence report](../../reports/soccernet_full_v2/pending_number_reid_cadence_ablation.json).

For offline saved-video throughput, `--video-writer ffmpeg-x264` pipes annotated frames to an
ultrafast x264 process instead of OpenCV `mp4v`. FFmpeg with `libx264` must be installed and on
`PATH`. Paired 600-frame runs preserved the complete semantic prediction payload and decoded frame
count while adding 8.5%-8.7% throughput; with the aggressive named-track cadence, total measured
throughput was 44.5%-45.8% above the original runs. The codecs are lossy, so output pixels are not
bit-identical. For the fastest offline path, use `--video-writer ffmpeg-x264-async`; a bounded
two-frame queue overlaps pipe writes with inference. On the current 1,800-frame fast profile it
raised throughput from 23.62 to 25.86 fps and reduced full-command time from 78.29 to 71.62
seconds. The synchronous and asynchronous FFmpeg outputs had the same SHA-256 and identical
semantic predictions. At 4K, the queue can retain about 50 MB of additional BGR frames. OpenCV
remains the dependency-free default. See the
[video-writer report](../../reports/soccernet_full_v2/video_writer_ablation.json).

For timing runs on a disk-constrained machine, `--video-writer ffmpeg-x264-null` uses the same
asynchronous ultrafast x264 encoder but discards encoded bytes through FFmpeg's null muxer. It
retains inference, annotation, queueing, and encoding work and can still write `--predictions`, but
it deliberately creates no playable MP4. Use it only for benchmarks, not demo export.

For continuous broadcast shots, `--tracker configs/botsort_no_gmc.yaml` keeps BoT-SORT association
thresholds but disables camera-motion compensation. Matched tracker-only runs were 31.8%-32.3%
faster, and full 600/1,800-frame runs gained 12.5%/16.9% throughput. The frozen reviewed subset had
no new wrong or off-roster names and gained two correct number confirmations, but one unnamed
goalkeeper track split. Treat this as an opt-in fast profile: the standard `botsort.yaml` remains
safer for footage with strong camera motion. Use the same tracker path in `review_tracks.py` and
`demo_video.py`; see the
[GMC ablation](../../reports/soccernet_full_v2/botsort_gmc_ablation.json).

OC-SORT, Deep OC-SORT, FastTrack, and TrackTrack were tested as backend replacements on the same
clip. None improved the matched speed/fragmentation screen over BoT-SORT no-GMC. Relaxing
BoT-SORT's `match_thresh` did reduce the number of short fragments, but values `0.82`, `0.85`, and
`0.9` all created a manually confirmed cross-team association; the most permissive setting also
joined the goalkeeper to an outfield player. Increasing `track_buffer` from 30 to 60 or 90 frames
changed no emitted track row. Retain the `0.8` association default and judge alternatives by
reviewed identity switches, not raw track count; see the
[tracker-backend report](../../reports/soccernet_full_v2/tracker_backend_ablation.json).

BoT-SORT's native detector-feature ReID is not recommended for this footage either. A paired
600-frame run increased detected fragments from 58 to 75 and shortened the mean exported track
from 182.1 to 161.3 frames. Requiring stronger overlap and appearance agreement made the result
worse, so `configs/botsort_reid.yaml` is kept only to reproduce the rejected experiment.

On the included 1080p recording, adding `--min-crop-side 60` to that adaptive command filtered
only the smallest 6.4% of ten-frame box candidates. In paired hard-vote and distributional-JNR
runs, every track's displayed-frame counts again stayed identical, ReID and JNR crop evaluations
fell by another 7%-8%, and one-run MPS throughput improved by another 5.1%. Together with number
early stopping and named-track sampling, throughput was 15.7%-16.5% above the unoptimized video
run. The pixel threshold is resolution-dependent and therefore remains opt-in. YOLO11s at 512,
`torch.compile`, and CoreML export were also checked but did not produce a safe runtime win. See
the [crop-gate report](../../reports/soccernet_full_v2/video_crop_gate_ablation.json).

For a more aggressive confirmed-track optimization, add `--named-min-crop-side 80` while keeping
the base gate at 60. Initial identity/number confirmation still sees every 60-pixel crop; only
already-confirmed tracks require 80 pixels. It removed another 2.2%-2.8% of ReID evaluations,
retained every displayed-frame count in both JNR modes, and added 1.3%-1.6% throughput. A uniform
70-pixel gate was rejected because it delayed ten correct frames on the reviewed subset. With all
six accepted video settings, the paired runs measured 29.8%-31.0% faster than unoptimized. The
80-pixel gate remains opt-in because it checks distant tracker switches less often.
YOLO11s at 608 pixels and detector-side MPS FP16 were also rejected: they added only 0.37% and
1.06% throughput respectively while changing downstream tracks and displayed-label timing.
A static YOLO11s ONNX export successfully selected ONNX Runtime's Core ML execution provider, but
was 4.6% slower than PyTorch/MPS over 1,800 frames and changed downstream track association.
Direct Core ML export also failed on dynamic YOLO11 attention shapes with the tested
`coremltools 9.0` and `torch 2.15.0` combination, so neither detector backend is integrated. See
the [detector Core ML report](../../reports/soccernet_full_v2/detector_coreml_ablation.json).
A frozen ImageNet ResNet-50 plus a matched soccer-trained projection head was 7.66x faster than
CLIP ViT-L/14, but test Rank-1/mAP fell from 7.80%/8.96% to 1.17%/2.12%; it is therefore rejected
as the video ReID replacement. The reproducible comparison is in `compare_resnet50.py` and
[its report](../../reports/soccernet_full_v2/resnet50_reid_ablation.json).
For a throughput-oriented checkpoint, run
`python -m experiments.soccernet_full_v2.compare_clip_vitb16`; OpenAI CLIP downloads ViT-B/16 to
`weights/` and the script writes a self-contained `runs/soccernet_clip_vitb16/best.pt`. With the
same soccer projection-head recipe, test Rank-1/mAP reached 6.42%/6.82% rather than ViT-L/14's
7.80%/8.96%, while MPS FP16 batch-32 crop encoding was 4.31x faster. On the 1,800-frame optimized
high-abstention JNR command, use that checkpoint with `--min-margin 0.15`; it ran at 22.38 rather
than 11.79 fps, retained the frozen clear-track score, and rejected the one additionally reviewed
mixed-track false name. Keep ViT-L/14 as the accuracy default and validate the 0.15 threshold on
another match before generalizing it. See the
[ViT-B/16 report](../../reports/soccernet_full_v2/clip_vitb16_reid_ablation.json).
For a more aggressive number-gated profile, add `--clip-model ViT-B/32` and a separate
`--out runs/soccernet_clip_vitb32` when creating the checkpoint. ViT-B/32 crop encoding was 3.31x
faster than B/16 and added 7.4%-27.1% end-to-end throughput in the matched 600/1,800-frame runs,
but its independent test Rank-1/mAP fell to 4.56%/5.69%. The video identity labels matched B/16
except that one verified Enzo track was named for seven fewer frames. Keep three observations,
margin 0.15, and appearance threshold 0.35. Treat this as an aggressive opt-in rather than the
recommended fast checkpoint; see the
[ViT-B/32 report](../../reports/soccernet_full_v2/clip_vitb32_reid_ablation.json).
Do not raise `--appearance-threshold` for the ViT-B/16 checkpoint: 0.50 and 0.52 changed no display, while
0.65 removed 92 correct frames from the frozen review. Keep its default value of 0.35.
Keep YOLO11s and the shared 60-pixel crop gate as well. In follow-up screening, YOLO11n was faster
but fragmented tracks and produced duplicate names; process-wide MPS fast-math added under 1%; and
a separate 70-pixel JNR gate lost 119 named frames on the longer run for only 1% throughput.
Cross-frame ReID batching saved only 2% of that stage and changed embeddings with batch shape;
post-NMS person filtering changed complete-pipeline throughput by only 0.009%. Neither is exposed.
For saved-video inference on Apple MPS, add `--detector-batch-size 4`. It batches only YOLO
inference; BoT-SORT consumes results sequentially, and a shot cut ends the batch before resetting
the tracker. It added 5.8%-6.3% end-to-end throughput with exact semantic output over 600 and
1,800 frames. Keep batch 1 on other hardware until profiled; `--preview` requires batch 1. See the
[detector batch report](../../reports/soccernet_full_v2/detector_batch_ablation.json).
On Apple MPS, add `--detector-cpu-nms` to retain only the box channels and selected person score,
transfer that reduced detector microbatch once, and run equivalent one-class Ultralytics NMS on
CPU. It added 5.1%-6.8% complete-pipeline throughput in the
matched B/16 and B/32 runs while preserving the complete prediction payload and byte-identical
annotated MP4; removing the unused logits added another 0.42%-0.65% in the paired follow-up. It
remains opt-in because another machine may have a different CPU/accelerator
balance; see the [CPU-NMS report](../../reports/soccernet_full_v2/detector_cpu_nms_ablation.json).
The same path automatically combines every detector microbatch's box coordinates and track IDs
into one MPS-to-CPU transfer. The isolated 120-frame conversion fell from 49.1 to 8.0 ms with
identical integer rows; its observed full-pipeline gain was below one percent, so there is no
separate flag.
When iterating on the same checkpoint and roster, add
`--roster-cache reports/demo_predictions/roster_features.pt`. The first run creates an atomic,
content-fingerprinted cache; later runs skip the fixed roster-photo model passes. On the ViT-B/16
MPS profile, median matcher startup fell from 1.13 to 0.32 seconds and a paired 600-frame full
command fell from 31.83 to 31.00 seconds, with bit-exact prototypes and identical semantic video
output. Any checkpoint, roster-photo, numerical-feature, device-type, or PyTorch-version change
invalidates the cache automatically. See the
[roster-cache report](../../reports/soccernet_full_v2/roster_cache_ablation.json).
Skipping one generic CLIP transformer block while retaining both soccer-finetuned blocks was also
rejected: validation Rank-1/mAP fell by 3.55/2.88 points for only about 4% ReID-stage speedup. See
the [block-pruning report](../../reports/soccernet_full_v2/clip_block_pruning_ablation.json).
Core ML fixed-batch export preserved test retrieval and reached 29.0 versus 17.9 crops/s on a dense
microbenchmark, but per-frame padding made the realistic 1,800-frame loop 7.3% slower and the full
command 7.8% slower. A ViT-B/16 batch-8 follow-up became faster only on the full 7,255-frame
recording and reduced complete-command time by just 1.63%, while requiring a 167 MiB external
package and changing reset-similarity diagnostics. It is not integrated into the demo. On macOS,
the optional `export_reid_coreml.py` utility and `coreml` dependency extra reproduce the package
for future runtime experiments; see the
[Core ML report](../../reports/soccernet_full_v2/reid_coreml_ablation.json).

On Apple MPS, `--reid-mps-fp16` enables FP16 autocast for roster and player-crop ReID encoding.
It retained cached-test Rank-1, Top-3, median rank, and assignment, while MRR decreased by 0.027
points. In paired 600-frame hard-vote and distributional-JNR runs on top of the three crop-saving
settings, every displayed-frame count remained identical and throughput improved by another
7.2%-7.8%. All four settings together measured 24.7%-25.0% faster than the unoptimized video runs.
The flag is MPS-only and remains opt-in because FP16 can alter close lower-rank comparisons. See
the [MPS FP16 report](../../reports/soccernet_full_v2/reid_mps_fp16_ablation.json).
With that flag on the tested MPS machine, `--reid-batch-size 32` replaces the default eight-crop
microbatch. A 128-crop benchmark was about 5.0% faster with numerically equivalent normalized
embeddings. Paired hard-vote and distributional video runs retained every displayed-frame count
and improved end-to-end throughput by another 2.6%-2.7%. All five accepted settings together
measured 28.1%-28.2% above the unoptimized runs. Batch 32 remains opt-in because peak memory and
the fastest size depend on the accelerator; see the
[ReID batch report](../../reports/soccernet_full_v2/reid_video_batch_ablation.json).
`torch.compile(dynamic=True)` was also tested on the same ReID path. It made the measured video
loop 1.0% faster, but compile startup increased complete-command time from 84.85 to 95.06 seconds,
so no compile flag is exposed.
FP16 was also tested for the external JNR model but is intentionally not exposed. Across the full
validation/test predictions it changed 70 top-number decisions and 15 default acceptance gates;
tracklet metrics and the 600-frame soft-JNR display happened to remain unchanged, but end-to-end
throughput improved by only 0.53%. JNR therefore stays FP32; see the
[JNR precision report](../../reports/soccernet_full_v2/jnr_mps_fp16_ablation.json).

The first sharp appearance change is quarantined: it does not update the identity embedding,
shirt-number votes, or team-color evidence. If the next sample returns to the old appearance, the
track continues unchanged; if the change repeats, the old evidence is reset and the confirming
sample starts the new identity. Prediction JSON records the number of quarantined observations.
This protects the downstream evidence from a one-frame blur or the first crop of a tracker ID
switch, but it does not repair the tracker's ID itself.
Prediction JSON also includes `appearance_reset_events`, with the shot, track ID, frame,
similarity, and active threshold for every reset, so candidate thresholds can be reviewed at the
actual trigger frames rather than inferred from aggregate counts.

With a manual two-team lineup, `--team-switch-reset` adds a separate streaming-only guard for
cross-team tracker switches. Once a track has a confirmed team, two strong sampled crops for the
opposing kit reset all accumulated identity, number, and team evidence before the new crop is
observed. On the 1,800-frame development clip the default score `0.15`, dominance ratio `1.5`, and
two-observation rule fired exactly twice. Manual review confirmed both were real ID switches: one
crossed from a City player to an Arsenal player, and one crossed from Haaland to a red/orange
sideline worker. A 600-frame integrated run fired only on the first event and retained 6.14 fps;
the affected track was already unnamed, so this is evidence of a precise safety trigger, not a
measured naming-accuracy gain. The thresholds were selected on the same clip and the option stays
off by default. Kit-switch checks run at the base `--sample-every` cadence independently of ReID
crop-quality and named-track cadence gates; a detected switch forces one fresh ReID observation.
This preserves the cross-team guard when aggressive ReID sampling is enabled. It currently rejects delayed or finalized labels because those modes need logical
track segmentation before a post-switch label can be backfilled safely. See the
[machine-readable guard report](../../reports/soccernet_full_v2/team_switch_guard_ablation.json).

Add `--unique-visible-names` to prevent two simultaneously visible tracks from displaying the same player name. If independently committed tracks claim one identity, the higher-similarity claim keeps the name and the others display `Unknown`. The prediction JSON records raw duplicate-name frames and the number of suppressed assignments. This is a display-time roster constraint, not evidence that the retained name is correct.

These gates are heuristics, not calibrated referee rejection or identity-switch detection. `--min-similarity` needs calibration with both roster and off-roster people. In a small two-player test, off-roster people sometimes scored higher than the correct player. Increasing `--imgsz` may help distant-player detection but also slows CPU inference.

If you have the match's shirt numbers, pass `--roster-numbers path/to/numbers.json --photo-weight 0.5` to use the v8 number adapter alongside the photos. The JSON must map each roster folder name to its number. Players on opposing teams may share a number. This trained number prior is not OCR; without `--ocr-numbers`, the video script does not explicitly read digits from a shirt. The fusion can still be wrong when a number is hidden or the crop is poor. Keep photo-only output for comparison.

For track-level matching, `--number-margin-weight-beta 10` gives more influence to crops whose learned shirt-number evidence is clear. The value 10 was selected on the frozen validation split: on the cached MPS evaluation it raised test tracklet Rank-1 from 59.56% to 61.20% and MRR from 72.08% to 73.49%. The player-cluster bootstrap interval still includes zero, so treat this as an experimental candidate and compare it on a newly labelled match. The option requires number fusion and defaults to `0` (ordinary mean aggregation).

For actual shirt-digit OCR, install `python -m pip install -e ".[video,ocr]"` and add `--roster-numbers path/to/numbers.json --ocr-numbers`. RapidOCR examines the upper body only on sampled, sufficiently large player crops. A number must be read at least twice before it narrows the candidate names; conflicting digits do not confirm a number. Add `--require-ocr-number` for a high-abstention variant that leaves players `Unknown` until a number is confirmed. With `--photo-weight 1.0`, this variant uses photo embeddings to choose between players who share that number, without the learned number prior. These are experimental settings, not validated accuracy improvements. Small or blurred shirts often yield no OCR result, and a repeated wrong read can still cause a wrong name.

For a soccer-trained number reader instead of general OCR, install `python -m pip install -e ".[video,jnr]"`, clone the [uncertainty-JNR source](https://github.com/lukaszgrad/uncertainty-jnr) into `weights/uncertainty_jnr_source`, and download its [ViT-S checkpoint](https://drive.google.com/file/d/1oc8VdEHHxXQfhNZTvbHbm6gfLRkwGl2o/view) to `weights/uncertainty_jnr_small.pt`. Add `--ocr-numbers --number-reader jnr --roster-numbers path/to/numbers.json` to the video command; `--require-ocr-number` remains optional. This adapter loads the author's state dict with `weights_only=True`, detects either official ViT-S/16 or ViT-B/8 architecture, and checks every parameter. ViT-B was tested but tied the final cached metrics while running 10.94x slower, so ViT-S remains the recommended checkpoint. The default score and uncertainty gates are exploratory and need validation on a separate labelled match. The external source and checkpoint stay outside Git; check their CC-BY-SA-4.0 licence before redistribution.

For live/video inference, `--stop-number-reader-after-confirmation` skips later JNR calls once a
tracker ID has a confirmed shirt number. On paired 600-frame hard-vote and distributional-JNR
runs, it preserved the complete final track payload while avoiding 25.2%-26.9% of JNR crop
evaluations; end-to-end throughput improved by 1.1%-1.4% in single MPS runs. This is opt-in because
it freezes the first confirmation: leave it off if later evidence should be able to correct a
number or tracker IDs switch frequently. See the
[video early-stop report](../../reports/soccernet_full_v2/jnr_video_early_stop_ablation.json).

On a manually reviewed subset of ten clear tracks from the shared Arsenal-City recording, the
precision-oriented JNR configuration with `--require-ocr-number` reduced wrong player-name frames
from 44.22% to 0.00%, kept 72.88% correct, and left both reviewed off-roster tracks unnamed. It ran
about 5% slower than photo-only inference. This is encouraging but not a full-match estimate: the
subset intentionally excludes unreadable and mixed tracks. See the
[video cue ablation](../../reports/soccernet_full_v2/video_cue_ablation.md) for the labels,
coverage, competing cue results, and exact command.

For saved-video, accuracy-oriented inference on that recording, add
`--jnr-soft-confirm-margin 0.95` to accumulate the full uncertainty-weighted JNR distribution
rather than relying only on accepted digit votes. `--label-delay-frames 30` can use about one
second of later evidence when drawing buffered frames. For a fully offline two-pass export, use
`--finalize-track-labels --unique-visible-names`: the first pass saves track boxes and final
decisions, and the second rereads the source video to backfill the final name over each track.
Deferred modes are disabled with `--preview`; `--finalize-track-labels` and
`--label-delay-frames` are mutually exclusive. A tracker ID switch or wrong final name is also
backfilled, so review tracking quality on a separate video before treating this as an accuracy
improvement.

For a match with one team in red and the other in sky blue, `--lineup path/to/lineup.json` adds a shirt-color check before naming a track. The file maps roster names to their teams and gives each team a `kit_color` of `red` or `sky_blue`; see [the generic example](DEMO_EXAMPLE.md). A track normally needs repeated clear color observations, while one crop can establish the team when at least 40% of the sampled shirt region strongly matches one configured color. Only players on that team remain candidates. When team and confirmed number leave exactly one player, two appearance observations are accepted instead of the default three. Referees, goalkeepers in other colors, and ambiguous crops stay `Unknown`. This check is optional, match-specific, and does not solve mistakes between teammates.

For offline saved video, `--adapt-video-prototypes` can be added to `--lineup` and `--finalize-track-labels`. It learns match-domain appearance prototypes only from tracks already verified by both number and team, and only applies anchors from other detected shots, then makes a conservative second identity decision for stable unnamed tracks. Adapted tracks may not overlap a confirmed or stronger adapted claim for the same identity. The default 0.85 similarity and 0.02 margin thresholds improved the included development clip but were selected on that clip; validate them on another match before treating them as general. This option is unavailable with `--auto-team` or live preview.

`--adapt-long-photo-tracks` is a separate offline fallback for a long stable track that never exposes a readable number. It requires at least 20 appearance observations and 10 consistent manual-team observations, then accepts the global photo-prototype winner only if that winner belongs to the observed team, reaches 0.55 similarity and a 0.005 top-two margin, and does not overlap another claim for the identity. It recovered the long goalkeeper track in the included development clip without adding a model pass, but its thresholds were selected on that clip. The option is disabled by default, requires `--lineup` and `--finalize-track-labels`, and should be validated on another match.

`--adapt-goalkeeper-kits` can then link short goalkeeper fragments in other shots to that accepted long-track anchor. It requires at least three coarse shirt-hue observations, 0.8 kit similarity, and a global photo winner whose roster number is 1; a known team may not conflict with the anchor, and overlapping identity claims are rejected. On the included development clip it recovered two additional Raya fragments without another model pass. This option requires `--adapt-long-photo-tracks`, is disabled by default, and is a match-specific development heuristic until it is validated on another match.

For clear close-ups, `--adapt-face-cues` adds a final team-restricted YuNet/SFace check. Download the official [dynamic YuNet detector](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and [SFace recognizer](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), then pass them with `--face-detector-model` and `--face-recognizer-model`. The default gate accepts only a face detection of at least 0.85, roster-face cosine similarity of at least 0.35, a 0.10 top-two margin, and no overlapping claim for that identity. It runs only on otherwise unnamed tracks with an established manual-lineup team. The development clip recovered one Bruno Guimaraes fragment at 7.10 fps, but the thresholds were selected on that clip, the models add separate biometric inference, and the option remains disabled by default.

`--adapt-number-anchors` is a no-extra-forward-pass fallback using the checkpoint's trained CLIP number-text adapter. It requires two supporting observations (score 0.15, margin 0.06), at least one stronger observation (score 0.18, margin 0.10), a team-unique number, and an independent OCR+team confirmation of that same number elsewhere in the video. The development clip recovered one Noni Madueke fragment at 7.06 fps. Without the independent same-team anchor, number 17 became a false-positive hub, so that condition must not be removed. This option requires finalized labels, manual lineup colors, and OCR numbers, remains disabled by default, and needs validation on another match.

`--adapt-face-aliases` is a display-only fallback for an overlapping duplicate detection. It requires `--adapt-face-cues` and `--adapt-video-prototypes`; the face and video-prototype candidates must independently select the same team-consistent player, and at least 80% of the fragment's time span must overlap an already named track for that identity in the same shot. The alias appears only while the primary track is absent, so it cannot create a simultaneous second label. On the development clip it filled three missed Haaland frames, moving correct reviewed coverage from 97.06% to 97.11% without a wrong, off-roster, or duplicate-name frame. Its face thresholds and containment rule were selected on this clip, the gain is small, and the option remains disabled by default pending evaluation on another match.

`--auto-team` ignores `kit_color` and learns shirt colors from tracks with confirmed numbers unique to one team. Pass `--lineup`, `--roster-numbers`, and `--ocr-numbers` together. Until it has a color example for both teams, the color check leaves tracks `Unknown`. Incorrect number reads or different goalkeeper kits can still cause mistakes. This option has not been validated as a referee detector or an identity-accuracy improvement.

For highlights, the script checks for abrupt shot changes. When it finds one, it resets ByteTrack and clears the names attached to old track IDs. It does not link a player's identity across different shots. It prints the detected cut frames at the end. This is a visual-difference heuristic, so a cut between similar-looking pitch views may be missed and a large lighting change may be mistaken for a cut. Use `--cut-threshold` to tune it (lower catches more changes) or `--no-cut-detection` to disable it. Check the output around each cut before showing a full highlights package.
On a checked high-resolution source, `--fast-cut-detection` uses a linear 96x54 preview instead of
area averaging. It preserved the shared recording's cut frames and complete output while adding
11.9%-19.2% throughput, but interpolation can change scores on another source. Use the same flag
for `review_tracks.py` and `demo_video.py`, and compare their printed cut frames before relying on
it. See the [fast-cut report](../../reports/soccernet_full_v2/fast_cut_detection_ablation.json).

The detector finds people, not roster members. The matcher only chooses among the supplied photos, and tracking IDs can still change after occlusion. OCR is optional and cannot recover digits that are not visible. The output is an offline MP4; measure its printed processing fps before describing it as live.

Keep the default `--appearance-threshold 0.35`. A stricter value of `0.65` looked useful on the
included 1,800-frame development clip: it preserved all frozen scored frames while revoking 37
visibly wrong Gvardiol frames from an unscored cross-team ID switch. On a separate 919-frame
football video, however, both resets at `0.65` were manually confirmed as false positives caused
by ordinary view and scale changes, and retained named track-frames fell from 3,806 to 3,334.
The outside video used an unrelated roster, so this comparison tests continuity rather than name
accuracy. Treat a higher threshold as a clip-specific diagnostic experiment, not a recommended
accuracy setting; review every recorded reset event before using its output.

## Check names on an outside video

Use `review_tracks.py` to export tracked crops and their surrounding frames for labelling:

```powershell
python -m experiments.soccernet_full_v2.review_tracks --video path/to/clip.mp4 --detector yolo11n.pt --output reports/demo_predictions/review --max-frames 360
```

Pass the same `--tracker` to review and inference when comparing alternatives such as
`bytetrack.yaml` and `botsort.yaml`. The review metadata fingerprints the tracker, detector,
confidence, image size, shot-cut settings, and any nondefault detector batch size, and the
evaluator rejects a mismatched run. On Apple MPS, `review_tracks.py` also accepts
`--detector-batch-size 4`: a paired 600-frame export was 6.0% faster while preserving every
shot, track ID, boundary, and frame count. Use the same nondefault batch size for review and
inference. Batch 1 remains the portable default.

BoT-SORT is the default because a local 1,800-frame broadcast-footage comparison retained
slightly more player detections while reducing raw tracks from 245 to 224 and exported tracks
from 174 to 164. Its mean per-track continuity increased from 0.948 to 0.953, and manual review
found a ByteTrack trajectory that crossed from a player to a coach. This is a fragmentation and
spot-check result, not a labelled tracking-accuracy benchmark. BoT-SORT was about 29% slower in
the 600-frame timing run because it uses camera-motion compensation. Use
`--tracker bytetrack.yaml` when throughput matters more than the observed continuity gain.

For accuracy-oriented runs, prefer `yolo11s.pt` at the default `--imgsz 640` when the extra model
size is acceptable. On the same local 1,800-frame clip and BoT-SORT settings, replacing YOLO11n
with YOLO11s increased detected person-frames from 19,208 to 20,720, reduced exported tracklets
from 164 to 149, and increased mean tracklet length from 117.1 to 139.1 frames. Despite producing
fewer saved sample crops, YOLO11s also increased JNR-accepted crops from 27 to 35 and confirmed
number tracklets from 11 to 15. A repeated 600-frame MPS timing was 26.1 seconds versus 24.6 for
YOLO11n. Raising YOLO11s to `--imgsz 960` added only 2.7% person-frames, increased raw tracklets
from 58 to 63, and took 31.0 seconds, so it is not the recommended default. These are unlabelled
coverage, fragmentation, and crop-readability proxies from one video, not detector recall or IDF1;
see `reports/soccernet_full_v2/detector_ablation.json` for the recorded comparison.

YOLO11m at 640 was also rejected in the same controlled 600-frame run. It produced nearly the
same person-frame coverage as YOLO11s (9,966 versus 10,016) and fewer, apparently longer tracks,
but took 34.3 seconds and manual review found two cross-team ID switches in those merged tracks.
The higher mean continuity and sample similarity therefore did not establish better tracking;
retain YOLO11s-640 unless a labelled HOTA/IDF1 evaluation on a new match supports a larger model.

YOLO12s and YOLO26s were also tested with the same current Ultralytics environment. YOLO12s at
confidence `0.10` looked cleaner over the 600-frame calibration segment, but after freezing that
threshold its 1,800-frame run retained 19,953 rather than 20,720 person-frames, confirmed 11 rather
than 15 JNR tracklets, and had 24 rather than 18 tracklets with minimum sampled-crop similarity
below 0.7. YOLO26s retained similar short-run coverage but manual review found at least three
cross-team identity switches. Neither replaces YOLO11s; the full matched proxy table is in
`reports/soccernet_full_v2/detector_ablation.json`.

The contact sheets show up to three crops per track and a frame with its box. Fill `true_name_or_unknown` in `labels.csv` only when the identity is clear; use `Unknown` for referees and other people outside the roster. Leave uncertain tracks blank. These labels are for development and evaluation, not inputs to the video demo. Keep later shots separate when choosing thresholds so the same clip is not both tuned and reported as a test result.

To compare photo-only retrieval with the known-number variant on confirmed tracks, run:

```powershell
python -m experiments.soccernet_full_v2.evaluate_review --review-csv path/to/review/labels.csv --roster path/to/roster --roster-numbers path/to/numbers.json --output path/to/review/rankings.json --device cpu
```

The output lists each track's top three names, score margin, and crop-level winners. Blank labels are skipped. A `seed_labels.csv` can supply separately reviewed labels. This command evaluates selected crops; use the full-track procedure below to check the names shown in video.

Add `--ocr-numbers` to record digits read from the saved crops. This does not change the retrieval rankings. Report missed reads as well as correct ones, especially for small players.

Add `--number-reader jnr` to compare the soccer-trained reader on those same crops. Select its score gates on separate validation data.

## Full-track video evaluation

Use a new video that was not used to tune model or rejection settings. First export **all** detected tracks, with no size cutoff, and label them without looking at predictions:

```powershell
python -m experiments.soccernet_full_v2.review_tracks --video path/to/new_clip.mp4 --detector yolo11n.pt --device cuda:0 --max-frames 0 --max-tracks 0 --sample-every 1 --min-crop-side 1 --output reports/demo_predictions/new_review
```

Fill every `true_name_or_unknown` cell in `new_review/labels.csv`: use the exact roster-folder name for an identifiable player, `Unknown` for a referee or other person outside the roster, `Mixed` if the tracker ID crosses people, or `Unclear` when the images do not establish an identity. Do not use `Unknown` for an unreadable roster player. Report how many tracks are `Mixed` or `Unclear`; a large excluded fraction makes the score less representative. Keep the reviewed video and its reference photos separate.

Run `demo_video.py` on the same input with the same detector, tracker, confidence, image size,
detector batch size, and cut settings as `review_tracks.py`; add
`--predictions reports/demo_predictions/new_predictions.json` and a fresh `--output` MP4 path.
Then score the labels:

```powershell
python -m experiments.soccernet_full_v2.evaluate_video --labels reports/demo_predictions/new_review/labels.csv --predictions reports/demo_predictions/new_predictions.json --roster path/to/roster --output reports/demo_predictions/new_metrics.json
```

The evaluator requires matching video hashes, frame ranges, track IDs and boundaries. It refuses incomplete or capped reviews. It reports correct, unnamed and wrong names for known-player tracks; false names for off-roster people; frame-weighted rates; name switches; and processing fps. These are **detected-track** metrics, not player-detection recall. One ID that crosses players is reported as `Mixed` instead of being counted as a correct identity track.

Benchmark a longer video before making real-time speed claims; short-run timings vary with startup and machine load.
