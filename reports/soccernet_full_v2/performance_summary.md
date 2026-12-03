# Video pipeline performance summary

This page separates runtime improvements from recognition-accuracy experiments.  Percentages below
come from paired runs in the linked reports; they are **not additive**, because later experiments
already include several earlier settings.

## Consolidated measured result

A fresh same-run comparison now enables compatible performance and finalized-video accuracy
changes together in one balanced ViT-L/14 profile. On the shared 1,800-frame Arsenal--Manchester
City recording, the ordinary-GMC streaming baseline processed **8.32 fps**, while the selected
two-pass profile processed **10.28 fps**. This is **1.24x throughput**, a **23.6% throughput
increase**, and **19.1% less processing time**. Both runs used the same asynchronous x264 encoding
path, and the selected timing includes finalized-track adaptation and the second render pass.

On the frozen 34-track reviewed subset, the same combined configuration raised correct
known-player frame coverage from **48.32% to 96.95%** (**+48.62 percentage points**) with zero
wrong-player frames, zero false-named off-roster frames, and zero displayed duplicate-name frames.
See
[`combined_profile_benchmark.json`](combined_profile_benchmark.json) for the exact configuration,
label-transfer protocol, and scope limitations.

## Historical component and operating-point results

On the shared Arsenal--Manchester City recording, the current Apple-MPS fast profile processes
**26.02 fps**, compared with **10.08 fps** for the original ViT-L/14 profile with default
BoT-SORT.  This is a **2.58x throughput increase** and a **61.3% wall-time reduction**.  The fast
profile uses ViT-B/16 ReID, MPS FP16, ReID batch 32, adaptive crop sampling, the 60/80-pixel crop
gates, post-confirmation JNR stopping, BoT-SORT without GMC, detector batch 4, a roster cache, and
asynchronous FFmpeg output.

With the new opt-in paired pending-number cadence, the matched 1,800-frame run reached **27.84
fps** instead of **25.93 fps** for the otherwise identical current profile.  Relative to the
original 10.08-fps result, this is about **2.76x** throughput.  Keep 26.02 fps / 2.58x as the
broader fast-profile headline until the new cadence is reviewed on additional matches.

An additional aggressive ViT-B/32 checkpoint reached **29.89 fps** on the same 1,800-frame setup,
about **2.96x** the original throughput.  It retains every B/16 identity label but loses seven
verified Enzo display frames and has lower independent retrieval accuracy, so it is a separate
speed/accuracy option rather than part of the recommended fast-profile headline.

Adding CPU NMS to that aggressive profile reached **31.89 fps**, about **3.16x** the original
throughput.  The 600/1,800-frame prediction payloads and annotated videos were exact matches to
the corresponding MPS-NMS runs.

After checking that both interpolation modes found the same shot cuts, the opt-in fast cut preview
raised the recommended ViT-B/16 600-frame run from **25.97 to 29.70 fps** and the aggressive
ViT-B/32 1,800-frame run from **31.86 to 35.65 fps**. The latter is about **3.54x** the original
10.08-fps pipeline. Prediction payloads and MP4 files were exact matches, but cut boundaries must
be checked again for each new video source.

This is a development-video result, not a hardware-independent benchmark.  The no-GMC tracker is
appropriate only for relatively continuous broadcast shots; retain ordinary BoT-SORT for strong
pans, zooms, or camera shake.

## Accepted runtime improvements

| Change | Matched observed effect | Output check | Scope / caveat |
|---|---:|---|---|
| Stop JNR after number confirmation | 25--27% fewer JNR crops; 1.1--1.4% faster | Exact final track payload | Freezes the first confirmed number |
| Sample named tracks every 20 frames | 11.9--12.9% fewer ReID crops; 8.5--9.6% faster | Same displayed-frame counts | Conservative recommendation |
| Sample named tracks every 30 frames | Another 4.2--4.3% fewer ReID crops; 2.4--2.5% faster | Same displayed-frame counts | Checks tracker switches less often |
| Skip crops below 60 px | 7--8% fewer model crops; about 5.1% faster | Same displayed-frame counts | Resolution-dependent |
| Require 80 px after confirmation | Another 2.2--2.8% fewer ReID crops; 1.3--1.6% faster | Identical displayed output | Resolution-dependent |
| ReID MPS FP16 | 7.2--7.8% faster | Cached retrieval metrics retained; same video displays | Apple MPS only |
| ReID batch size 32 | 2.6--2.7% faster | Same displayed-frame counts | Memory/hardware-dependent |
| FFmpeg x264 writer | 8.5--8.7% faster | Same semantic payload and 600 frames | Requires FFmpeg/libx264 |
| Asynchronous FFmpeg writer | 9.46% over synchronous FFmpeg on 1,800 frames | Identical prediction payload and MP4 hash | Uses a bounded two-frame queue |
| Disable BoT-SORT GMC | 12.5% faster at 600 frames; 16.9% at 1,800 | No reviewed wrong-name regression | Continuous shots only |
| Detector batch size 4 | 5.8--6.3% faster end to end | Exact semantic track output | Preview stays at batch 1 |
| CPU NMS on Apple MPS | 5.1--6.8% faster end to end | Exact prediction payload and byte-identical MP4 | Hardware-dependent opt-in |
| Remove unused logits before CPU NMS | Another 0.42--0.65% faster end to end | Exact track payload and byte-identical MP4 | Automatic within CPU NMS |
| Linear shot-cut previews | 14.4% faster for B/16 at 600 frames; 11.9% for B/32 at 1,800 | Exact payload and MP4 on the shared recording | Opt-in; verify cuts per source |
| Combine detector result transfers | 0.62% observed end-to-end gain | Exact semantic payload and MP4 hash | Small single-run gain |
| Fingerprinted roster cache | Removes fixed-roster startup encoding | Exact semantic payload | Does not change timed loop fps |
| Paired pending-number ReID cadence | 21.8--25.4% fewer ReID crops; 7.4--10.1% faster | Exact track payload and byte-identical MP4 | Opt-in; JNR remains full cadence |

Primary evidence:

- `jnr_video_early_stop_ablation.json`
- `reid_video_adaptive_sampling_ablation.json`
- `video_crop_gate_ablation.json`
- `reid_mps_fp16_ablation.json`
- `reid_video_batch_ablation.json`
- `video_writer_ablation.json`
- `botsort_gmc_ablation.json`
- `detector_batch_ablation.json`
- `detector_cpu_nms_ablation.json`
- `roster_cache_ablation.json`
- `pending_number_reid_cadence_ablation.json`

## Accuracy results (not runtime improvements)

The ViT-L/14 + ViT-B/16 score ensemble improved frozen image-retrieval test Rank-1 from **7.87%**
to **8.77%** and mAP from **8.99%** to **9.98%**.  It is not enabled in the complete pipeline:
joint validation with tracklet pooling and assignment selected a zero ViT-B/16 ensemble weight.
It is therefore an offline retrieval candidate, not an end-to-end accuracy claim.

Disabling GMC also increased correct named-player coverage on the frozen reviewed subset from
**48.32%** to **55.18%**, with no reviewed wrong or off-roster names.  One goalkeeper track
fragmented, and the result covers only one match, so it is a conditional tracking result rather
than a general accuracy improvement.

## Rejected performance changes

- Uniform 15-frame sampling lost 5.12 points of reviewed correct-frame coverage.
- Dynamic `torch.compile` made the complete 600-frame command about 12% slower after startup.
- YOLO input size 608 changed common-track displays for only 0.37% throughput gain.
- Detector MPS FP16 gained only 1.06% and changed detections.
- Core ML ReID was slower for the video-sized dynamic batches.
- The official ViT-B/8 JNR tied final metrics but ran about 10.9x slower than ViT-S/16.
- OC-SORT, Deep OC-SORT, FastTrack, and TrackTrack did not beat the selected BoT-SORT screen.
- Relaxing BoT-SORT association thresholds reduced fragmentation counts but introduced confirmed
  cross-player associations.
- Rechecking detector batch 8 after reducing ReID work produced the same MP4 but ran about 3.0%
  slower than batch 4; batch 4 remains selected.
- Rechecking detector batches 2/4/8 after moving NMS to CPU again selected batch 4: the matched
  120-frame medians were 2.180/2.128/2.153 seconds, with every box and track ID identical.
- Combining four JNR result transfers into one retained exact predictions and improved the isolated
  128-crop stage by 0.76%, but changed complete-pipeline throughput by only about 0.2% median.
- Restoring multiple OpenCV workers improved the isolated detector/tracker screen by about 2% with
  identical rows, but the 1,800-frame pipeline fell from 31.66 to 31.47 fps because that CPU work
  also competes with asynchronous FFmpeg and accelerator-driver work.
- Coarsening repeated failed JNR reads looked safe over 600 frames, but the frozen 1,800-frame run
  lost two number confirmations and two named tracks for only 1.5% throughput. It was removed.
- Compiling YOLO on MPS added startup cost, produced no warmed 120-frame gain, and changed integer
  boxes. A channels-last detector run produced no detections, so neither path is retained.

## Performance handoff

The pending-number cadence now separates number-reader work from repeated ReID and passes the
matched 600/1,800-frame output screen. With the aggressive ViT-B/32 profile and CPU NMS, the latest
600-frame profile attributes about 7.01 seconds to detector tracking, 3.39 seconds to JNR, 2.96
seconds to ReID, and 1.10 seconds to video decode. Detector tracking remains the primary target.
JNR is second, but the long-run cadence rejection shows that skipping apparently weak reads can
remove later confirmations; further work should accelerate identical JNR observations rather than
drop them. See `post_cpu_nms_profile.json`. The fast cut preview removes the largest remaining
non-model CPU hotspot on the shared 4K source; subsequent work is shifting to recognition and
end-to-end accuracy rather than further throughput tuning.
