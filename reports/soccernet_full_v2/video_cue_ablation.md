# Video cue ablation on clear tracks

This is a small end-to-end check on the first 600 frames of
`demo_inputs/arsenal_city/clip_full_recording.mp4`. The detector was YOLO11s at 640 pixels and
the tracker was BoT-SORT. Ten tracks were retained only when the contact sheets made the shirt
number or off-roster role unambiguous: eight roster-player tracks (2,931 track-frames) and two
referee/staff tracks (675 track-frames). Ambiguous and visibly mixed tracks were excluded before
looking at the predictions.

| Cue configuration | Player correct | Player wrong | Player `Unknown` | Off-roster false named | Processing fps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Photo-only baseline | 17.84% | 44.22% | 37.94% | 84.44% | 6.13 |
| Unique visible names | 17.84% | 44.22% | 37.94% | 3.70% | 6.13 |
| Manual team color | 22.62% | 59.23% | 18.15% | 0.00% | 6.13 |
| JNR number gate | 73.90% | 10.92% | 15.18% | 84.44% | 5.84 |
| JNR + require confirmed number | 72.88% | **0.00%** | 27.12% | **0.00%** | 5.84 |

The high-abstention JNR setting is the strongest precision-oriented option in this check. It
reduced wrong player-name frames from 44.22% to 0.00%, while keeping 72.88% of player frames
correct, and left both off-roster tracks unnamed. Seven of eight player tracks had the correct
majority name and one was mostly `Unknown`. It read a number on 183 sampled
crops and confirmed 13 of the 58 detected tracks.

The result is not a full-match accuracy estimate. The labelled subset is deliberately small and
easy enough to read manually; it does not measure detector recall, ambiguous distant players, or
identity switches. Team color and unique-name constraints help reject off-roster people, but the
table shows that neither fixes within-team identity errors. Do not present either one alone as an
accuracy improvement.

## Rejected coverage follow-ups

All follow-ups kept `--require-ocr-number` and were scored on the same frozen clear-track subset.

| Follow-up | Player correct | Player wrong | Player `Unknown` | Processing fps | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Three agreeing number reads | 65.71% | 0.00% | 34.29% | 5.85 | Reject: loses coverage |
| Two reads spanning at least 20 frames | 66.05% | 0.00% | 33.95% | 5.85 | Reject: loses coverage |
| Sample every 5 rather than 10 frames | 75.09% | 0.00% | 24.91% | 3.39 | Reject: 42% slower for +2.21 points |
| Two rather than three ReID observations | 73.56% | 0.00% | 26.44% | 5.83 | Reject: marginal and shared-number cases untested |
| One JNR read at score 0.995 | 72.88% | 0.00% | 27.12% | 5.85 | Reject: no output changed |
| One JNR read at score 0.97 | 74.92% | 0.00% | 25.08% | 5.85 | Reject: unsafe without batch capacity |
| JNR plus manual team color | 72.88% | 0.00% | 27.12% | 5.85 | Reject: no verified improvement |
| JNR plus learned team color | 69.12% | 0.00% | 30.88% | 5.83 | Reject: loses coverage |

The 0.97 single-read gate looked clean on these ten tracks, but the full cached evaluation without
roster-capacity resolution measured only 98.95% confirmed-number precision on validation and
99.32% on test. The batch assignment pipeline can resolve those conflicts globally; the streaming
video path cannot. The safer 0.995 gate retained 100% cached confirmed precision but changed no
frame in this clip. The ordinary two-read rule therefore remains the selected video setting.

Manual team color left every scored track unchanged. It named one additional unscored City track,
but that crop was too blurred to establish whether the name was correct, so it is not counted as a
gain. The learned-color variant delayed two already-correct identities and reduced verified
coverage. Neither team-color mode is part of the selected video configuration.

The selected command was:

```bash
python -m experiments.soccernet_full_v2.demo_video \
  --video demo_inputs/arsenal_city/clip_full_recording.mp4 \
  --roster demo_inputs/arsenal_city/roster_starters \
  --detector yolo11s.pt --checkpoint runs/soccernet_full_v8/best.pt \
  --device mps --max-frames 600 \
  --roster-numbers demo_inputs/arsenal_city/roster_numbers.json \
  --ocr-numbers --number-reader jnr --require-ocr-number \
  --output /tmp/jnr_required_smoke.mp4 \
  --predictions /tmp/jnr_required_smoke.json
```

The clear-track truth used for the aggregate was:

| Shot | Track | Truth | Role |
| ---: | ---: | --- | --- |
| 1 | 1 | Elliot Anderson | player 5 |
| 1 | 2 | Josko Gvardiol | player 24 |
| 1 | 4 | Noni Madueke | player 20 |
| 1 | 5 | Jeremy Doku | player 11 |
| 1 | 7 | Unknown | referee |
| 1 | 36 | Unknown | sideline staff |
| 1 | 84 | Martin Odegaard | player 8 |
| 1 | 121 | Josko Gvardiol | player 24 |
| 1 | 146 | Jurrien Timber | player 12 |
| 1 | 148 | Ezri Konsa | player 15 |

## Extended two-shot check

The selected setting and photo-only baseline were also run over 1,800 frames, covering two shot
segments. Contact sheets supplied 22 clear roster tracks (6,059 track-frames) and 12 clear
off-roster tracks (2,717 track-frames). The full reviewed subset, including exact track boundaries,
is in [`video_cue_ablation_1800_labels.csv`](video_cue_ablation_1800_labels.csv). Prediction and
review boundaries matched for all 34 scored tracks.

| Configuration | Player correct | Player wrong | Player `Unknown` | Off-roster false named | Duplicate-name frames | Processing fps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo-only baseline | 20.09% | 36.36% | 43.56% | 54.40% | 1,152 | 7.72 |
| JNR + require confirmed number | **52.47%** | **0.00%** | 47.53% | **0.00%** | **0** | 7.40 |
| JNR + conservative distributional confirmation | **55.98%** | **0.00%** | 44.02% | **0.00%** | **0** | 7.41 |
| Distributional JNR + 30-frame delayed labels | **61.10%** | **0.00%** | 38.90% | **0.00%** | **0** | 7.38 |
| Distributional JNR + 60-frame delay + unique visible names | **64.27%** | **0.00%** | 35.73% | **0.00%** | **0** | 7.35 |
| Distributional JNR + finalized tracks + unique visible names | **79.29%** | **0.00%** | 20.71% | **0.00%** | **0** | 7.33 |
| Finalized tracks + manual lineup colors + unique-candidate two-view gate | **79.63%** | **0.00%** | 20.37% | **0.00%** | **0** | 7.41 |
| Above + non-overlapping in-video prototype adaptation | **83.15%** | **0.00%** | 16.85% | **0.00%** | **0** | 7.40 |
| Above + long-track photo/team agreement fallback | **92.49%** | **0.00%** | 7.51% | **0.00%** | **0** | 7.40 |
| Above + cross-shot goalkeeper-kit linkage | **94.39%** | **0.00%** | 5.61% | **0.00%** | **0** | 7.39 |
| Above + strict close-up face cue | **95.20%** | **0.00%** | 4.80% | **0.00%** | **0** | 7.10 |
| Above + independently anchored number-text cue | **97.06%** | **0.00%** | 2.94% | **0.00%** | **0** | 7.06 |
| Above + corroborated overlap-only face alias | **97.11%** | **0.00%** | 2.89% | **0.00%** | **0** | 7.18 |

At track level, photo-only inference had 3 correct, 8 wrong, and 11 unnamed roster tracks. The JNR
setting had 9 correct, 0 wrong, and 13 unnamed. All 12 off-roster tracks remained unnamed under
JNR, compared with 5 false-named off-roster tracks for photo-only inference. The approximately
4.1% throughput cost is small relative to the precision gain, but the second shot also makes the
coverage limit clear: frontal celebrations and short fragments often do not expose a readable
back number, so the precision-oriented setting abstains.

The distributional variant replaces the fallback's discrete accepted-read vote with accumulated
uncertainty-weighted probabilities over the roster numbers. A 0.95 top-versus-runner-up evidence
margin confirmed four reviewed tracks earlier, newly confirmed Haaland, and recovered 213 correct
player frames without a new error, off-roster name, duplicate visible name, or within-track name
switch. A looser 0.8 margin produced the same aggregate gain on the frozen labelled subset, but
briefly called Arsenal
23 Mikel Merino number 20 and created 40 duplicate-name frames on an unscored track. It was
rejected. The 0.95 threshold is therefore the selected setting, but it was chosen after inspecting
this video and should be validated on a separate match before being presented as a general
threshold.

The selected extended command adds:

```bash
--jnr-soft-confirm-margin 0.95 --label-delay-frames 30
```

The delay is an offline rendering option rather than a model improvement. It buffers about one
second of this 30 fps video and uses later confirmed track evidence when drawing those buffered
frames. On the frozen subset it recovered 310 early-track frames without changing any inference,
adding a wrong or off-roster name, or dropping an output frame. Delayed labels are intentionally
disabled for live preview, and the delay cannot exceed the track-state TTL.

A two-second, 60-frame delay recovered another 192 correct reviewed frames, reaching 64.27%, but
made two fragmented Gvardiol tracks claim the same identity in 18 buffered frames. Combining the
longer delay with `--unique-visible-names` suppressed all 18 weaker duplicate claims and did not
suppress a correct frame in the frozen reviewed subset. The 30-frame setting remains the simpler
balanced option; the higher-coverage offline command uses:

```bash
--jnr-soft-confirm-margin 0.95 --label-delay-frames 60 --unique-visible-names
```

For saved-video inference, a two-pass renderer can wait for each track's final identity decision
and then redraw the original video from frame zero. `--finalize-track-labels` stores only boxes and
track IDs during inference, rereads the source video, and recovered all 1,412 early `Unknown`
frames from the 11 reviewed tracks that were ultimately named correctly. Correct coverage reached
79.29%; all 1,800 output frames were retained, processing remained 7.33 fps, and the same 18 raw
duplicate claims were suppressed by `--unique-visible-names`. The accuracy-oriented offline flags
are:

```bash
--jnr-soft-confirm-margin 0.95 --finalize-track-labels --unique-visible-names
```

This is temporal backfilling, not a stronger identity model. A final wrong identity or tracker ID
switch would be propagated backward through that track, so the two-pass option is inappropriate
for live preview and should only be reported together with tracking-quality review.

A follow-up shifted the JNR torso crop from the upper-body interval 1/6–2/3 to 20%–70% of the
person box. It appeared better on the sparse contact-sheet samples, but the complete 1,800-frame
run reduced OCR-confirmed tracks from 31 to 25 and verified correct-player coverage from 52.47% to
48.16%. The original crop is retained; the contact-sheet result was not representative enough for
preprocessing selection.

A two-crop variant accepted a frame only when the original and shifted views did not conflict. It
left every scored frame unchanged, altered only three unreviewed tracks, and reduced throughput
from 7.40 to 7.11 fps. It was rejected because the extra JNR forward pass had no verified benefit.

CLAHE luminance enhancement before the original JNR crop looked promising in a cached-crop
screen, but the complete 1,800-frame run reduced verified correct-player coverage from 55.98% to
55.65%. It recovered 40 more Haaland frames but lost 60 frames across Elliot Anderson, Jeremy
Doku, Mikel Merino, Josko Gvardiol, and Jurrien Timber. It introduced no wrong or off-roster names,
but was rejected because the net effect was negative.

The validation-selected global/local ReID fusion (60% full-person and 40% upper-body features)
was also combined with conservative distributional JNR confirmation on the first 600 frames. It
left every track's displayed-label counts unchanged while reducing throughput from 5.85 to 3.47
fps. The second ReID forward pass is not worthwhile after the roster has already been constrained
by a confirmed shirt number.

Decoupling JNR from ReID sampling was tested by reading an extra crop every five frames only for
tracks without a confirmed number, while keeping CLIP ReID at every ten frames. It cost just 3%
throughput (5.85 to 5.66 fps), but two correlated extra reads misread Arsenal 23 as 20 and named
Mikel Merino as Noni Madueke for 50 frames before later evidence corrected the number. Restricting
the extra frames to JNR's hard acceptance gate did not prevent the error. Denser temporal samples
are not independent votes and this optimization was rejected.

Tracker replacements were tested with the same detector, photo-only prototypes, and JNR
setting. ByteTrack ran at 6.20 rather than 5.85 fps over 600 frames, but one long track switched
from Elliot Anderson to Noni Madueke and produced 70 duplicate-name frames. BoT-SORT with native
YOLO appearance ReID
recovered 65 additional Bruno Guimaraes frames across an occlusion in the short run, but the full
1,800-frame run increased raw tracks from 191 to 228 and introduced 57 duplicate-name frames;
throughput also fell from 7.41 to 6.79 fps. Both variants were rejected in favor of default
BoT-SORT, which had no name switch or duplicate-name frame on the reviewed run.

OC-SORT avoided switches and duplicate names in its 600-frame run and was faster at 6.35 fps, but
it split the long Elliot Anderson, Noni Madueke, and Josko Gvardiol tracks. Total named frames fell
from 2,828 to 2,676 despite recovering 65 more Bruno Guimaraes frames, so it was also rejected for
lower coverage.

Detector confidence was checked around the 0.15 default on the same 600 frames. Lowering it to
0.10 merged the Gvardiol and Timber trajectories, causing one name switch and 20 duplicate-name
frames. Raising it to 0.20 preserved zero conflicts but reduced total named frames from 2,828 to
2,825 with no speed benefit. The 0.15 detector threshold is retained.

The existing appearance-discontinuity guard was also tested more aggressively. Its default
cosine threshold `0.35` triggered no reset in the 1,800-frame run. Raising only
`--appearance-threshold` to `0.65` triggered five resets and quarantined 16 observations. The
frozen 34-track score was exactly unchanged (3,179 correct roster frames, zero wrong frames, and
all 2,717 reviewed off-roster frames unnamed), while two unscored mixed tracks became safer. On
track `(1, 115)`, whose contact sheet visibly switches from Manchester City to Arsenal, all 37
incorrect displayed Gvardiol frames were revoked; a second mixed track displayed Bruno for ten
fewer frames. Throughput changed from 7.40 to 7.42 fps. This is a useful opt-in safety setting,
but it was selected on the same development clip and therefore remains off by default pending a
new labelled match.

An independent continuity check subsequently rejected `0.65` as a general recommendation. The
31-second Wikimedia Commons video `Footballers.webm` was converted to constant 30 fps and all 919
frames were processed with the same YOLO11s/BoT-SORT settings. The supplied Arsenal roster is
unrelated to the people in this video, so player names are intentionally ignored; the experiment
only asks whether a reset coincides with a real person change inside a tracker ID. Threshold
`0.35` produced zero resets and retained 3,806 named track-frames. Threshold `0.65` produced two
resets, quarantined seven observations, and retained 3,334 named track-frames. Event logging
located the resets at track 355/frame 410 (cosine 0.5194) and track 187/frame 730 (cosine 0.5696).
Manual review around frames 390--420 and 710--740 showed the same person on both sides of each
event; both were false positives caused by ordinary viewpoint, scale, or partial-obstruction
changes. The 472-frame retention loss is not an identity-accuracy score, but it demonstrates that
the stricter threshold can erase valid accumulated evidence. The default remains `0.35`; use a
higher value only as a clip-specific diagnostic and inspect every reset event. Full
machine-readable details are in `appearance_guard_independent_ablation.json`.

A manual-kit switch guard was then checked as an alternative to raising the appearance threshold.
After a track had established one team, it required two strong observations for the opposing kit
(shirt-color score at least 0.15 and 1.5 times the runner-up) before clearing all accumulated
identity evidence. Across the full 1,800 frames this fired exactly twice: shot 1 track 115 at frame
420 changed from a City player to an Arsenal player, and shot 2 track 1 at frame 930 changed from
Haaland to a red/orange sideline worker. Both events were manually verified as true tracker ID
switches. An integrated 600-frame run reproduced only the first event at 6.14 fps; that track was
already unnamed for all 62 detected frames, so no scored output changed. `--team-switch-reset` is
therefore retained only as an opt-in streaming safety guard, not claimed as an accuracy gain. It
requires a manual lineup and is deliberately unavailable with delayed/finalized labels until the
renderer can represent multiple logical identity segments inside one tracker ID.

The validation-selected three-crop JNR policy was also rerun through the same 1,800-frame video
configuration. It left the frozen 34-track review exactly unchanged at 5,719/6,059 correct roster
frames (94.39%), zero wrong frames, zero false names over 2,717 off-roster frames, and zero
duplicate-name frames. Across all 191 tracks it confirmed 35 rather than 36 numbers; the only
different displayed output was an unreviewed 61-frame crop sequence too blurred to establish
whether revoking its Gvardiol label was correct. Throughput fell from 7.39 to 6.86 fps (7.25%).
Multi-view therefore remains useful for the cached complete-tracklet benchmark but is rejected as
the video default. The exact comparison is recorded in `jnr_multiview_video_ablation.json`.

Manual lineup colors were then combined with the best distributional-JNR, finalized-track
configuration over all 1,800 frames. The frozen 34-track review was exactly unchanged at 79.29%
correct, 0.00% wrong, 20.71% `Unknown`, and no false off-roster or duplicate visible names; speed
was 7.40 fps. Three additional changed tracks were inspected separately rather than added to the
already-frozen score. The color constraint correctly named two clear Manchester City number 17
fragments as Enzo Fernandez (305 and 208 frames), and correctly revoked a 44-frame Gvardiol label
from a visibly red Arsenal player after the number and kit cues conflicted. This is encouraging
out-of-subset evidence, but not a measured improvement on the frozen benchmark, so `--lineup`
remains an optional match-specific constraint rather than part of the selected general command.

A conservative short-track follow-up lets one strong kit-color observation establish the team and
requires two rather than three appearance observations only when the confirmed number and team
leave exactly one roster candidate. This changed only one of all 191 tracks: the 21-frame Arsenal
number 6 fragment moved from `Unknown` to the correct Gabriel Magalhaes label. Frozen reviewed
coverage rose from 4,804/6,059 (79.29%) to 4,825/6,059 (79.63%), with zero wrong player frames,
zero false off-roster names, zero duplicate-name frames, and 7.41 fps. The 0.40 strong-color cutoff
was inspected on this same clip, so this is a development-set improvement that needs validation on
another match before the threshold can be presented as general.

The finalized pass can also replace the official-photo prototypes with match-specific broadcast
prototypes for stable tracks that remain unnamed. `--adapt-video-prototypes` builds each identity
anchor only from tracks already confirmed by both shirt number and manual team color, and a target
track can use anchors only from other detected shots. It considers an unnamed track only when it
has at least three appearance observations, at least two consistent team-color observations, no
confirmed number, and no conflicting team-color evidence. The default 0.85 similarity and 0.02
margin gates were selected on this development clip.

A first version increased reviewed coverage to 81.55% but introduced 0.81% wrong frames and 545
raw duplicate-name frames. Its failure exposed a tracker ID-switch case and simultaneous claims on
identities that were already visible. The retained version treats confirmed tracks as occupied
time intervals and greedily accepts high-confidence adapted tracks only when the same identity has
no temporal overlap, including overlap with another adapted track. This removed every raw and
displayed duplicate claim. It recovered two non-overlapping Haaland fragments (213 reviewed
frames), raising coverage from 4,825/6,059 (79.63%) to 5,038/6,059 (83.15%) with zero reviewed
wrong frames and zero false names across 2,717 reviewed off-roster frames. Throughput remained
7.40 fps because adaptation reuses accumulated embeddings and adds no model forward pass.

Six additional unscored tracks were named. A separate visual audit found a clear 32 on the
Bouaddi track and a clear 11 on one Doku track, with no visible team conflict in the remaining
four, but these observations were not added to the frozen metric. This remains an offline,
match-specific development result and needs another match before being treated as a general
accuracy improvement. The full development command adds:

```bash
--lineup demo_inputs/arsenal_city/lineup.json --finalize-track-labels \
--unique-visible-names --adapt-video-prototypes
```

As a leakage check, the earlier all-shot prototype pool was rerun with the cross-shot-only rule.
The scored result was exactly preserved at 83.15% correct, 0.00% wrong, 16.85% `Unknown`, zero
off-roster false names, and zero duplicate-name frames. The two recovered Haaland fragments in
shot 2 therefore depend only on number-verified Haaland evidence from another shot, not a nearby
crop in the same continuous scene. The cross-shot rule changed four unscored assignments; two new
Arsenal crops were too small for reliable manual identity review and are not claimed as gains.

The largest remaining reviewed fragment was Arsenal goalkeeper David Raya: 566 frames with 57
stable appearance observations and 13 consistent team-color observations, but no readable shirt
number. A separate opt-in fallback now considers only finalized tracks with at least 20 appearance
and 10 unopposed team observations. It requires the global photo-prototype winner (before any team
filtering) to belong to the independently observed team, reach 0.55 cosine similarity and a 0.005
top-two margin, and not overlap another claim for the same identity. Across all 191 detected tracks,
only the Raya track passed. Correct reviewed coverage rose from 5,038/6,059 (83.15%) to
5,604/6,059 (92.49%), while the 2,717 reviewed off-roster frames remained unnamed and both raw and
displayed duplicate-name counts remained zero. The option adds no forward pass and retained 7.40
fps:

```bash
--adapt-long-photo-tracks
```

This rule and its four thresholds were selected after inspecting this development clip. The low
0.005 photo margin is supported here by many stable views plus an independent team cue, but it is
not independently calibrated. Keep the option disabled by default and validate it on another
match before claiming a general improvement.

The remaining Raya fragments use the same purple goalkeeper kit but exhibit a broadcast hue shift
large enough to make the existing 18-bin shirt descriptor brittle. An opt-in goalkeeper linkage
stores a coarser 9-bin hue descriptor for stable crops and considers only tracks whose independent
global photo winner has roster number 1. It requires at least three valid kit observations, 0.80
cross-shot kit similarity, no known-team conflict, and no temporal overlap with another claim for
the anchored identity. The long-track fallback above supplies the identity anchor; the unreliable
photo winner supplies only the goalkeeper-role check.

Across all 191 tracks, the rule accepted exactly the two reviewed Raya fragments `(2, 50)` and
`(2, 135)`, recovering 76 and 39 frames. Correct frozen coverage rose from 5,604/6,059 (92.49%)
to 5,719/6,059 (94.39%); wrong frames remained zero, all 2,717 reviewed off-roster frames remained
unnamed, and both raw and displayed duplicate-name counts remained zero. Throughput was unchanged
within noise at 7.39 fps because the descriptor reuses sampled crops:

```bash
--adapt-long-photo-tracks --adapt-goalkeeper-kits
```

The descriptor width and 0.80 threshold were selected on this clip, so this remains disabled by
default and should be reported as a match-specific development result until independently tested.

A final opt-in close-up cue uses OpenCV's YuNet detector and SFace recognizer with external model
paths; their weights are not vendored. Roster-face prototypes are built once, while video face
detection runs at the original crop scale only after a stable manual-lineup team is known. The
post-hoc gate requires detection confidence 0.85, team-restricted face similarity 0.35, a 0.10
top-two margin, no confirmed number, and no temporal overlap with an existing identity claim.
Testing 2× and 4× detector inputs produced exactly the same five Bruno sampling decisions while
reducing end-to-end speed to 4.90 fps, so only the original scale is retained.

On the full run, exactly one track passed: `(2, 75)`, with face similarity 0.397, margin 0.195,
and detection confidence 0.901. It recovered all 49 reviewed Bruno Guimaraes frames, raising
coverage from 5,719/6,059 (94.39%) to 5,768/6,059 (95.20%). Wrong frames, false names across the
2,717 reviewed off-roster frames, and raw/displayed duplicate-name frames all remained zero.
Single-scale throughput was 7.10 fps versus 7.39 without the face cue. The full addition is:

```bash
--adapt-face-cues \
--face-detector-model /path/to/face_detection_yunet_2026may.onnx \
--face-recognizer-model /path/to/face_recognition_sface_2021dec.onnx
```

One visually confirmed but unscored Gvardiol fragment ranked correctly at 0.355 face similarity,
but its 0.095 margin stayed below the fixed gate and it remained `Unknown`. Noni's crops were
occluded by the score graphic and Gvardiol's reviewed net-obstructed fragment had no usable face.
As with the other post-hoc rules, these thresholds were selected on this development clip and
must be validated on another match before a general face-cue improvement is claimed.

The checkpoint's trained CLIP number-text adapter was then evaluated as a second number channel,
distinct from JNR and general OCR. The accepted rule reuses the existing full-crop embedding and
therefore adds no forward pass. A candidate needs two observations with score at least 0.15 and
top-two margin 0.06, including one observation with score 0.18 and margin 0.10. Its number must be
unique within the established manual team and, crucially, the same team-number pair must already
have been independently confirmed on another track by OCR, team color, and identity agreement.
Temporal identity overlap remains forbidden.

The independent anchor requirement was added after a full-run falsification: without it, the cue
correctly recovered Noni but also assigned Arsenal number 17 to three unrelated tracks, including
a 326-frame reviewed coach track. With the requirement restored, only `(2, 38)` passed: two views
supported number 20, the strongest scored 0.191 with a 0.140 margin, and Arsenal 20 was already
verified on other Noni tracks. All 113 reviewed Noni frames were recovered. Correct coverage rose
from 5,768/6,059 (95.20%) to 5,881/6,059 (97.06%); wrong frames, false names across 2,717 reviewed
off-roster frames, and raw/displayed duplicate-name frames remained zero. Throughput was 7.06 fps:

```bash
--adapt-number-anchors
```

The three sparse review crops from the remaining Gvardiol track initially averaged toward its
globally unique number 24, but exact replay of all ten production sampling points contradicted
that screen: the track average ranked number 10 first, while 24 ranked first on only three frames
with margins no higher than 0.04. Several teamless non-player tracks produced similarly weak
unique-number peaks, so the team requirement was not relaxed. As elsewhere, these five thresholds
were selected on one development clip and the option remains disabled by default pending another
match.

The remaining Haaland tracks `(2, 4)` and `(2, 14)` were then checked as possible tracker
fragments. Exact detector replay showed that `(2, 4)` overlapped the already named Haaland track
on 54 of its 57 detected frames, while `(2, 14)` overlapped it on all 32 frames. Directly naming
either track would therefore create duplicate identities rather than improve end-to-end output.
The retained `--adapt-face-aliases` option instead creates a display-only fallback. It requires a
team-consistent face candidate (detection 0.85, similarity 0.30, margin 0.15), an independent
video-prototype candidate for the same name (similarity 0.80, margin 0.02), and at least 80%
temporal containment within an already named same-shot track. Rendering uses the fallback only
when no primary track with that identity is visible.

Exactly one track passed: `(2, 4)`, whose face and video cues both selected Haaland. It filled the
three frames where that duplicate detection was present but the primary was absent. Correct frozen
coverage rose from 5,881/6,059 (97.06%) to 5,884/6,059 (97.11%); wrong frames, false names across
2,717 reviewed off-roster frames, and raw/displayed duplicate-name frames remained zero. The run
processed 7.18 fps. The second fragment had no usable face or team evidence and stayed unnamed.
This three-frame result is a narrow tracker-gap recovery, not evidence of a general ReID gain; the
option is disabled by default and requires validation on another match.

Selecting only the top two through top twelve JNR frames by per-frame roster-number margin was also
tested from all 333 stored JNR observations. At the existing 0.95 confirmation gate every setting
reproduced the same 12 correct reviewed number tracks, added no wrong or off-roster confirmation,
and recovered none of the remaining player tracks. Their distributions were essentially uniform,
so changing temporal number aggregation cannot recover evidence absent from these crops.

Removing the team-color requirement from video-prototype adaptation was tested with a stricter
0.88 similarity and 0.02 margin gate. Exactly one reviewed unnamed track passed: a 32-frame
Haaland fragment; none of the 12 reviewed off-roster tracks passed. Exact frame-level co-visibility,
however, showed that the fragment appeared simultaneously with the already named Haaland track.
Rejecting co-visible identity claims left the 92.49% result unchanged. Allowing both raw claims and
using `--unique-visible-names` merely moved 32 correct labels from the original track to the new
fragment: total correct coverage stayed at 5,604 frames while raw duplicate-name frames rose from
zero to 32. The teamless rule was therefore rejected rather than added as an option.

A head-and-shoulders feature branch was screened on the same 34 reviewed tracks by rebuilding both
roster and track prototypes from the top 35%, 45%, or 60% of each crop. Even with the true team
used only for this diagnostic ranking, the three variants identified just 8/22, 6/22, and 7/22
reviewed player tracks. Noni Madueke and Bruno Guimaraes still ranked as teammates, while several
tracks already correct from full-body evidence became wrong. The remaining images are too blurred,
occluded, or small for a simple head crop, so no face/head branch was added.

Lower-body number reading was also checked because Bruno's 39 and Gvardiol's 24 are visible on
shorts in isolated reviewed crops. The JNR model stayed essentially uniform and maximally uncertain
on dedicated 40%–90% and 45%–80% person regions. General OCR found 39 once on an uncropped Bruno
view but could not repeat it under the production crop, and it never recovered 24 through the goal
net. None of the seven remaining player tracks produced the two consistent reads required by the
number gate. A shorts channel would therefore add an uncalibrated false-read path without measured
coverage and was rejected.

Track-fragment identity propagation was also tested as a post-tracking alternative. Each unnamed
track's sampled-crop embedding was compared with named tracks in the same shot whose temporal gap
was at most 60 frames. Even with a 0.80 cosine threshold and a 0.08 top-versus-runner-up margin,
the only eligible reviewed unknown player was Gabriel Magalhaes, and the method incorrectly
propagated Ezri Konsa. Same-kit player embeddings are too similar for this rule to repair tracker
fragmentation safely, so it was rejected.

Two inexpensive encoder replacements were screened on the same sparse reviewed track crops and
roster gallery, with the true team supplied only for this diagnostic ranking. An ImageNet
ResNet-50 global-average feature identified 1/22 player tracks and missed all three remaining
non-overlapping identity targets (Noni Madueke, Bruno Guimaraes, and Josko Gvardiol). Removing the
soccer projection head and using its frozen CLIP ViT-L/14 backbone directly reached 7/22 versus
10/22 for the current projected embedding, but still missed all three targets. Applying frozen
CLIP to matched top 35%, 45%, and 60% head/shoulder crops scored only 3/22, 4/22, and 6/22. The
backbone did rank the overlapping Haaland close-ups correctly, but assigning them would duplicate
an existing simultaneous Haaland claim and does not increase valid coverage. Neither replacement
was integrated into the video path.

Soccer-specialized tracking embeddings were then evaluated as replacements for the in-video
prototype encoder. The strict diagnostic used labelled shot-1 tracks as the gallery and only
scored the ten shot-2 tracks whose identities were present in that gallery; the true team was
supplied to every method, so this is again an optimistic upper bound rather than an end-to-end
result. The current projected CLIP embedding reached 7/10 Rank-1. Roboflow's OSNet-x1.0 weights
trained on SoccerNet, SportsMOT, and DanceTrack reached 3/10, 5/10, and 6/10 respectively. A
validation-selected 25% OSNet score fusion reached 8/10 by recovering Timber, but that track is
already named correctly by the number pipeline, while the remaining Gvardiol target still ranked
an incorrect player first.

The official SoccerNet Game State Reconstruction PRTReID baseline was also screened using its
Zenodo checkpoint (`prtreid-soccernet-baseline.pth.tar`, MD5
`9633825232bc89f23a94522c5561650e`) and checkpoint-saved BPBreID/HRNet configuration. It reached
5/10 on the same cross-shot diagnostic, with Gvardiol ranked third. Against all reviewed City
track prototypes, the net-obstructed Gvardiol track scored 0.800 against the visually verified
Gvardiol close-up but 0.835--0.857 against three Haaland tracks. Thus neither the specialized
models nor their ensemble safely recover any frame still unknown in the best full-video result,
and none was integrated.

A person-segmentation preprocessing replacement was also screened with YOLO11n-seg on all 42
roster references and the three saved crops for each of the 22 reviewed player tracks. The true
team was again supplied only for this diagnostic ranking, making the comparison an optimistic
upper bound. Replacing the query background with neutral gray preserved the original 10/22
track-level Rank-1 result. Applying the same segmentation to both references and queries reached
11/22, while a blurred-background variant fell to 9/22; 11 of 66 query crops had no usable
central-person mask and retained their original pixels. The fully segmented variant changed
several already-correct tracks, and the remaining Gvardiol track still ranked Jeremy Doku first
with only a 0.015 margin. The goal net crosses the player silhouette, so foreground segmentation
cannot remove the dominant obstruction. This module was therefore rejected rather than added to
the runtime path.

## Reference-gallery audit

The 42 roster photos were embedded individually. Leave-one-reference-out identification was 32/38
(84.2%) among identities with multiple photos. Haaland's two references were the largest outlier:
their cosine similarity was only 0.348 because one image is dominated by a different foreground
player while Haaland is partly occluded behind him. Removing that photo reduced Haaland-labelled
frames from 2,459 to 570 in the 600-frame photo-only run, but the mistakes moved to other identity
hubs: verified wrong-player frames increased from 44.22% to 53.77%. Reference screening is useful
for data hygiene, but removing one contaminated photo is not an accuracy fix for this domain gap.
