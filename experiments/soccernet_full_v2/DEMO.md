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

For video, prepare a separate cropped copy of the roster and pass that folder to `--roster`; keep the originals for comparison. The video matcher does not crop reference photos on its own. Cropping is optional: it should be selected using validation data, not a video already used for debugging.

## Video with detector-generated tracks

`demo_video.py` connects the v8 matcher to YOLO detection and ByteTrack. It accepts both continuous footage and edited highlights. Start with a short continuous shot so it is easier to check the labels. Put cropped reference photos in `roster/<player name>/<photo>.jpg`; include at least two players. Club, training, and national-team photos can all be used, but check that each crop shows the right player. Do not take reference photos from the video you are testing. You also need a local YOLO detector checkpoint. Ultralytics can download its small public `yolo11n.pt` model when online:

```powershell
python -m pip install -e ".[video]"
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
python -m experiments.soccernet_full_v2.demo_video --video path/to/clip.mp4 --roster path/to/roster --detector yolo11n.pt --device cpu --max-frames 100
```

Add `--preview` to show each annotated frame in a Tk window while inference runs. Press `Q` or `Esc`, or close the window, to stop safely; the MP4 then contains only frames processed so far. `--preview-max-width 960` shrinks the window without changing the saved video resolution. This works with the headless OpenCV build used on this Windows machine because the window uses Tkinter and Pillow, not `cv2.imshow`. It needs a graphical desktop. The window is paced no faster than the input video's frame rate, but slower inference makes playback lag; it does not turn a video file into a live camera feed. Measure model throughput with preview off.

Add `--smooth-display-boxes` if the drawn rectangles shake between frames. It averages consecutive boxes from the same track for display only. Detection, crops, tracking, and identity scores still use the original boxes. The smoother resets after a missed frame, a large jump, or a shot cut; it cannot repair a broken track or a wrong name.

The installed tracker also accepts `--tracker botsort.yaml`. On the same clean 45-second Lens--Como development clip, with the same 101-photo roster and display smoothing, ByteTrack produced 258 track IDs at 14.44 processing fps; BoT-SORT produced 245 at 11.17 fps. BoT-SORT left fewer IDs unnamed (165 versus 188), but these counts do not measure ID switches or name correctness. Wrong-name patterns remained, so ByteTrack stays the default. The comparison MP4s are local outputs under `reports/demo_predictions/`; they are not in Git.

We also compared the local `yolo11s.pt` detector with `yolo11n.pt` on the same clean clip, ByteTrack, roster, display smoothing, and optional surname OCR. The small detector produced 258 track IDs, 187 never named, and 12.67 processing fps. The larger detector produced 257 track IDs, 193 never named, and 9.47 fps; it did not confirm Douvikas's surname in this run. Track counts are not detection accuracy, but this trial gives no reason to switch the demo default to `yolo11s.pt`.

Use an unannotated recording as `--video`. Feeding an earlier demo output back into the detector leaves its old boxes and names in the pixels, so new labels can appear to be duplicated even when duplicate suppression is working. Add `--debug-track-ids` when checking whether a name moved because the tracker reused an ID; leave it off for the presentation video.

Choose a fresh `--output` path for each run; the script will not overwrite an existing MP4. Without `--output`, it writes to `reports/demo_predictions/video.mp4`.

The basic video path detects and tracks people, then compares sampled crops with roster photos. Number reading, number fusion, and team-color filtering live in `optional_cues.py` and run only when enabled. A photo-only run does not load an OCR or JNR reader. This is a visual demo, not a measured accuracy result.

`video_overlay.py` handles the drawn boxes and duplicate visible names. `surname_ocr.py` reads shirt surnames when `--ocr-surnames` is enabled; `optional_cues.py` keeps the repeated-read votes. The main video script controls frame processing and tracking.

`--sample-every 10` and `--min-observations 3` control when a track can first receive a name. Sampling now starts on each track's first eligible crop, rather than the video's global frame grid, so a track that appears between sampling ticks does not lose its first chance. The optional `--min-agree 3` requires three of the last five sampled crops to favor that name; the default is 1. A track shows `Unknown` until the checks pass or when the top two matches are too close. After a shot cut or two sharp embedding changes, it loses its name and starts again. With `--predictions`, the JSON includes counts of tracks with no eligible crop or too few sampled crops. These counts explain abstention, not identity accuracy.

These gates are heuristics, not calibrated referee rejection or identity-switch detection. `--min-similarity` needs calibration with both roster and off-roster people. In a small two-player test, off-roster people sometimes scored higher than the correct player. Increasing `--imgsz` may help distant-player detection but also slows CPU inference.

The video matcher skips boxes at least as wide as they are tall and displays `Unknown` for those frames. This avoids naming some mixed-person or close-up crops, including a referee box in the Lens--Como diagnostic clip. It can also hide a real player's name during a dive or close-up. Other referee boxes still receive wrong names, so this is not a measured open-set solution.

`--ocr-surnames` is an optional check for those wide close-ups. Install `python -m pip install -e ".[video,ocr]"` first. When OCR reads the same unique roster surname twice, the video can show that player's name even though the box is too wide for photo matching. It samples wide boxes at most once every 24 frames. On a five-second Lens--Como development clip, this recovered Douvikas, but throughput fell from 36.77 to 19.81 fps on the test machine. Keep it off for a speed-sensitive demo; false surname matches have not been measured on other videos.

On the clean 45-second clip, adding surname OCR changed one track: Douvikas appeared by name for 18 frames where the photo-only run showed `Unknown`. The back of his shirt is visible in those frames. Processing speed fell from 14.44 to 12.67 fps; the other displayed names did not change. This is a targeted fix for a readable shirt, not a general identity-accuracy result.

`--reference-aggregation top2` is another photo-only experiment. It scores each player using the two best-matching reference images instead of averaging all of their photos. On the SoccerNet validation split, Rank-1 changed from 348/1043 to 357/1043. The small gain did not establish better video naming, so the default remains `mean`. Do not combine `top2` with `--photo-weight` below 1.

If you have the match's shirt numbers, pass `--roster-numbers path/to/numbers.json --photo-weight 0.5` to use the v8 number adapter alongside the photos. The JSON must map each roster folder name to its number. Players on opposing teams may share a number. This trained number prior is not OCR; without `--ocr-numbers`, the video script does not explicitly read digits from a shirt. The fusion can still be wrong when a number is hidden or the crop is poor. Keep photo-only output for comparison.

For actual shirt-digit OCR, install `python -m pip install -e ".[video,ocr]"` and add `--roster-numbers path/to/numbers.json --ocr-numbers`. RapidOCR examines the upper body only on sampled, sufficiently large player crops. A number must be read at least twice before it narrows the candidate names; conflicting digits do not confirm a number. Add `--require-ocr-number` for a high-abstention variant that leaves players `Unknown` until a number is confirmed. With `--photo-weight 1.0`, this variant uses photo embeddings to choose between players who share that number, without the learned number prior. These are experimental settings, not validated accuracy improvements. Small or blurred shirts often yield no OCR result, and a repeated wrong read can still cause a wrong name.

For a soccer-trained number reader instead of general OCR, install `python -m pip install -e ".[video,jnr]"`, clone the [uncertainty-JNR source](https://github.com/lukaszgrad/uncertainty-jnr) into `weights/uncertainty_jnr_source`, and download its [ViT-S checkpoint](https://drive.google.com/file/d/1oc8VdEHHxXQfhNZTvbHbm6gfLRkwGl2o/view) to `weights/uncertainty_jnr_small.pt`. Add `--ocr-numbers --number-reader jnr --roster-numbers path/to/numbers.json` to the video command; `--require-ocr-number` remains optional. This adapter loads the author's state dict with `weights_only=True` and checks every parameter. The default score and uncertainty gates are exploratory and need validation on a separate labelled match. The external source and checkpoint stay outside Git; check their CC-BY-SA-4.0 licence before redistribution.

For a match with one team in red and the other in sky blue, `--lineup path/to/lineup.json` adds a shirt-color check before naming a track. The file maps roster names to their teams and gives each team a `kit_color` of `red` or `sky_blue`; see [the generic example](DEMO_EXAMPLE.md). A track needs repeated clear color observations before it can be matched, and only players on that team remain candidates. Referees, goalkeepers in other colors, and ambiguous crops stay `Unknown`. This check is optional and does not solve mistakes between teammates.

`--auto-team` ignores `kit_color` and learns shirt colors from tracks with confirmed numbers unique to one team. Pass `--lineup`, `--roster-numbers`, and `--ocr-numbers` together. Until it has a color example for both teams, the color check leaves tracks `Unknown`. Incorrect number reads or different goalkeeper kits can still cause mistakes. This option has not been validated as a referee detector or an identity-accuracy improvement.

For highlights, the script checks for abrupt shot changes and some gradual pitch-to-closeup transitions. When it finds one, it resets ByteTrack and clears the names attached to old track IDs. It does not link a player's identity across different shots. It prints the detected cut frames at the end and records them in the predictions JSON. A gradual dissolve without a substantial pitch-color change, or a cut between similar-looking pitch views, may still be missed; a large lighting change may still be mistaken for a cut. Use `--cut-threshold` to adjust sensitivity or `--no-cut-detection` to disable it. Check the output around each cut before showing a full highlights package.

The detector finds people, not roster members. The matcher only chooses among the supplied photos, and tracking IDs can still change after occlusion. OCR is optional and cannot recover digits that are not visible. The output is an offline MP4; measure its printed processing fps before describing it as live.

If two visible tracks have the same predicted name, the video displays it only on the track with the stronger appearance match; the other displays `Unknown`. This prevents a duplicate label in one frame but does not prove which track is correct. By default, an assigned name stays fixed until a shot cut, a persistent appearance change, or a conflicting confirmed number. Add `--recheck-names` to revoke it after three consecutive sampled crops confidently favor a different roster member. The track becomes `Unknown` and needs fresh observations before it can receive another name.

For an experimental second-choice comparison, add `--fallback-min-similarity VALUE`. A duplicate track may take the highest-ranked name not already visible, including a third or later choice, only if that candidate passes the absolute similarity gate, is within `--fallback-max-gap` (default `0.1`) of the track's first choice, and beats the next available candidate by `--min-margin`. The candidate must also satisfy any team or number restrictions already applied to that track. Otherwise it remains `Unknown`. These scores are cosine similarities, not probabilities. Choose `VALUE` on labelled validation tracks with known and off-roster people; there is no validated default, and this option does not establish an accuracy improvement. Compare separate outputs with and without each flag on the same clean, unannotated video.

## Check names on an outside video

Use `review_tracks.py` to export tracked crops and their surrounding frames for labelling:

```powershell
python -m experiments.soccernet_full_v2.review_tracks --video path/to/clip.mp4 --detector yolo11n.pt --output reports/demo_predictions/review --max-frames 360
```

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

Run `demo_video.py` on the same input with the same detector, tracker, confidence, image size and cut settings as `review_tracks.py`; add `--predictions reports/demo_predictions/new_predictions.json` and a fresh `--output` MP4 path. Then score the labels:

```powershell
python -m experiments.soccernet_full_v2.evaluate_video --labels reports/demo_predictions/new_review/labels.csv --predictions reports/demo_predictions/new_predictions.json --roster path/to/roster --output reports/demo_predictions/new_metrics.json
```

The evaluator requires matching video hashes, frame ranges, track IDs and boundaries. It refuses incomplete or capped reviews. It reports correct, unnamed and wrong names for known-player tracks; false names for off-roster people; frame-weighted rates; name switches; and processing fps. These are **detected-track** metrics, not player-detection recall. One ID that crosses players is reported as `Mixed` instead of being counted as a correct identity track.

Benchmark a longer video before making real-time speed claims; short-run timings vary with startup and machine load.

## Identifier quality experiment

With the extracted v8 data and checkpoint, compare a 100-step continuation of the existing augmentation against the same continuation with extra downsampling and blur:

```powershell
python -m experiments.soccernet_full_v2.quality_finetune --out runs/soccernet_quality_ablation_v1 --steps 100 --epochs 1 --batch 8
```

Both arms start from the same checkpoint and seed. The script verifies the relocated train/validation images against their recorded hashes, trains only on the train split, and writes validation results plus separate checkpoints under the output directory. It selects by within-match photo-only Rank-1. It does not evaluate test images or replace the demo checkpoint. Compare correct and wrong names as well as Rank-1; a small validation gain alone is not evidence of better performance on unseen match video.
