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

The example uses `--prepared-roster` because this Windows checkout does not have the YOLO crop weights at the inference script's default Linux path. Crop the player out of each reference photo before running it. To use full photographs instead, install the optional `masks` dependencies and pass `--roster-weights path/to/yolo-seg.pt`. Optional number fusion uses `--roster-numbers path/to/numbers.json --photo-weight 0.5`; JSON keys must match roster directory names and the matching `weights/number_text.pt` must be installed.

The crop-ranking script starts from player crops. Its labelled crop folders are not tracker output.

## Video with detector-generated tracks

`demo_video.py` connects the v8 matcher to YOLO detection and ByteTrack. It accepts both continuous footage and edited highlights. Start with a short continuous shot so it is easier to check the labels. Put cropped reference photos in `roster/<player name>/<photo>.jpg`; include at least two players. Club, training, and national-team photos can all be used, but check that each crop shows the right player. Do not take reference photos from the video you are testing. You also need a local YOLO detector checkpoint. Ultralytics can download its small public `yolo11n.pt` model when online:

```powershell
python -m pip install -e ".[video]"
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
python -m experiments.soccernet_full_v2.demo_video --video path/to/clip.mp4 --roster path/to/roster --detector yolo11n.pt --device cpu --max-frames 100
```

Add `--preview` to show each annotated frame in a Tk window while inference runs. Press `Q` or `Esc`, or close the window, to stop safely; the MP4 then contains only frames processed so far. `--preview-max-width 960` shrinks the window without changing the saved video resolution. This works with the headless OpenCV build used on this Windows machine because the window uses Tkinter and Pillow, not `cv2.imshow`. It needs a graphical desktop. The window is paced no faster than the input video's frame rate, but slower inference makes playback lag; it does not turn a video file into a live camera feed. Measure model throughput with preview off.

Choose a fresh `--output` path for each run; the script will not overwrite an existing MP4.

The default output is `reports/demo_predictions/video.mp4`. The command refuses to overwrite an existing video, so choose another `--output` path for a second run. Use `--sample-every 10` and `--min-observations 3` to control when a track can receive its first name. `--min-agree 3` is an optional, unvalidated rule requiring three of the last five sampled crops to favor that name; the default is 1. It displays `Unknown` until the enabled checks pass and whenever the top two roster matches are too close. A named track keeps its name unless a cut is detected or its embedding changes sharply on two consecutive samples; then it returns to `Unknown` and starts identification again. The appearance threshold is a heuristic, not a measured identity-switch detector. The default `--min-margin 0.05` is also a demo heuristic, not a validated referee-rejection threshold. You can pass `--min-similarity`, but that value needs calibration using both roster players and people outside the roster. In a small two-player test, off-roster players sometimes scored higher than the correct player, so neither score alone can reliably identify referees. Increase `--imgsz` if distant players are missed; this also makes CPU inference slower.

If you have the match's shirt numbers, pass `--roster-numbers path/to/numbers.json --photo-weight 0.5` to use the v8 number adapter alongside the photos. The JSON must map each roster folder name to its number. Players on opposing teams may share a number. This trained number prior is not OCR; without `--ocr-numbers`, the video script does not explicitly read digits from a shirt. The fusion can still be wrong when a number is hidden or the crop is poor. Keep photo-only output for comparison.

For actual shirt-digit OCR, install `python -m pip install -e ".[video,ocr]"` and add `--roster-numbers path/to/numbers.json --ocr-numbers`. RapidOCR examines the upper body only on sampled, sufficiently large player crops. A number must be read at least twice before it narrows the candidate names; conflicting digits do not confirm a number. Add `--require-ocr-number` for a high-abstention variant that leaves players `Unknown` until a number is confirmed. With `--photo-weight 1.0`, this variant uses photo embeddings to choose between players who share that number, without the learned number prior. These are experimental settings, not validated accuracy improvements. Small or blurred shirts often yield no OCR result, and a repeated wrong read can still cause a wrong name.

For a soccer-trained number reader instead of general OCR, install `python -m pip install -e ".[video,jnr]"`, clone the [uncertainty-JNR source](https://github.com/lukaszgrad/uncertainty-jnr) into `weights/uncertainty_jnr_source`, and download its [ViT-S checkpoint](https://drive.google.com/file/d/1oc8VdEHHxXQfhNZTvbHbm6gfLRkwGl2o/view) to `weights/uncertainty_jnr_small.pt`. Add `--ocr-numbers --number-reader jnr --roster-numbers path/to/numbers.json` to the video command; `--require-ocr-number` remains optional. This adapter loads the author's state dict with `weights_only=True` and checks every parameter. The default score and uncertainty gates are exploratory and need validation on a separate labelled match. The external source and checkpoint stay outside Git; check their CC-BY-SA-4.0 licence before redistribution.

For a match with one team in red and the other in sky blue, `--lineup path/to/lineup.json` adds a shirt-color check before naming a track. The file maps roster names to their teams and gives each team a `kit_color` of `red` or `sky_blue`; see the local Arsenal–City example. A track needs repeated clear color observations before it can be matched, and only players on that team remain candidates. Referees, goalkeepers in other colors, and ambiguous crops stay `Unknown`. This check is optional and does not solve mistakes between teammates.

`--auto-team` ignores `kit_color` and learns shirt colors from tracks with confirmed numbers unique to one team. Pass `--lineup`, `--roster-numbers`, and `--ocr-numbers` together. Until it has a color example for both teams, the color check leaves tracks `Unknown`. Incorrect number reads or different goalkeeper kits can still cause mistakes. This option has not been validated as a referee detector or an identity-accuracy improvement.

For highlights, the script checks for abrupt shot changes. When it finds one, it resets ByteTrack and clears the names attached to old track IDs. It does not link a player's identity across different shots. It prints the detected cut frames at the end. This is a visual-difference heuristic, so a cut between similar-looking pitch views may be missed and a large lighting change may be mistaken for a cut. Use `--cut-threshold` to tune it (lower catches more changes) or `--no-cut-detection` to disable it. Check the output around each cut before showing a full highlights package.

The detector finds people, not roster members. The matcher only chooses among the supplied photos, and tracking IDs can still change after occlusion. OCR is optional and cannot recover digits that are not visible. The output is an offline MP4; measure its printed processing fps before describing it as live.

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
