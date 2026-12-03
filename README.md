# Soccer GIF ReID

This repository trains a roster-conditioned player matcher and includes a video demo that combines detection, tracking, and name matching. The video demo is still experimental; its output has not been measured as reliable live identification.

## 1. Install

Run commands from the repository root. Python 3.10+ is required. On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[video,test]"
```

For GPU inference, install a CUDA-enabled PyTorch build in the environment first and check `torch.cuda.is_available()`. Use `--device cpu` if CUDA is unavailable. The optional number reader has separate dependencies in the [demo guide](experiments/soccernet_full_v2/DEMO.md).

## 2. Prepare data

[DATA.md](DATA.md) lists the shared SoccerNet archive, v8 checkpoint, download links, and checksums. Unpack the archives at the repository root, then run:

```powershell
.\.venv\Scripts\python.exe scripts/relocate_data.py
.\.venv\Scripts\python.exe scripts/download_backbone.py
```

For a video demo, supply your own match clip, detector weights, and cropped reference photos in `roster/<player name>/<photo>.jpg` (at least two players). Do not use frames from the test clip as references. [The demo example](experiments/soccernet_full_v2/DEMO_EXAMPLE.md) shows the folder layout and optional lineup/number files; it contains no media or model weights. Check source terms before sharing a clip or photos.

## 3. Show train and validation examples

```powershell
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_predictions --split train --count 3 --device cpu --output reports/demo_predictions
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_predictions --split val --count 3 --device cpu --output reports/demo_predictions
```

To show the same queries with known roster numbers added to the ranking, run:

```powershell
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_predictions --split train --count 3 --device cpu --with-numbers --output reports/demo_predictions
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_predictions --split val --count 3 --device cpu --with-numbers --output reports/demo_predictions
```

Use `--split test` for test examples or `--device cuda:0` on a configured GPU. The sheets and `predictions.json` files appear under `reports/demo_predictions/train/`, `val/`, and their `_numbers` counterparts. The number variant uses numbers from the labelled dataset, not OCR. These few image examples do not measure split-wide accuracy, detection, or tracking. The [fixed train/validation/test demo cases](demo_assets/split_demo/README.md) are listed separately.

## 4. Run a two-minute video demo

First prepare an unannotated 120-second MP4 and a cropped roster. Install the OCR dependency for the optional shirt-surname check:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[video,ocr]"
```

Set the two local paths below, then run the video command from the repository root:

```powershell
$video = "path\to\clean_120s.mp4"
$roster = "path\to\roster"
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_video `
  --video $video --roster $roster --detector yolo11n.pt `
  --checkpoint runs/soccernet_full_v8/best.pt --device cuda:0 `
  --tracker bytetrack.yaml --sample-every 3 --min-observations 2 `
  --smooth-display-boxes --ocr-surnames `
  --output reports/demo_predictions/demo_120s.mp4 `
  --predictions reports/demo_predictions/demo_120s.json
```

Download `yolo11n.pt` through Ultralytics if it is not already on your machine, and use `--device cpu` if CUDA is unavailable. The input must be clean: feeding an earlier annotated output back into the detector leaves the old boxes and names in the video. `--roster` holds one subfolder per player. Choose a new `--output` name for each run; the script will not overwrite an existing MP4. It processes the full input video, so use a 120-second input for a two-minute result.

Add `--preview` to watch frames as they are processed; press `Q` or `Esc` to stop early. The saved MP4 plays at the input frame rate, but inference and the preview may run slower. The optional surname OCR helped one readable shirt in our development clip; it did not fix the other wrong names.

The basic video path uses roster photos. `Unknown` is a heuristic display label, not a validated rejection result. Jersey-number OCR, manual kit colors, and automatic team colors are optional experiments; they need separate checks before claiming better accuracy. See the [demo guide](experiments/soccernet_full_v2/DEMO.md) for those settings and track review.

For project layout and experiment status, see [INDEX.md](INDEX.md) and [reports/EXPERIMENT_STATUS.md](reports/EXPERIMENT_STATUS.md). Earlier MuPNIT and AP3D working notes are kept in [README_LEGACY.md](README_LEGACY.md).
