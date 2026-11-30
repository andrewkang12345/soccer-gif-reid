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

## 3. Show train or validation examples

```powershell
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_predictions --split train --count 3 --device cpu --output reports/demo_predictions
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_predictions --split val --count 3 --device cpu --output reports/demo_predictions
```

Use `--split test` for test examples or `--device cuda:0` on a configured GPU. Outputs are contact sheets and rankings of labelled player crops against reference photos. The selected examples are not split-wide accuracy results and do not test detection or tracking.

## 4. Preview a video

```powershell
.\.venv\Scripts\python.exe -m experiments.soccernet_full_v2.demo_video `
  --video path/to/video.mp4 --roster path/to/roster --detector path/to/detector.pt `
  --checkpoint runs/soccernet_full_v8/best.pt --device cpu `
  --preview --output path/to/output.mp4
```

Replace the example paths with your own. `--video` is the input clip, `--roster` holds one subfolder per player, `--detector` and `--checkpoint` are weights, and `--output` is the annotated MP4. Choose any output name; the file must not already exist. Press `Q` or `Esc`, or close the preview window, to stop. Processing a video file with a preview window does not guarantee real-time speed.

The basic video path uses roster photos. `Unknown` is a heuristic display label, not a validated rejection result. Jersey-number OCR, manual kit colors, and automatic team colors are optional experiments; they need separate checks before claiming better accuracy. See the [demo guide](experiments/soccernet_full_v2/DEMO.md) for those settings and track review.

For project layout and experiment status, see [INDEX.md](INDEX.md) and [reports/EXPERIMENT_STATUS.md](reports/EXPERIMENT_STATUS.md). Earlier MuPNIT and AP3D working notes are kept in [README_LEGACY.md](README_LEGACY.md).
