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
| Frozen DINOv3 ViT-7B/16 | 9.53% | 14.47% | 0.97% | 1.97% |
| Frozen CLIP ViT-L/14 | 14.85% | 19.12% | 3.87% | 4.44% |
| Frozen SigLIP 2 ViT-gopt/16-384 | 16.92% | 19.50% | 5.52% | 5.35% |
| Frozen PE-Core-G/14-448 | 23.62% | 24.19% | 15.06% | 11.22% |
| DINOv2 + soccer projection head | 11.12% | 17.22% | 2.56% | 2.85% |
| DINOv3 + soccer projection head | 20.30% | 25.23% | 4.56% | 5.89% |
| CLIP + soccer projection head | 22.03% | 26.87% | 8.77% | 8.92% |
| SigLIP 2 + soccer projection head | 22.58% | 27.34% | 9.25% | 9.63% |
| PE-Core-G + soccer projection head | **30.73%** | **34.90%** | **16.71%** | **16.42%** |
| MuPNIT-trained GIF projection | 14.99% | 23.18% | 2.35% | 4.44% |
| Soccer v8 | 23.07% | 28.23% | 7.80% | 8.96% |

With identical soccer training batches and frozen backbones, the PE-Core-G projection head
led the CLIP head by 8.70 percentage points in within-match Rank-1 (paired 95% CI
4.40–12.89 points) and v8 by 7.67 points (2.97–12.16). An identical re-run of the CLIP arm
moved its head by 2.49 points, so smaller gaps are within run-to-run noise. SigLIP 2 Giant
and DINOv3 ViT-7B heads were statistically tied with the CLIP head; CLIP led DINOv2 by
10.91 points (6.59–15.50). Each encoder used its released input size: 448 for PE-Core-G,
384 for SigLIP 2, and 224 for the others. Each encoder has one trained head. The full v8
recipe also includes augmentation, visual fine-tuning, and jersey-number supervision. See the
[backbone comparison](reports/soccernet_full_v2/backbone_comparison.md) and the
[DINOv2 comparison](reports/soccernet_full_v2/dinov2_comparison.md).

PE-Core-G will not replace CLIP in the trained matcher. Batched, it takes about 21 times as long
per crop as v8's encoder: 1.14 s against 54 ms for 22 crops on one RTX PRO 4500 GPU. The video
demo would fall well behind real time. v8 remains the current matcher; see the
[measured cost](reports/soccernet_full_v2/backbone_comparison.md#measured-cost-against-v8).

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
