# DINOv2 photo retrieval on SoccerNet

DINOv2 ViT-S/14 scored below CLIP ViT-L/14 in both the frozen-encoder comparison and the
matched soccer projection-head comparison. The v8 checkpoint had the highest within-match
Rank-1 and mAP.

| Model | Within-match Rank-1 | Within-match mAP | Whole-split Rank-1 | Whole-split mAP |
|---|---:|---:|---:|---:|
| Frozen DINOv2 ViT-S/14 | 8.43% | 12.83% | 0.90% | 1.72% |
| Frozen CLIP ViT-L/14 | 14.85% | 19.12% | 3.87% | 4.44% |
| DINOv2 + soccer projection head | 11.12% | 17.22% | 2.56% | 2.85% |
| CLIP + soccer projection head | 22.03% | 26.87% | **8.77%** | 8.92% |
| NBA-trained GIF projection | 14.99% | 23.18% | 2.35% | 4.44% |
| Soccer v8 | **23.07%** | **28.23%** | 7.80% | **8.96%** |

All rows rank individual reference photos for the same 1,448 broadcast crops, 818 reference
photos, and 182 held-out players. Within-match galleries include reference-covered players
observed in the labeled match. The existing test split has been reused during development.

## Paired differences within matches

The intervals are 95% confidence intervals from 5,000 paired bootstrap draws clustered by
player. Values are in percentage points.

| Comparison | Rank-1 difference | mAP difference |
|---|---:|---:|
| Frozen DINOv2 − frozen CLIP | −6.42 [−10.38, −2.78] | −6.29 [−8.28, −4.48] |
| DINOv2 soccer head − CLIP soccer head | −10.91 [−15.50, −6.59] | −9.65 [−13.41, −6.34] |
| DINOv2 soccer head − frozen DINOv2 | +2.69 [−0.54, +5.79] | +4.39 [+2.50, +6.31] |

## Matched training and reproduction

Both frozen encoders used the same aspect-preserving 224 × 224 image geometry, with
encoder-specific normalization. DINOv2 used the final CLS token from the
[pinned ViT-S/14 checkpoint](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056).
Re-extracting frozen CLIP reproduced its saved test metrics.

For the head comparison, both encoders stayed frozen. The GIF-style heads used 512 hidden units,
768 output dimensions, and input widths matching their encoder. They trained for 30 epochs ×
500 steps with identical match-balanced batches of 16 train identities, cross-domain Circle Loss,
and AdamW. Training used cached, unaugmented soccer crops and reference photos with seed 42.
Whole-split validation photo mAP selected DINOv2 epoch 13 and CLIP epoch 7. This single-seed
comparison tests frozen feature transfer and projection-only adaptation. The published v8
checkpoint also uses kit/background augmentation, visual fine-tuning, and jersey-number
supervision. The v8 row here uses photo-only scoring.

Use the [v8 data archive, CLIP backbone, and two baseline checkpoints](../../DATA.md).
Keep the original `manifest.jsonl` from the data archive for this experiment. The runner
translates image paths in memory. From the repository root on a CUDA host, run the following.

```bash
python -m pip install 'transformers==5.2.0'
OPENBLAS_NUM_THREADS=4 python -m experiments.soccernet_full_v2.compare_dinov2 \
  --out runs/soccernet_dinov2_reproduction
```

The runner checks the manifest hash against the v8 audit, extracts baseline test features from
the checkpoints when cached features are unavailable, and verifies the same query and gallery
ordering for every model. It saves the projected test features, trained heads, per-match metrics,
and full validation histories in the output directory.
