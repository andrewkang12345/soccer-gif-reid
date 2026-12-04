# Larger frozen backbones on SoccerNet photo retrieval

This extends the [DINOv2 comparison](dinov2_comparison.md) to three larger pretrained encoders:
SigLIP 2 ViT-gopt/16-384, PE-Core-G/14-448 and DINOv3 ViT-7B/16. Each encoder was kept
frozen and given a soccer projection head trained exactly as the CLIP and DINOv2 heads were.

**PE-Core-G was the strongest encoder tested, and the only one to clearly beat CLIP.**
Frozen PE-Core-G, with no soccer training, matched the fine-tuned v8 checkpoint on
within-match Rank-1, although its mAP was lower. With a soccer projection head it reached
30.73% Rank-1 and 34.90% mAP, 7.67 Rank-1 points above v8. Its lead over CLIP was larger than
the 2.49-point gap between two identical CLIP runs. SigLIP 2 Giant was statistically tied with
CLIP. DINOv3 ViT-7B improved substantially on DINOv2 ViT-S, but remained below CLIP when frozen
and tied with CLIP after head training. Each encoder has one trained head, scored on a test
split reused during development, and PE-Core-G ran at a larger input size than CLIP
(see Caveats).

**Decision (2026-12-04): PE-Core-G/14-448 will not be trained into a v9.** Its embedding takes
about 21 times as long per crop as v8's CLIP ViT-L/14 at 224 when crops are batched, and 9 times
as long for a single crop. The video demo cannot keep up at that speed
(see [Measured cost against v8](#measured-cost-against-v8)). v8 remains the current model.

| Model | Input | Within-match Rank-1 | Within-match mAP | Whole-split Rank-1 | Whole-split mAP |
|---|---:|---:|---:|---:|---:|
| Frozen DINOv2 ViT-S/14 | 224 | 8.43% | 12.83% | 0.90% | 1.72% |
| Frozen DINOv3 ViT-7B/16 | 224 | 9.53% | 14.47% | 0.97% | 1.97% |
| Frozen CLIP ViT-L/14 | 224 | 14.85% | 19.12% | 3.87% | 4.44% |
| Frozen SigLIP 2 ViT-gopt/16 | 384 | 16.92% | 19.50% | 5.52% | 5.35% |
| Frozen PE-Core-G/14 | 448 | 23.62% | 24.19% | 15.06% | 11.22% |
| DINOv2 + soccer projection head | 224 | 11.12% | 17.22% | 2.56% | 2.85% |
| DINOv3 + soccer projection head | 224 | 20.30% | 25.23% | 4.56% | 5.89% |
| CLIP + soccer projection head | 224 | 22.03% | 26.87% | 8.77% | 8.92% |
| SigLIP 2 + soccer projection head | 384 | 22.58% | 27.34% | 9.25% | 9.63% |
| PE-Core-G + soccer projection head | 448 | **30.73%** | **34.90%** | **16.71%** | **16.42%** |
| NBA-trained GIF projection | 224 | 14.99% | 23.18% | 2.35% | 4.44% |
| Soccer v8 (photo only) | 224 | 23.07% | 28.23% | 7.80% | 8.96% |
| *CLIP re-run: frozen* | 224 | *15.06%* | *19.20%* | *3.94%* | *4.44%* |
| *CLIP re-run: soccer projection head* | 224 | *24.52%* | *27.45%* | *8.63%* | *8.50%* |

All rows rank individual reference photos for the same 1,448 broadcast crops, 818 reference
photos and 182 held-out players. Within-match galleries include the reference-covered players
observed in the labelled match; whole-split galleries include all 818 test photos. The DINOv2,
CLIP, NBA and v8 rows are the saved features from the earlier comparison, rescored here and
checked to reproduce its numbers exactly. The italic rows repeat the CLIP extraction and head
training in this run; see [Run-to-run noise](#run-to-run-noise).

## Paired differences within matches

The intervals are 95% confidence intervals from 5,000 paired bootstrap draws clustered by
player. Values are in percentage points.

| Comparison | Rank-1 difference | mAP difference |
|---|---:|---:|
| Frozen SigLIP 2 − frozen CLIP | +2.07 [−2.05, +6.63] | +0.38 [−2.17, +3.07] |
| Frozen PE-Core-G − frozen CLIP | +8.77 [+3.87, +13.77] | +5.07 [+2.46, +7.74] |
| Frozen DINOv3 − frozen CLIP | −5.32 [−9.25, −1.26] | −4.65 [−6.65, −2.78] |
| Frozen DINOv3 − frozen DINOv2 | +1.10 [−2.86, +5.01] | +1.63 [+0.22, +3.16] |
| SigLIP 2 head − CLIP head | +0.55 [−4.24, +5.32] | +0.47 [−2.75, +3.72] |
| SigLIP 2 head − CLIP re-run head | −1.93 [−6.74, +2.76] | −0.11 [−3.30, +3.00] |
| PE-Core-G head − CLIP head | +8.70 [+4.40, +12.89] | +8.03 [+4.83, +11.16] |
| PE-Core-G head − CLIP re-run head | +6.22 [+1.83, +10.53] | +7.45 [+4.37, +10.44] |
| DINOv3 head − CLIP head | −1.73 [−6.20, +2.60] | −1.65 [−4.51, +1.05] |
| DINOv3 head − CLIP re-run head | −4.21 [−9.25, +0.68] | −2.22 [−5.19, +0.52] |
| DINOv3 head − DINOv2 head | +9.19 [+4.67, +13.95] | +8.01 [+5.04, +11.36] |
| PE-Core-G head − SigLIP 2 head | +8.15 [+4.17, +12.21] | +7.57 [+4.66, +10.53] |
| PE-Core-G head − v8 | +7.67 [+2.97, +12.16] | +6.67 [+3.47, +9.72] |
| SigLIP 2 head − v8 | −0.48 [−4.90, +3.92] | −0.89 [−3.75, +1.91] |
| DINOv3 head − v8 | −2.76 [−6.73, +0.89] | −3.00 [−5.92, −0.25] |

The PE-Core-G head had higher Rank-1 than both the CLIP head and v8 in 11 of the 12 test
matches. Frozen PE-Core-G beat frozen CLIP in 8 matches and tied in 1.

Every head improved on its own frozen encoder. The gains were +5.66 Rank-1 points for
SigLIP 2 [+0.80, +10.16], +7.11 for PE-Core-G [+1.40, +12.91] and +10.77 for DINOv3
[+6.55, +15.07]. DINOv3 was the weakest frozen encoder after DINOv2 but gained the most
from the head. Frozen PE-Core-G against v8 was +0.55 Rank-1 points [−4.92, +5.97] and −4.04
mAP points [−7.59, −0.63].

## Encoders and cost

| Encoder | Weights | Vision parameters | Embedding | Input | Encoding time, 14,896 images |
|---|---|---:|---:|---:|---:|
| CLIP ViT-L/14 | OpenAI | 0.30 B | 768 | 224 | 60 s |
| SigLIP 2 ViT-gopt/16-384 | [timm/ViT-gopt-16-SigLIP2-384](https://huggingface.co/timm/ViT-gopt-16-SigLIP2-384/tree/ad3410bee2c3373be5ed01e7c4e7fcd2bf95a183) | 1.16 B | 1,536 | 384 | 255 s |
| PE-Core-G/14-448 | [timm/PE-Core-bigG-14-448](https://huggingface.co/timm/PE-Core-bigG-14-448/tree/17aa0c25addfa14198fa2ff73d845a22d433432e) | 1.88 B | 1,280 | 448 | 807 s |
| DINOv3 ViT-7B/16 | [facebook/dinov3-vit7b16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m/tree/b80367753773648a6793235ab9c65cdbb029506f) | 6.72 B | 4,096 | 224 | 440 s |

Times are for one RTX PRO 4500 Blackwell (32 GB) with bf16 autocast, batch 16 and four
loader workers. They cover all train, validation and test images and include image loading.
SigLIP 2 and PE-Core-G use the contrastive image embedding from `open_clip`. DINOv3 uses the
final-layer CLS token, as DINOv2 did. DINOv3's weights were loaded in bf16 because its FP32
weights alone take 27 GB. The other encoders keep FP32 weights under bf16 autocast.

### Measured cost against v8

| Measurement | CLIP ViT-L/14 @ 224 (v8) | PE-Core-G/14 @ 448 | Ratio |
|---|---:|---:|---:|
| Embed 1 crop | 6.9 ms | 63 ms | 9.2× |
| Embed 8 crops | 19 ms | 412 ms | 21.6× |
| Embed 22 crops in chunks of 8 (one demo frame) | 54 ms | 1.14 s | 21.0× |
| Embed 64 crops | 164 ms (390 crops/s) | 3.39 s (19 crops/s) | 20.6× |
| Inference peak memory | 1.9 GB | 11.7 GB | |
| Training step, head only | 0.10 s | 1.67 s | 16.7× |
| Training step, last two blocks trainable | 0.11 s | 1.80 s | 17.1× |
| Training peak memory, last two blocks trainable | 2.3 GB | 14.4 GB | |

Times cover the full embedding, encoder and projection head, under bf16 autocast with FP32
weights as v8 runs, on one otherwise idle RTX PRO 4500 Blackwell. Training steps use v8's
16 query and 16 reference images, microbatch-8 encoding, Circle Loss and AdamW. The ratio
tracks compute: PE-Core-G has six times CLIP ViT-L's vision parameters and four times its image
tokens (1,025 against 257).

The video demo samples every tracked player on every 10th frame of a shot. At 25 fps, and
assuming about 20 crops per sampled frame, that is about 50 crops per second of video. CLIP
encodes them in about 0.12 GPU-seconds; PE-Core-G would need about 2.6 GPU-seconds, before
detection and tracking, so the demo would fall well behind real time.

Training would also be slower, though this did not decide the question. v8's epochs took about
400 s, or 0.8 s a step against 0.1 s of GPU time, so CPU augmentation limited v8. A PE-Core-G
v9 would be limited by the GPU at about 1.75 s a step: about 16 minutes an epoch with
validation, and 10–12 hours for v8's 40–45 epochs, after porting the CLIP-specific training,
checkpoint, number-anchor and inference code.

PE-Core-G at 224 pixels would use a quarter of the image tokens. Its cost and accuracy have not
been measured.

## Protocol

The protocol matches the [DINOv2 comparison](dinov2_comparison.md). Every encoder stayed frozen.
Each image embedding was L2-normalized and cached. The GIF-style heads used 512 hidden units,
768 output dimensions, and input widths matching their encoder. Heads trained for 30 epochs ×
500 steps on the identical seed-42 match-balanced batches of 16 train identities used by the
CLIP and DINOv2 heads, with cross-domain Circle Loss and AdamW, on unaugmented crops and
reference photos. Whole-split validation photo mAP selected SigLIP 2 epoch 4, PE-Core-G
epoch 7 and DINOv3 epoch 14 (CLIP epoch 7, DINOv2 epoch 13).

All images use the CLIP pipeline's aspect-preserving letterbox and pad colour, so no encoder sees
a cropped player. Each encoder uses its released channel normalization and its released input
size: 384 for SigLIP 2, 448 for PE-Core-G, and the DINOv3 processor's default 224.
At 224 with CLIP normalization the letterbox reproduces the v8 preprocessing exactly
(`tests/test_compare_backbones.py`).

## Run-to-run noise

The `clip_rerun` backbone repeats the CLIP arm end to end in this harness, with the same
batches and seed. Re-extracted frozen CLIP embeddings differed from the saved v8 features by up
to 0.007 per component of the unit vectors, which changed frozen Rank-1 from 14.85% to
15.06%. The re-run head again selected epoch 7 but scored 24.52% within-match Rank-1, against
22.03% for the earlier head: a paired difference of +2.49 points [−0.63, +5.75] and +0.58 mAP
points [−1.29, +2.48]. Bf16 feature extraction and head training on GPU are not bit-reproducible
here, so differences of about two to three Rank-1 points between single heads are within
run-to-run variation. SigLIP 2 and DINOv3 fall inside that range relative to the two CLIP heads.
PE-Core-G's lead over each CLIP head is larger than that variation, and its paired interval
excludes zero against each.

## Caveats

- **Input size is not controlled.** PE-Core-G saw 448-pixel inputs and CLIP saw 224. On the
  test split, the median reference photo's long side is 692 pixels and 77% exceed 448, so a
  larger canvas keeps more of their detail. The median broadcast crop's long side is 150 pixels
  and 73% are under 224, so crops are upsampled at any of these sizes. Some of PE-Core-G's
  lead may therefore come from reference-photo resolution rather than pretraining. SigLIP 2 at
  384 gained nothing over CLIP, so a larger input alone was not enough. Scoring PE-Core-G
  at 224 would separate the two effects.
- One head per encoder, apart from the CLIP re-run. The test split was reused during
  development. The bootstrap intervals cover player sampling, not training noise; the CLIP
  re-run gives one measurement of that noise.
- These are projection-only heads on frozen encoders. The v8 row adds augmentation, visual
  fine-tuning and jersey-number supervision, scored here as photo only. On CLIP, v8's photo-only
  score lies between the two frozen-encoder heads (22.03% and 24.52%), so that recipe's photo
  benefit is within run-to-run noise; its larger gain comes from number fusion. Whether the
  recipe or number fusion improves a PE-Core-G model is untested.
- The cost measurements use random inputs on one GPU model. The demo crop rate assumes about
  20 crops per sampled frame; it varies with the number of tracked players and the minimum crop
  size.

## Reproduction

This runner reads the earlier comparison's outputs, so run the
[DINOv2 comparison](dinov2_comparison.md) first, into its default
`runs/soccernet_dinov2_comparison`. DINOv3 is gated on Hugging Face: accept its licence and
log in with `hf auth login` before running it. From the repository root on a CUDA host:

```bash
python -m pip install 'transformers==5.2.0' 'open_clip_torch==3.3.0'
OPENBLAS_NUM_THREADS=4 python -m experiments.soccernet_full_v2.compare_backbones \
  --backbones siglip2_giant pe_core_g dinov3_7b clip_rerun
```

To repeat the cost measurements on an otherwise idle GPU:

```bash
python -m experiments.soccernet_full_v2.benchmark_backbone_cost
```

Weights are pinned to the revisions linked above. Outputs go to
`runs/soccernet_backbone_comparison`. Each encoder caches its train, validation and test
features there, so a head can be retrained without the encoder. The runner checks the
manifest hash against the v8 audit and the query and gallery order for every model, and it
rewrites `comparison.json` with every finished encoder after each one completes.
