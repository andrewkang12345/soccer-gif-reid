"""Extend the frozen-backbone comparison to SigLIP 2, PE-Core-G and DINOv3 ViT-7B.

This follows the DINOv2/CLIP protocol in ``compare_dinov2``: each encoder stays frozen, its
L2-normalized image embedding is cached, and a GIF-style projection head is trained on the
identical seeded match-balanced batches, cross-domain Circle Loss, and validation-mAP checkpoint
selection. Each new encoder runs at its released preprocessing size (SigLIP 2 384, PE-Core 448,
DINOv3 224) with the same aspect-preserving letterbox and pad colour as the CLIP pipeline; only
channel normalization and canvas size are encoder-specific. Results are scored together with the
earlier DINOv2/CLIP run.
"""

import argparse
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from soccer_gif_reid.common import atomic_json, atomic_write, digest_file, read_rgb, seed_everything
from soccer_gif_reid.model import build_model

from .compare_dinov2 import (
    SEED, V8, V8_MANIFEST_SHA256, extract, paired_difference, project, save_features,
    train_head, training_batches, whole_split,
)
from .compare_runs import per_query
from .metadata import DATA, ROOT
from .report import per_match

PAD_COLOUR = (123, 117, 104)  # The CLIP pipeline's letterbox colour, kept for every encoder.
BACKBONES = {
    "siglip2_giant": {
        "label": "SigLIP 2 ViT-gopt/16-384", "repo": "timm/ViT-gopt-16-SigLIP2-384",
        "revision": "ad3410bee2c3373be5ed01e7c4e7fcd2bf95a183",
    },
    "pe_core_g": {
        "label": "PE-Core-G/14-448", "repo": "timm/PE-Core-bigG-14-448",
        "revision": "17aa0c25addfa14198fa2ff73d845a22d433432e",
    },
    "dinov3_7b": {
        "label": "DINOv3 ViT-7B/16", "repo": "facebook/dinov3-vit7b16-pretrain-lvd1689m",
        "revision": "b80367753773648a6793235ab9c65cdbb029506f",
    },
    # Re-running CLIP through this harness checks that heads reproduce across invocations.
    "clip_rerun": {"label": "CLIP ViT-L/14 (re-run)"},
}
PRIOR = ROOT / "runs/soccernet_dinov2_comparison"


class Letterboxed(Dataset):
    """``augment.preprocess`` with a configurable canvas and normalization."""

    def __init__(self, rows, size, mean, std):
        self.rows, self.size = rows, size
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = ImageOps.pad(read_rgb(self.rows[index]["path"]), (self.size, self.size),
                             method=Image.Resampling.BICUBIC, color=PAD_COLOUR, centering=(0.5, 0.5))
        x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255
        return (x - self.mean) / self.std


def open_clip_encoder(spec, device):
    import open_clip
    from huggingface_hub import snapshot_download

    folder = snapshot_download(spec["repo"], revision=spec["revision"], ignore_patterns=["*.bin"])
    model = open_clip.create_model(f"local-dir:{folder}", require_pretrained=True)
    preprocess = open_clip.get_model_preprocess_cfg(model)
    size = preprocess["size"]
    size = size if isinstance(size, int) else size[0]
    assert preprocess["size"] in (size, (size, size), [size, size]), preprocess
    visual = model.visual.eval().to(device)
    del model
    dataset = partial(Letterboxed, size=size, mean=preprocess["mean"], std=preprocess["std"])
    info = {"repo": spec["repo"], "revision": spec["revision"], "image_size": size,
            "mean": list(preprocess["mean"]), "std": list(preprocess["std"]),
            "visual_parameters": sum(p.numel() for p in visual.parameters())}
    return visual, dataset, info


def dinov3_encoder(spec, device):
    """Final-layer CLS token, as for DINOv2. Weights stay in bf16: 6.7B parameters in FP32 do not
    fit beside activations on a 32 GB card, and extraction already runs under bf16 autocast."""
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(spec["repo"], revision=spec["revision"])
    model = AutoModel.from_pretrained(spec["repo"], revision=spec["revision"], use_safetensors=True,
                                      dtype=torch.bfloat16).eval().to(device)
    size = processor.size["height"]
    assert processor.size == {"height": size, "width": size}, processor.size
    dataset = partial(Letterboxed, size=size, mean=processor.image_mean, std=processor.image_std)
    info = {"repo": spec["repo"], "revision": spec["revision"], "image_size": size,
            "mean": list(processor.image_mean), "std": list(processor.image_std),
            "weights_dtype": "bfloat16", "feature": "last_hidden_state CLS token",
            "visual_parameters": sum(p.numel() for p in model.parameters())}

    def encode(images):
        return model(pixel_values=images.to(torch.bfloat16)).last_hidden_state[:, 0].float()

    return encode, dataset, info


def encoder(name, device):
    if name == "dinov3_7b":
        return dinov3_encoder(BACKBONES[name], device)
    if name == "clip_rerun":
        model = build_model(device, ROOT / "weights").eval()
        info = {"image_size": 224, "visual_parameters": sum(p.numel() for p in model.visual.parameters())}
        return model.encode_base, None, info
    return open_clip_encoder(BACKBONES[name], device)


def load_splits():
    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
    audit = json.loads((DATA / "final_audit.json").read_text())
    if not audit["review_passed"] or not manifest_hash == audit["manifest_sha256"] == V8_MANIFEST_SHA256:
        raise ValueError("Expected the original audited v8 manifest from the data archive")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    return manifest_hash, {
        split: {domain: [r for r in rows if r["split"] == split and r["domain"] == domain]
                for domain in ("query", "reference")}
        for split in ("train", "val", "test")
    }


def frozen_features(name, splits, out, device, workers):
    """Encode every split once and cache it, so heads can be retrained without the encoder."""
    cache = out / f"{name}_frozen_features.pt"
    info_path = out / f"{name}_encoder.json"
    if cache.is_file() and info_path.is_file():
        return torch.load(cache, map_location="cpu", weights_only=True), json.loads(info_path.read_text())
    print(f"Loading {name}", flush=True)
    encode, dataset, info = encoder(name, device)
    features = {}
    started = time.time()
    for split in ("test", "val", "train"):
        kwargs = {"dataset": dataset} if dataset else {}
        features[split] = extract(encode, splits[split], device, workers, **kwargs)
        print(f"Encoded {name} {split} ({time.time() - started:.0f} s)", flush=True)
    info["extraction_seconds"] = time.time() - started
    info["embedding_dim"] = features["train"]["query"].shape[1]
    info["gpu"] = torch.cuda.get_device_name(device)
    del encode
    torch.cuda.empty_cache()
    save_features(cache, features)
    atomic_json(info_path, info)
    return features, info


def run_backbone(name, splits, batches, manifest_hash, out, device, workers):
    features, info = frozen_features(name, splits, out, device, workers)
    save_features(out / f"frozen_{name}_test.pt", features["test"])
    head, history = train_head(features, batches, device)
    save_features(out / f"{name}_head_test.pt", project(head, features["test"], device))
    atomic_write(out / f"{name}_head.pt", lambda path: torch.save({
        "state_dict": {key: value.cpu() for key, value in head.state_dict().items()},
        "input_dim": info["embedding_dim"], "manifest_sha256": manifest_hash, "encoder": name,
        "encoder_info": info, "selected_epoch": history["best_epoch"],
    }, path))
    atomic_json(out / f"{name}_training.json", history)


def compare(splits, manifest_hash, out, args):
    artifacts = {
        "frozen_dinov2": PRIOR / "frozen_dinov2_test.pt",
        "frozen_clip": V8 / "frozen_clip_test_features.pt",
        "dinov2_soccer_head": PRIOR / "dinov2_head_test.pt",
        "clip_soccer_head": PRIOR / "clip_head_test.pt",
        "nba_projection": V8 / "nba_test_features.pt",
        "soccer_v8": V8 / "test_features.pt",
    }
    done = [name for name in BACKBONES if (out / f"{name}_training.json").is_file()]
    for name in done:
        artifacts[f"frozen_{name}"] = out / f"frozen_{name}_test.pt"
        artifacts[f"{name}_soccer_head"] = out / f"{name}_head_test.pt"

    prior = json.loads((PRIOR / "comparison.json").read_text())["metrics"]
    metrics, cases = {}, {}
    for name, path in artifacts.items():
        features = torch.load(path, map_location="cpu", weights_only=True)
        for domain, key in (("query", "query"), ("reference", "gallery")):
            expected = splits["test"][domain]
            assert features[f"{key}_paths"] == [r["path"] for r in expected], name
            assert features[f"{key}_ids"] == [r["pid"] for r in expected], name
        metrics[name] = {"whole_split": whole_split(features), "within_match": per_match(path)}
        if name in prior:  # The earlier run's numbers must be recovered exactly.
            for metric in ("pooled_rank1", "pooled_mAP"):
                assert abs(metrics[name]["within_match"][metric] - prior[name]["within_match"][metric]) < 1e-9
        cases[name] = per_query(path)

    pairs = []
    new = [name for name in done if name != "clip_rerun"]
    for name in new:
        pairs += [(f"frozen_{name}", "frozen_clip"), (f"{name}_soccer_head", "clip_soccer_head"),
                  (f"{name}_soccer_head", f"frozen_{name}"), ("soccer_v8", f"{name}_soccer_head")]
    if "dinov3_7b" in new:  # Same self-supervised family, ViT-S/14 to ViT-7B/16.
        pairs += [("frozen_dinov3_7b", "frozen_dinov2"),
                  ("dinov3_7b_soccer_head", "dinov2_soccer_head")]
    for index, first in enumerate(new):
        for second in new[index + 1:]:
            pairs += [(f"frozen_{second}", f"frozen_{first}"),
                      (f"{second}_soccer_head", f"{first}_soccer_head")]
    if "clip_rerun" in done:  # Run-to-run noise, and each new head against the re-run CLIP head.
        pairs += [("clip_rerun_soccer_head", "clip_soccer_head")]
        pairs += [(f"{name}_soccer_head", "clip_rerun_soccer_head") for name in new]
    atomic_json(out / "comparison.json", {
        "manifest_sha256": manifest_hash, "seed": SEED, "epochs": args.epochs,
        "steps_per_epoch": args.steps, "identities_per_batch": 16, "prior_run": str(PRIOR),
        "training_views": "Cached unaugmented train images; identical match-balanced batches",
        "geometry": "Aspect-preserving letterbox to each encoder's native square size, CLIP pad colour",
        "checkpoint_selection": "Whole-split photo mAP on validation",
        "encoders": {name: json.loads((out / f"{name}_encoder.json").read_text()) for name in done},
        "training": {name: json.loads((out / f"{name}_training.json").read_text()) for name in done},
        "metrics": metrics, "bootstrap_draws": 5000,
        "within_match_paired_player_bootstrap": {
            f"{a}_minus_{b}": paired_difference(cases[a], cases[b], 5000) for a, b in pairs
        },
    })
    print(f"Wrote {out / 'comparison.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", choices=list(BACKBONES),
                        default=["siglip2_giant", "pe_core_g"])
    parser.add_argument("--out", type=Path, default=ROOT / "runs/soccernet_backbone_comparison")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.steps < 1 or args.workers < 0:
        parser.error("Epochs and steps must be positive; workers must be nonnegative")
    prior = json.loads((PRIOR / "comparison.json").read_text())
    if (prior["epochs"], prior["steps_per_epoch"], prior["seed"]) != (args.epochs, args.steps, SEED):
        parser.error("Epochs and steps must match the earlier DINOv2/CLIP run to share its batches")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    seed_everything(SEED)
    manifest_hash, splits = load_splits()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    batches = training_batches(splits["train"], args.epochs, args.steps)
    for name in args.backbones:
        run_backbone(name, splits, batches, manifest_hash, out, device, args.workers)
        compare(splits, manifest_hash, out, args)


if __name__ == "__main__":
    main()
