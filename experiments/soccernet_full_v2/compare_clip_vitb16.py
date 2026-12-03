"""Evaluate compact OpenAI CLIP ViT-B backbones for soccer ReID."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from scripts.relocate_data import local_image_path
from soccer_gif_reid.common import (
    atomic_json, atomic_write, default_device, digest_file, seed_everything,
)
from soccer_gif_reid.metrics import retrieval_metrics
from soccer_gif_reid.model import ReIDModel

from .compare_dinov2 import project, train_head, training_batches
from .compare_resnet50 import feature_artifact, validate_relocated_manifest
from .metadata import DATA, ROOT
from .train import Images


MODEL_SPECS = {
    "ViT-B/16": {
        "checkpoint": "ViT-B-16.pt",
        "architecture": "GIF-CLIP-ViT-B16-Proj",
        "head_architecture": "openai-clip-vit-b16-projection",
    },
    "ViT-B/32": {
        "checkpoint": "ViT-B-32.pt",
        "architecture": "GIF-CLIP-ViT-B32-Proj",
        "head_architecture": "openai-clip-vit-b32-projection",
    },
}


class ClipVitBEncoder(torch.nn.Module):
    """Frozen OpenAI CLIP ViT-B image tower with native 512-D output."""

    def __init__(self, cache_dir, model_name="ViT-B/16"):
        super().__init__()
        import clip

        if model_name not in MODEL_SPECS:
            raise ValueError(f"Unsupported CLIP model: {model_name}")
        model, _ = clip.load(model_name, device="cpu", jit=False,
                             download_root=str(cache_dir))
        self.visual = model.visual.float()
        self.model_name = model_name
        self.visual.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, images):
        return F.normalize(self.visual(images).float(), dim=-1)


@torch.inference_mode()
def extract(encoder, rows, device, batch_size, workers):
    local_rows = [{"path": local_image_path(row["path"], ROOT)} for row in rows]
    loader = DataLoader(
        Images(local_rows), batch_size=batch_size, num_workers=workers,
        pin_memory=device.type == "cuda")
    output = []
    started = time.perf_counter()
    for batch in loader:
        batch = batch.to(device, non_blocking=device.type == "cuda")
        with torch.autocast(
                device.type, dtype=torch.float16,
                enabled=device.type in {"cuda", "mps"}):
            output.append(encoder(batch).float().cpu())
    return torch.cat(output), time.perf_counter() - started


def metrics(artifact):
    return retrieval_metrics(
        artifact["query"], artifact["gallery"],
        artifact["query_ids"], artifact["gallery_ids"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        help="Output directory; defaults to a model-specific runs/ directory")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--clip-model", choices=tuple(MODEL_SPECS), default="ViT-B/16")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.steps, args.batch_size) < 1 or args.workers < 0:
        parser.error("Epochs, steps, and batch size must be positive; workers must be nonnegative")
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device(args.device)
    if args.out is None:
        suffix = args.clip_model.lower().replace("-", "").replace("/", "")
        args.out = ROOT / f"runs/soccernet_clip_{suffix}"

    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
    spec = MODEL_SPECS[args.clip_model]
    source_checkpoint = args.cache_dir / spec["checkpoint"]
    audit = json.loads((DATA / "final_audit.json").read_text())
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    validate_relocated_manifest(rows, audit)
    splits = {
        split: {
            domain: [row for row in rows if row["split"] == split and row["domain"] == domain]
            for domain in ("query", "reference")
        }
        for split in ("train", "val", "test")
    }
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out / "frozen_features.pt"
    timings = {}
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if (cached["manifest_sha256"] != manifest_hash or
                cached.get("encoder") != f"OpenAI CLIP {args.clip_model}"):
            raise ValueError(f"Cached {args.clip_model} features do not match this run")
        features = cached["features"]
        timings = cached["extraction_seconds"]
    else:
        encoder = ClipVitBEncoder(args.cache_dir, args.clip_model).to(device)
        features = {}
        for split in ("test", "val", "train"):
            features[split] = {}
            for domain in ("query", "reference"):
                vectors, seconds = extract(
                    encoder, splits[split][domain], device, args.batch_size, args.workers)
                features[split]["gallery" if domain == "reference" else "query"] = vectors
                timings[f"{split}_{domain}"] = seconds
                print(f"Encoded {split} {domain}: {len(vectors)} images in {seconds:.1f}s",
                      flush=True)
        atomic_write(cache_path, lambda path: torch.save({
            "manifest_sha256": manifest_hash,
            "encoder": f"OpenAI CLIP {args.clip_model}",
            "features": features,
            "extraction_seconds": timings,
        }, path))

    for split in ("train", "val", "test"):
        features[split].update({
            "query_ids": [row["pid"] for row in splits[split]["query"]],
            "gallery_ids": [row["pid"] for row in splits[split]["reference"]],
            "query_paths": [row["path"] for row in splits[split]["query"]],
            "gallery_paths": [row["path"] for row in splits[split]["reference"]],
        })

    frozen = {split: metrics(feature_artifact(features, splits, split))
              for split in ("val", "test")}
    batches = training_batches(splits["train"], args.epochs, args.steps)
    head, training = train_head(features, batches, device)
    projected = {split: project(head, features[split], device)
                 for split in ("val", "test")}
    projected_artifacts = {
        split: feature_artifact(projected, splits, split) for split in ("val", "test")
    }
    projected_metrics = {split: metrics(projected_artifacts[split])
                         for split in ("val", "test")}
    atomic_write(args.out / "head.pt", lambda path: torch.save({
        "state_dict": {key: value.cpu() for key, value in head.state_dict().items()},
        "architecture": spec["head_architecture"],
        "input_dim": 512,
        "manifest_sha256": manifest_hash,
        "source_manifest_sha256": audit["manifest_sha256"],
        "selected_epoch": training["best_epoch"],
    }, path))
    atomic_write(args.out / "test_features.pt", lambda path: torch.save(
        projected_artifacts["test"], path))
    baseline = json.loads((ROOT / "runs/soccernet_full_v8/test_metrics.json").read_text())
    checkpoint_encoder = ClipVitBEncoder(args.cache_dir, args.clip_model)
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"CLIP did not create its expected checkpoint: {source_checkpoint}")
    source_checkpoint_hash = digest_file(source_checkpoint)
    checkpoint_model = ReIDModel(checkpoint_encoder.visual, input_dim=512)
    checkpoint_model.projection.load_state_dict(head.state_dict())
    atomic_write(args.out / "best.pt", lambda path: torch.save({
        "format_version": 1,
        "architecture": spec["architecture"],
        "preprocess": "letterbox_clip_224_v1",
        "model": {key: value.cpu() for key, value in checkpoint_model.state_dict().items()},
        "manifest_sha256": manifest_hash,
        "source_checkpoint_sha256": source_checkpoint_hash,
        "selected_epoch": training["best_epoch"],
        "metrics": projected_metrics["val"],
    }, path))
    atomic_json(args.out / "comparison.json", {
        "manifest_sha256": manifest_hash,
        "device": str(device),
        "encoder": f"OpenAI CLIP {args.clip_model}",
        "source_checkpoint_sha256": source_checkpoint_hash,
        "epochs": args.epochs,
        "steps_per_epoch": args.steps,
        "batch_size": args.batch_size,
        "extraction_seconds": timings,
        "frozen": frozen,
        "soccer_projection": projected_metrics,
        "training": training,
        "soccer_v8_test": baseline,
    })
    print(json.dumps({
        "frozen_test": {key: frozen["test"][key] for key in ("rank1", "mAP")},
        "projected_test": {
            key: projected_metrics["test"][key] for key in ("rank1", "mAP")
        },
    }), flush=True)


if __name__ == "__main__":
    main()
