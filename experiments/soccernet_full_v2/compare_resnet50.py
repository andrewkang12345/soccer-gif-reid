"""Evaluate a frozen ImageNet ResNet-50 as a faster soccer ReID backbone."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

from scripts.relocate_data import local_image_path
from soccer_gif_reid.augment import CLIP_MEAN, CLIP_STD
from soccer_gif_reid.common import (
    atomic_json, atomic_write, default_device, digest_file, seed_everything,
)
from soccer_gif_reid.metrics import retrieval_metrics

from .compare_dinov2 import project, train_head, training_batches
from .metadata import DATA, ROOT
from .train import Images


class ResNet50Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.model.fc = torch.nn.Identity()
        self.register_buffer("clip_mean", CLIP_MEAN)
        self.register_buffer("clip_std", CLIP_STD)
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])
        self.requires_grad_(False).eval()

    def forward(self, images):
        pixels = images * self.clip_std + self.clip_mean
        return self.model((pixels - self.imagenet_mean) / self.imagenet_std)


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
            output.append(F.normalize(encoder(batch).float(), dim=-1).cpu())
    return torch.cat(output), time.perf_counter() - started


def feature_artifact(features, splits, split):
    return {
        "query": features[split]["query"],
        "gallery": features[split]["gallery"],
        "query_ids": [row["pid"] for row in splits[split]["query"]],
        "gallery_ids": [row["pid"] for row in splits[split]["reference"]],
        "query_paths": [row["path"] for row in splits[split]["query"]],
        "gallery_paths": [row["path"] for row in splits[split]["reference"]],
    }


def metrics(artifact):
    return retrieval_metrics(
        artifact["query"], artifact["gallery"],
        artifact["query_ids"], artifact["gallery_ids"])


def validate_relocated_manifest(rows, audit):
    """Validate split contents after the documented absolute-path relocation."""
    if not audit["review_passed"]:
        raise ValueError("The frozen manifest did not pass review")
    actual = {}
    for split in ("train", "val", "test"):
        selected = [row for row in rows if row["split"] == split]
        actual[split] = {
            "players": len({row["pid"] for row in selected}),
            "queries": sum(row["domain"] == "query" for row in selected),
            "references": sum(row["domain"] == "reference" for row in selected),
            "games": len({row["game"] for row in selected if row["domain"] == "query"}),
        }
    if actual != audit["splits"]:
        raise ValueError("Relocated manifest split counts differ from the frozen audit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/soccernet_resnet50")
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

    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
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
    cache_path = args.out / "frozen_features.pt"
    timings = {}
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached["manifest_sha256"] != manifest_hash:
            raise ValueError("Cached ResNet features do not match the manifest")
        features = cached["features"]
        timings = cached["extraction_seconds"]
    else:
        encoder = ResNet50Encoder().to(device)
        features = {}
        for split in ("test", "val", "train"):
            features[split] = {}
            for domain in ("query", "reference"):
                vectors, seconds = extract(
                    encoder, splits[split][domain], device, args.batch_size, args.workers)
                features[split]["gallery" if domain == "reference" else "query"] = vectors
                timings[f"{split}_{domain}"] = seconds
                print(f"Encoded {split} {domain}: {len(vectors)} images in {seconds:.1f}s", flush=True)
        atomic_write(cache_path, lambda path: torch.save({
            "manifest_sha256": manifest_hash,
            "encoder": "torchvision ResNet50 IMAGENET1K_V2",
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
        "architecture": "torchvision-resnet50-imagenet1k-v2-projection",
        "input_dim": 2048,
        "manifest_sha256": manifest_hash,
        "source_manifest_sha256": audit["manifest_sha256"],
        "selected_epoch": training["best_epoch"],
    }, path))
    atomic_write(args.out / "test_features.pt", lambda path: torch.save(
        projected_artifacts["test"], path))
    atomic_json(args.out / "comparison.json", {
        "manifest_sha256": manifest_hash,
        "device": str(device),
        "encoder": "torchvision ResNet50 IMAGENET1K_V2",
        "epochs": args.epochs,
        "steps_per_epoch": args.steps,
        "batch_size": args.batch_size,
        "extraction_seconds": timings,
        "frozen": frozen,
        "soccer_projection": projected_metrics,
        "training": training,
        "soccer_v8_test": json.loads((ROOT / "runs/soccernet_full_v8/test_metrics.json").read_text()),
    })
    print(json.dumps({
        "frozen_test": {key: frozen["test"][key] for key in ("rank1", "mAP")},
        "projected_test": {key: projected_metrics["test"][key] for key in ("rank1", "mAP")},
    }), flush=True)


if __name__ == "__main__":
    main()
