"""Evaluate an official MSMT17 OSNet-x1.0 with a soccer-trained projection head.

The official deep-person-reid source and checkpoint are explicit inputs so the
experiment does not silently depend on a mutable pip package or download.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

from experiments.ap3d_no_quality_v2.evaluate import load_model
from scripts.relocate_data import local_image_path
from soccer_gif_reid.common import (
    atomic_json,
    atomic_write,
    default_device,
    digest_file,
    read_rgb,
    seed_everything,
)

from .compare_dinov2 import project, train_head, training_batches
from .compare_resnet50 import feature_artifact, metrics, validate_relocated_manifest
from .metadata import DATA, ROOT
from .train import Images


OFFICIAL_CHECKPOINT_SHA256 = (
    "48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727"
)


class OSNetImages(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = Compose([
            Resize((256, 128), interpolation=InterpolationMode.BICUBIC),
            ToTensor(),
            Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.transform(read_rgb(self.rows[index]["path"]))


def load_official_osnet(source, checkpoint):
    spec = importlib.util.spec_from_file_location("official_osnet", source)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not import OSNet source: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    classes = state["classifier.weight"].shape[0]
    model = module.osnet_x1_0(num_classes=classes, pretrained=False)
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def extract(encoder, rows, device, batch_size, workers):
    local_rows = [{"path": local_image_path(row["path"], ROOT)} for row in rows]
    loader = DataLoader(
        OSNetImages(local_rows),
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    output = []
    started = time.perf_counter()
    for batch in loader:
        batch = batch.to(device, non_blocking=device.type == "cuda")
        with torch.autocast(
            device.type,
            dtype=torch.float16,
            enabled=device.type in {"cuda", "mps"},
        ):
            output.append(F.normalize(encoder(batch).float(), dim=-1).cpu())
    return torch.cat(output), time.perf_counter() - started


@torch.inference_mode()
def extract_baseline(encoder, rows, device, batch_size, workers):
    local_rows = [{"path": local_image_path(row["path"], ROOT)} for row in rows]
    loader = DataLoader(
        Images(local_rows),
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    output = []
    started = time.perf_counter()
    for batch in loader:
        batch = batch.to(device, non_blocking=device.type == "cuda")
        output.append(F.normalize(encoder(batch).float(), dim=-1).cpu())
    return torch.cat(output), time.perf_counter() - started


def fused(first, second, weight):
    for key in ("query_ids", "gallery_ids", "query_paths", "gallery_paths"):
        if first[key] != second[key]:
            raise ValueError(f"Fusion artifacts disagree on {key}")
    return {
        **first,
        "query": torch.cat([
            first["query"] * (1 - weight) ** 0.5,
            second["query"] * weight ** 0.5,
        ], dim=-1),
        "gallery": torch.cat([
            first["gallery"] * (1 - weight) ** 0.5,
            second["gallery"] * weight ** 0.5,
        ], dim=-1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Official deep-person-reid torchreid/models/osnet.py")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Official osnet_x1_0_msmt17 checkpoint")
    parser.add_argument("--fusion-baseline", type=Path,
                        help="Optional soccer v8 checkpoint for score-level fusion")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/soccernet_osnet")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--baseline-batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if (min(args.epochs, args.steps, args.batch_size, args.baseline_batch_size) < 1
            or args.workers < 0):
        parser.error("Epochs, steps, and batch size must be positive; workers must be nonnegative")
    if not args.source.is_file() or not args.checkpoint.is_file():
        parser.error("OSNet source and checkpoint must both exist")
    if args.fusion_baseline and not args.fusion_baseline.is_file():
        parser.error("Fusion baseline checkpoint does not exist")

    checkpoint_hash = digest_file(args.checkpoint)
    if checkpoint_hash != OFFICIAL_CHECKPOINT_SHA256:
        parser.error(
            "Checkpoint SHA-256 does not match the official MSMT17 combine-all weight"
        )
    source_hash = digest_file(args.source)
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
            domain: [
                row for row in rows
                if row["split"] == split and row["domain"] == domain
            ]
            for domain in ("query", "reference")
        }
        for split in ("train", "val", "test")
    }

    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.out / "frozen_features.pt"
    timings = {}
    cache_identity = {
        "manifest_sha256": manifest_hash,
        "checkpoint_sha256": checkpoint_hash,
        "source_sha256": source_hash,
        "preprocessing": "resize-256x128-bicubic-imagenet-normalization",
    }
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if any(cached.get(key) != value for key, value in cache_identity.items()):
            raise ValueError("Cached OSNet features do not match the current inputs")
        features = cached["features"]
        timings = cached["extraction_seconds"]
    else:
        encoder = load_official_osnet(args.source, args.checkpoint).to(device)
        features = {}
        for split in ("test", "val", "train"):
            features[split] = {}
            for domain in ("query", "reference"):
                vectors, seconds = extract(
                    encoder, splits[split][domain], device, args.batch_size, args.workers
                )
                key = "gallery" if domain == "reference" else "query"
                features[split][key] = vectors
                timings[f"{split}_{domain}"] = seconds
                print(
                    f"Encoded {split} {domain}: {len(vectors)} images in {seconds:.1f}s",
                    flush=True,
                )
        atomic_write(cache_path, lambda path: torch.save({
            **cache_identity,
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

    frozen = {
        split: metrics(feature_artifact(features, splits, split))
        for split in ("val", "test")
    }
    batches = training_batches(splits["train"], args.epochs, args.steps)
    head, training = train_head(features, batches, device)
    projected = {
        split: project(head, features[split], device) for split in ("val", "test")
    }
    projected_artifacts = {
        split: feature_artifact(projected, splits, split) for split in ("val", "test")
    }
    projected_metrics = {
        split: metrics(projected_artifacts[split]) for split in ("val", "test")
    }
    fusion = None
    if args.fusion_baseline:
        baseline_hash = digest_file(args.fusion_baseline)
        baseline_cache_path = args.out / "fusion_baseline_features.pt"
        if baseline_cache_path.is_file():
            baseline_cache = torch.load(
                baseline_cache_path, map_location="cpu", weights_only=True
            )
            if (baseline_cache.get("manifest_sha256") != manifest_hash
                    or baseline_cache.get("checkpoint_sha256") != baseline_hash):
                raise ValueError("Cached fusion baseline does not match the current inputs")
            baseline_features = baseline_cache["features"]
            baseline_timings = baseline_cache["extraction_seconds"]
        else:
            baseline_model, _ = load_model(args.fusion_baseline, device)
            baseline_features = {}
            baseline_timings = {}
            for split in ("val", "test"):
                baseline_features[split] = {}
                for domain in ("query", "reference"):
                    vectors, seconds = extract_baseline(
                        baseline_model,
                        splits[split][domain],
                        device,
                        args.baseline_batch_size,
                        args.workers,
                    )
                    key = "gallery" if domain == "reference" else "query"
                    baseline_features[split][key] = vectors
                    baseline_timings[f"{split}_{domain}"] = seconds
                    print(
                        f"Encoded baseline {split} {domain}: "
                        f"{len(vectors)} images in {seconds:.1f}s",
                        flush=True,
                    )
                baseline_features[split].update({
                    "query_ids": projected_artifacts[split]["query_ids"],
                    "gallery_ids": projected_artifacts[split]["gallery_ids"],
                    "query_paths": projected_artifacts[split]["query_paths"],
                    "gallery_paths": projected_artifacts[split]["gallery_paths"],
                })
            atomic_write(baseline_cache_path, lambda path: torch.save({
                "manifest_sha256": manifest_hash,
                "checkpoint_sha256": baseline_hash,
                "features": baseline_features,
                "extraction_seconds": baseline_timings,
            }, path))
        grid = []
        for index in range(11):
            weight = index * 0.05
            validation = metrics(fused(
                baseline_features["val"], projected_artifacts["val"], weight
            ))
            grid.append({"osnet_weight": weight, **validation})
        selected = max(grid, key=lambda row: (row["mAP"], row["rank1"], -row["osnet_weight"]))
        weight = selected["osnet_weight"]
        fusion = {
            "selection": "validation mAP, then Rank-1, then lower OSNet weight",
            "baseline_checkpoint_sha256": baseline_hash,
            "baseline_extraction_seconds": baseline_timings,
            "validation_grid": grid,
            "selected_osnet_weight": weight,
            "test": metrics(fused(
                baseline_features["test"], projected_artifacts["test"], weight
            )),
        }
    atomic_write(args.out / "head.pt", lambda path: torch.save({
        "state_dict": {key: value.cpu() for key, value in head.state_dict().items()},
        "architecture": "official-osnet-x1.0-msmt17-combineall-projection",
        "input_dim": 512,
        "manifest_sha256": manifest_hash,
        "checkpoint_sha256": checkpoint_hash,
        "source_sha256": source_hash,
        "selected_epoch": training["best_epoch"],
    }, path))
    atomic_write(
        args.out / "test_features.pt",
        lambda path: torch.save(projected_artifacts["test"], path),
    )
    comparison = {
        **cache_identity,
        "device": str(device),
        "encoder": "official OSNet-x1.0 MSMT17 combine-all",
        "epochs": args.epochs,
        "steps_per_epoch": args.steps,
        "batch_size": args.batch_size,
        "extraction_seconds": timings,
        "frozen": frozen,
        "soccer_projection": projected_metrics,
        "training": training,
        "soccer_v8_test": json.loads(
            (ROOT / "runs/soccernet_full_v8/test_metrics.json").read_text()
        ),
    }
    if fusion is not None:
        comparison["soccer_v8_osnet_fusion"] = fusion
    atomic_json(args.out / "comparison.json", comparison)
    print(json.dumps({
        "frozen_test": {key: frozen["test"][key] for key in ("rank1", "mAP")},
        "projected_test": {
            key: projected_metrics["test"][key] for key in ("rank1", "mAP")
        },
        "fusion_test": (
            {key: fusion["test"][key] for key in ("rank1", "mAP")}
            if fusion is not None else None
        ),
        "fusion_selected_osnet_weight": (
            fusion["selected_osnet_weight"] if fusion is not None else None
        ),
    }), flush=True)


if __name__ == "__main__":
    main()
