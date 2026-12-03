"""Fine-tune a split-clean image model for tracklet-level jersey-number recognition.

Unlike the ReID-feature probe, this experiment trains an ImageNet-pretrained ViT on
torso crops and pools four frames per tracklet, so it can learn to select the frames
where a number is actually visible. Model selection and confirmation calibration use
validation only; test images are loaded only after the selected checkpoint is frozen.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from soccer_gif_reid.common import (
    atomic_json, atomic_write, default_device, digest_file, read_rgb,
)

from .metadata import DATA, ROOT
from .numbers import label as number_label
from .train_clean_factorized_jnr import apply_threshold, choose_threshold, summary


BACKBONE = "vit_small_patch16_224.augreg_in21k"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def torso(image: Image.Image):
    width, height = image.size
    return image.crop((0, height // 6, width, height - height // 3))


def image_transform(training):
    operations = [transforms.Lambda(torso), transforms.Resize(
        (224, 224), interpolation=transforms.InterpolationMode.BICUBIC)]
    if training:
        operations += [
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.RandomAffine(5, translate=(0.04, 0.04), scale=(0.9, 1.1)),
            transforms.RandomPerspective(distortion_scale=0.12, p=0.2),
        ]
    operations += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(operations)


def group_tracklets(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["game"], row["pid"])].append(row)
    return [grouped[key] for key in sorted(grouped)]


class TrainingTracklets(Dataset):
    def __init__(self, rows, frames, selected=None):
        self.tracklets = (
            [selected[key] for key in sorted(selected)]
            if selected is not None else group_tracklets(rows))
        self.frames = frames
        self.transform = image_transform(True)

    def __len__(self):
        return len(self.tracklets)

    def __getitem__(self, index):
        rows = self.tracklets[index]
        selected = (random.sample(rows, self.frames) if len(rows) >= self.frames else
                    rows + random.choices(rows, k=self.frames - len(rows)))
        images = torch.stack([self.transform(read_rgb(row["path"])) for row in selected])
        return images, number_label(rows[0].get("number")) - 1


class Frames(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = image_transform(False)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.transform(read_rgb(self.rows[index]["path"]))


class ImageNumberModel(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        dim = self.backbone.num_features
        self.position = nn.Parameter(torch.zeros(3, dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.digits = nn.Linear(dim, 10, bias=False)
        self.length = nn.Linear(dim, 2)

    def forward(self, images):
        features = self.backbone(images)
        digit_logits = self.digits(features[:, None, :] + self.position[None, :, :])
        return self.length(features), digit_logits[:, 1], digit_logits[:, 2]


def number_scores(outputs):
    length, tens, ones = (F.log_softmax(value, dim=-1) for value in outputs)
    numbers = torch.arange(1, 100, device=length.device)
    double = (numbers >= 10).long()
    return (length[:, double] + ones[:, numbers % 10] +
            double * tens[:, numbers // 10])


@torch.inference_mode()
def evaluate(model, rows, device, batch_size, workers, include_scores=False):
    model.eval()
    frame_scores = []
    loader = DataLoader(
        Frames(rows), batch_size=batch_size, shuffle=False, num_workers=workers,
        persistent_workers=workers > 0)
    for images in loader:
        frame_scores.append(number_scores(model(images.to(device))).cpu())
    frame_scores = torch.cat(frame_scores)
    grouped = defaultdict(list)
    roster = defaultdict(set)
    for index, row in enumerate(rows):
        grouped[(row["game"], row["pid"])].append(index)
        roster[row["game"]].add(number_label(row.get("number")))

    items = []
    for (game, pid), indices in sorted(grouped.items()):
        score = torch.logsumexp(frame_scores[indices], dim=0) - math.log(len(indices))
        truth = number_label(rows[indices[0]].get("number"))
        raw_order = torch.argsort(score, descending=True, stable=True) + 1
        allowed = sorted(roster[game])
        allowed_scores = score[torch.tensor(allowed) - 1]
        order = torch.argsort(allowed_scores, descending=True, stable=True)
        ranked = torch.tensor(allowed)[order]
        top = allowed_scores[order[:2]]
        prediction = int(ranked[0])
        item = {
            "game": game,
            "pid": pid,
            "truth": truth,
            "prediction": prediction,
            "correct": prediction == truth,
            "margin": float(top[0] - top[1]) if len(top) > 1 else float("inf"),
            "raw_rank": 1 + int(torch.where(raw_order == truth)[0][0]),
            "roster_rank": 1 + int(torch.where(ranked == truth)[0][0]),
            "frames": len(indices),
        }
        if include_scores:
            item["number_scores"] = score.tolist()
        items.append(item)
    return items


def class_weights(rows, device):
    values = [number_label(tracklet[0].get("number")) - 1
              for tracklet in group_tracklets(rows)]
    counts = torch.bincount(torch.tensor(values), minlength=99).float()
    result = torch.zeros(99)
    seen = counts > 0
    result[seen] = counts[seen].rsqrt()
    result[seen] /= result[seen].mean()
    return result.to(device)


@torch.inference_mode()
def select_training_frames(model, rows, device, batch_size, workers, maximum):
    """Keep each train tracklet's frames with the largest true-vs-roster margin."""
    model.eval()
    scores = []
    loader = DataLoader(
        Frames(rows), batch_size=batch_size, shuffle=False, num_workers=workers,
        persistent_workers=workers > 0)
    for images in loader:
        scores.append(number_scores(model(images.to(device))).cpu())
    scores = torch.cat(scores)
    roster = defaultdict(set)
    for row in rows:
        roster[row["game"]].add(number_label(row.get("number")))
    ranked = defaultdict(list)
    for index, row in enumerate(rows):
        truth = number_label(row.get("number"))
        alternatives = [value for value in roster[row["game"]] if value != truth]
        alternative_indices = torch.tensor(alternatives) - 1
        margin = (float(scores[index, truth - 1] -
                        scores[index, alternative_indices].max())
                  if alternatives else 0.)
        ranked[(row["game"], row["pid"])].append((margin, row))
    return {
        key: [row for _, row in sorted(values, key=lambda item: item[0], reverse=True)[:maximum]]
        for key, values in ranked.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/clean_image_jnr.json"))
    parser.add_argument("--checkpoint", type=Path, default=(
        ROOT / "runs/soccernet_full_v8/clean_image_jnr.pt"))
    parser.add_argument("--initial-checkpoint", type=Path,
                        help="Continue from a train-only checkpoint; epoch zero remains eligible")
    parser.add_argument("--self-paced", action="store_true",
                        help="Train on the highest true-vs-roster-margin train frames")
    parser.add_argument("--skip-test", action="store_true",
                        help="Tune on validation without loading or evaluating test images")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Tracklets per training batch")
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 0 or min(args.frames, args.batch_size, args.eval_batch_size) < 1:
        parser.error("epochs must be nonnegative; frames and batch sizes must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    manifest = DATA / "manifest.jsonl"
    all_rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    train_rows = [row for row in all_rows
                  if row["split"] == "train" and row["domain"] == "query"]
    val_rows = [row for row in all_rows
                if row["split"] == "val" and row["domain"] == "query"]

    model = ImageNumberModel(pretrained=args.initial_checkpoint is None).to(device)
    if args.initial_checkpoint:
        initial = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=True)
        if (initial.get("backbone") != BACKBONE or
                initial.get("manifest_sha256") != digest_file(manifest)):
            raise ValueError("Initial checkpoint does not match the backbone/manifest")
        model.load_state_dict(initial["state_dict"])
    head_parameters = (
        list(model.digits.parameters()) + list(model.length.parameters()) + [model.position])
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.backbone_lr},
        {"params": head_parameters, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    selected_rows = (select_training_frames(
        model, train_rows, device, args.eval_batch_size, args.workers, args.frames)
        if args.self_paced else None)
    loader = DataLoader(
        TrainingTracklets(train_rows, args.frames, selected_rows), batch_size=args.batch_size,
        shuffle=True, num_workers=args.workers, persistent_workers=args.workers > 0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs))
    weights = class_weights(train_rows, device)
    initial_items = evaluate(model, val_rows, device, args.eval_batch_size, args.workers)
    initial_metrics = summary(initial_items)
    initial_key = (initial_metrics["roster_rank1"], initial_metrics["roster_mrr"],
                   initial_metrics["raw_rank1"], initial_metrics["raw_mrr"], 0)
    best = {"key": initial_key, "epoch": 0,
            "state": copy.deepcopy(model.state_dict()), "metrics": initial_metrics}
    history = [{"epoch": 0, "loss": None, **initial_metrics}]
    print(json.dumps(history[0]), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for images, targets in loader:
            batch, frames = images.shape[:2]
            images = images.reshape(batch * frames, *images.shape[2:]).to(device)
            targets = targets.to(device)
            scores = number_scores(model(images)).reshape(batch, frames, 99)
            pooled = torch.logsumexp(scores, dim=1) - math.log(frames)
            loss = F.cross_entropy(pooled, targets, weight=weights, label_smoothing=0.01)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach()) * batch
        scheduler.step()
        items = evaluate(model, val_rows, device, args.eval_batch_size, args.workers)
        metrics = summary(items)
        record = {"epoch": epoch, "loss": running / len(loader.dataset), **metrics}
        history.append(record)
        key = (metrics["roster_rank1"], metrics["roster_mrr"],
               metrics["raw_rank1"], metrics["raw_mrr"], -epoch)
        if best is None or key > best["key"]:
            best = {"key": key, "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict()), "metrics": metrics}
        print(json.dumps(record), flush=True)

    model.load_state_dict(best["state"])
    validation_items = evaluate(model, val_rows, device, args.eval_batch_size, args.workers)
    threshold = choose_threshold(validation_items)
    test_report = None
    if not args.skip_test:
        # Test images are intentionally first loaded after all choices above are frozen.
        test_rows = [row for row in all_rows
                     if row["split"] == "test" and row["domain"] == "query"]
        test_items = evaluate(model, test_rows, device, args.eval_batch_size, args.workers)
        test_confirmation = apply_threshold(test_items, threshold["threshold"])
        test_report = {
            "metrics": summary(test_items),
            "confirmation": test_confirmation,
            "absent_train_numbers": sorted(
                {item["truth"] for item in test_items} -
                {number_label(row.get("number")) for row in train_rows}),
        }

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.checkpoint, lambda path: torch.save({
        "state_dict": model.cpu().state_dict(),
        "backbone": BACKBONE,
        "epoch": best["epoch"],
        "seed": args.seed,
        "manifest_sha256": digest_file(manifest),
        "preprocess": "torso_1/6_to_2/3_resize_224_imagenet_v1",
    }, path))
    report = {
        "protocol": (
            "ImageNet initialization; train-split fitting only; epoch and zero-observed-error "
            "threshold selected on validation; test images loaded once after freezing choices."),
        "manifest_sha256": digest_file(manifest),
        "backbone": BACKBONE,
        "device": str(device),
        "seed": args.seed,
        "frames_per_train_tracklet": args.frames,
        "self_paced_frame_selection": args.self_paced,
        "initial_checkpoint": str(args.initial_checkpoint) if args.initial_checkpoint else None,
        "selected_epoch": best["epoch"],
        "history": history,
        "validation": {"metrics": summary(validation_items), "confirmation": threshold},
        "test": test_report,
        "checkpoint": str(args.checkpoint),
    }
    atomic_json(args.output, report)
    print(json.dumps({"selected_epoch": best["epoch"],
                      "validation": report["validation"],
                      "test": report["test"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
