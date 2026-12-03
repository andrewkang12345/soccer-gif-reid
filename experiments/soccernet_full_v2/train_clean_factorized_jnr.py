"""Train a split-clean, digit-factorized jersey-number head on cached query features.

The head is trained only on the official train split. Architecture, epoch, and the
high-precision confirmation threshold are selected on validation; test is evaluated
once after selection. Factoring a number into length/tens/ones lets the head score
numbers that are absent as complete labels from the train split.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from soccer_gif_reid.common import atomic_json, default_device, digest_file

from .adaptive_fusion import load_cached
from .metadata import DATA, ROOT
from .numbers import label as number_label


NUMBERS = torch.arange(1, 100)


class FactorizedNumberHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        if hidden_dim:
            self.trunk = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            output_dim = hidden_dim
        else:
            self.trunk = nn.Identity()
            output_dim = input_dim
        self.length = nn.Linear(output_dim, 2)
        self.tens = nn.Linear(output_dim, 10)
        self.ones = nn.Linear(output_dim, 10)

    def forward(self, features):
        hidden = self.trunk(features)
        return self.length(hidden), self.tens(hidden), self.ones(hidden)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def targets(rows):
    values = torch.tensor([number_label(row.get("number")) for row in rows])
    if bool(((values < 1) | (values > 99)).any()):
        raise ValueError("Factorized JNR requires every query number to be in [1, 99]")
    return values, (values >= 10).long(), values // 10, values % 10


def tracklet_weights(rows):
    counts = Counter((row["game"], row["pid"]) for row in rows)
    weights = torch.tensor([1 / counts[(row["game"], row["pid"])] for row in rows])
    return weights / weights.mean()


def digit_class_weights(rows, device):
    """Inverse-sqrt weights from unique train tracklets, not correlated frames."""
    by_tracklet = {}
    for row in rows:
        by_tracklet.setdefault((row["game"], row["pid"]), number_label(row.get("number")))
    values = list(by_tracklet.values())

    def make(classes, count):
        frequencies = torch.bincount(torch.tensor(classes), minlength=count).float()
        weights = torch.zeros_like(frequencies)
        seen = frequencies > 0
        weights[seen] = frequencies[seen].rsqrt()
        weights[seen] /= weights[seen].mean()
        return weights.to(device)

    return {
        "length": make([int(value >= 10) for value in values], 2),
        "tens": make([value // 10 for value in values if value >= 10], 10),
        "ones": make([value % 10 for value in values], 10),
    }


def load_local_features(cache, split, query_rows, checkpoint_sha256):
    saved = torch.load(cache / f"{split}_query.pt", map_location="cpu", weights_only=True)
    if saved.get("paths") != [row["path"] for row in query_rows]:
        raise ValueError(f"{split} local feature paths do not match the manifest")
    fingerprint = saved.get("fingerprint", {})
    if fingerprint.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError(f"{split} local features do not match the checkpoint")
    if not str(fingerprint.get("preprocess", "")).startswith("upper_"):
        raise ValueError(f"{split} cache is not an upper-body feature cache")
    return F.normalize(saved["features"].float(), dim=-1)


def number_log_scores(outputs):
    length, tens, ones = (F.log_softmax(value, dim=-1) for value in outputs)
    numbers = NUMBERS.to(length.device)
    is_double = (numbers >= 10).long()
    tens_digits = numbers // 10
    ones_digits = numbers % 10
    scores = length[:, is_double] + ones[:, ones_digits]
    scores = scores + tens[:, tens_digits] * is_double
    return scores


def aggregate_tracklets(model, features, rows, device, include_scores=False):
    model.eval()
    with torch.inference_mode():
        outputs = model(features.to(device))
        frame_scores = number_log_scores(outputs).cpu()
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[(row["game"], row["pid"])].append(index)
    roster = defaultdict(set)
    for row in rows:
        roster[row["game"]].add(number_label(row.get("number")))

    result = []
    for (game, pid), indices in sorted(grouped.items()):
        score = torch.logsumexp(frame_scores[indices], dim=0) - np.log(len(indices))
        truth = number_label(rows[indices[0]].get("number"))
        raw_order = torch.argsort(score, descending=True, stable=True) + 1
        allowed = sorted(roster[game])
        allowed_scores = score[torch.tensor(allowed) - 1]
        order = torch.argsort(allowed_scores, descending=True, stable=True)
        prediction = allowed[int(order[0])]
        top = allowed_scores[order[:2]]
        margin = float(top[0] - top[1]) if len(top) > 1 else float("inf")
        item = {
            "game": game,
            "pid": pid,
            "truth": truth,
            "prediction": prediction,
            "correct": prediction == truth,
            "margin": margin,
            "raw_rank": 1 + int(torch.where(raw_order == truth)[0][0]),
            "roster_rank": 1 + int(
                torch.where(torch.tensor(allowed)[order] == truth)[0][0]),
            "frames": len(indices),
        }
        if include_scores:
            item["number_scores"] = score.tolist()
        result.append(item)
    return result


def summary(items):
    raw_ranks = np.asarray([item["raw_rank"] for item in items])
    roster_ranks = np.asarray([item["roster_rank"] for item in items])
    return {
        "tracklets": len(items),
        "raw_rank1": float(np.mean(raw_ranks == 1)),
        "raw_mrr": float(np.mean(1 / raw_ranks)),
        "roster_rank1": float(np.mean(roster_ranks == 1)),
        "roster_mrr": float(np.mean(1 / roster_ranks)),
    }


def choose_threshold(items):
    """Maximize validation coverage subject to zero observed false confirmations."""
    incorrect = [item["margin"] for item in items if not item["correct"]]
    threshold = float(np.nextafter(max(incorrect), np.inf)) if incorrect else float("-inf")
    confirmed = [item for item in items if item["margin"] >= threshold]
    return {
        "threshold": threshold,
        "confirmed": len(confirmed),
        "coverage": len(confirmed) / len(items),
        "precision": (sum(item["correct"] for item in confirmed) / len(confirmed)
                      if confirmed else None),
    }


def apply_threshold(items, threshold):
    confirmed = [item for item in items if item["margin"] >= threshold]
    return {
        "confirmed": len(confirmed),
        "coverage": len(confirmed) / len(items),
        "precision": (sum(item["correct"] for item in confirmed) / len(confirmed)
                      if confirmed else None),
        "errors": [item for item in confirmed if not item["correct"]],
    }


def train_candidate(config, train, validation, device, args):
    train_features, train_rows = train
    val_features, val_rows = validation
    seed_everything(args.seed)
    model = FactorizedNumberHead(
        train_features.shape[1], config["hidden_dim"], config["dropout"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=args.weight_decay)
    values, lengths, tens, ones = targets(train_rows)
    weights = tracklet_weights(train_rows)
    dataset = TensorDataset(train_features, values, lengths, tens, ones, weights)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
        num_workers=0)
    class_weights = digit_class_weights(train_rows, device)
    best = None
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for features, _, length, ten, one, sample_weight in loader:
            features = features.to(device)
            length, ten, one = length.to(device), ten.to(device), one.to(device)
            sample_weight = sample_weight.to(device)
            outputs = model(features)
            length_loss = F.cross_entropy(
                outputs[0], length, weight=class_weights["length"], reduction="none")
            one_loss = F.cross_entropy(
                outputs[2], one, weight=class_weights["ones"], reduction="none")
            ten_loss = F.cross_entropy(
                outputs[1], ten, weight=class_weights["tens"], reduction="none")
            ten_mask = (length == 1).float()
            loss = (sample_weight * (length_loss + one_loss + ten_mask * ten_loss)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(features)

        items = aggregate_tracklets(model, val_features, val_rows, device)
        metrics = summary(items)
        key = (metrics["roster_rank1"], metrics["roster_mrr"],
               metrics["raw_rank1"], metrics["raw_mrr"], -epoch)
        history.append({"epoch": epoch, "loss": total_loss / len(dataset), **metrics})
        if best is None or key > best["key"]:
            best = {"key": key, "epoch": epoch, "state": copy.deepcopy(model.state_dict()),
                    "metrics": metrics}
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best["state"])
    best["history"] = history
    return model, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/clean_factorized_jnr.json"))
    parser.add_argument("--checkpoint", type=Path, default=(
        ROOT / "runs/soccernet_full_v8/clean_factorized_jnr.pt"))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error("epochs, patience, and batch size must be positive")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    loaded = {split: load_cached(args.run, args.feature_cache, split, rows)
              for split in ("train", "val", "test")}
    local_features = {
        split: load_local_features(
            args.local_feature_cache, split, loaded[split][3],
            loaded[split][-1]["checkpoint_sha256"])
        for split in ("train", "val", "test")
    }
    feature_sets = {
        "global": {
            split: (value[0], value[3]) for split, value in loaded.items()
        },
        "upper_body": {
            split: (local_features[split], loaded[split][3])
            for split in ("train", "val", "test")
        },
        "global_upper_concat": {
            split: (torch.cat((loaded[split][0], local_features[split]), dim=1),
                    loaded[split][3])
            for split in ("train", "val", "test")
        },
    }
    device = torch.device(args.device)
    candidates = [
        {"hidden_dim": 0, "dropout": 0.0, "learning_rate": 3e-3},
        {"hidden_dim": 256, "dropout": 0.1, "learning_rate": 1e-3},
        {"hidden_dim": 512, "dropout": 0.2, "learning_rate": 1e-3},
    ]
    trained = []
    for feature_mode, datasets in feature_sets.items():
        for config in candidates:
            model, best = train_candidate(
                config, datasets["train"], datasets["val"], device, args)
            trained.append((feature_mode, config, model, best))
            print(feature_mode, config, "epoch", best["epoch"], best["metrics"], flush=True)

    feature_mode, config, model, best = max(trained, key=lambda item: item[3]["key"])
    datasets = feature_sets[feature_mode]
    validation_items = aggregate_tracklets(model, *datasets["val"], device)
    threshold = choose_threshold(validation_items)
    # Test remains untouched until architecture, epoch, and threshold are frozen above.
    test_items = aggregate_tracklets(model, *datasets["test"], device)
    test_confirmation = apply_threshold(test_items, threshold["threshold"])

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.cpu().state_dict(),
        "input_dim": datasets["train"][0].shape[1],
        "feature_mode": feature_mode,
        "config": config,
        "seed": args.seed,
        "manifest_sha256": digest_file(manifest),
        "feature_checkpoint_sha256": loaded["train"][-1]["checkpoint_sha256"],
    }, args.checkpoint)
    report = {
        "protocol": (
            "Train-only fitting; architecture/epoch/threshold selected on validation; "
            "test evaluated once after freezing all choices."),
        "manifest_sha256": digest_file(manifest),
        "feature_cache": str(args.feature_cache),
        "local_feature_cache": str(args.local_feature_cache),
        "feature_checkpoint_sha256": loaded["train"][-1]["checkpoint_sha256"],
        "device": str(device),
        "seed": args.seed,
        "selected": {"feature_mode": feature_mode, "config": config,
                     "epoch": best["epoch"]},
        "candidates": [
            {"feature_mode": mode, "config": candidate,
             "best_epoch": result["epoch"],
             "validation": result["metrics"]}
            for mode, candidate, _, result in trained
        ],
        "validation": {
            "metrics": summary(validation_items),
            "confirmation": threshold,
        },
        "test": {
            "metrics": summary(test_items),
            "confirmation": test_confirmation,
            "absent_train_numbers": sorted(
                {item["truth"] for item in test_items} -
                {number_label(row.get("number")) for row in datasets["train"][1]}),
        },
        "checkpoint": str(args.checkpoint),
    }
    atomic_json(args.output, report)
    print(json.dumps(report["selected"], indent=2))
    print(json.dumps(report["validation"], indent=2))
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
