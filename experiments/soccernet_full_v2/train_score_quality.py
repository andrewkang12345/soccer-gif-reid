"""Learn a frame-quality bias for the deployed identity-conditioned score pool.

For candidate identity ``j``, deployment pools frame scores with
``softmax(10 * similarity[t, j])``.  This experiment adds one candidate-independent
quality logit per frame.  The encoder, number adapter, prototypes and score
normalization stay frozen; only a small MLP is trained on train matches.  Epoch
selection uses validation MRR and test is evaluated once afterward.
"""

import argparse
import copy
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.ap3d_no_quality_v2.evaluate import load_model
from soccer_gif_reid.common import atomic_json, atomic_write, digest_file

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import linear_assignment, sinkhorn_scores
from .metadata import DATA, ROOT
from .number_channel import cached
from .numbers import label as number_label
from .views import UPPER_BODY_FRACTION, fuse_global_local


QUALITY_SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


class ScoreQualityHead(nn.Module):
    """Candidate-independent frame logit added to identity-conditioned pooling."""

    def __init__(self, dim=768, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, frames):
        return self.net(frames).squeeze(-1)


def ensure_train_cache(run, feature_cache, rows, device, batch_size):
    targets = [feature_cache / "train_query.pt", feature_cache / "train_reference.pt"]
    if all(path.is_file() for path in targets):
        return
    model, _ = load_model(run / "best.pt", device)
    fingerprint = {
        "checkpoint_sha256": digest_file(run / "best.pt"),
        "device_type": torch.device(device).type,
        "preprocess": "letterbox_clip_224_v1",
    }
    for domain, path in zip(("query", "reference"), targets):
        selected = [row for row in rows
                    if row["split"] == "train" and row["domain"] == domain]
        cached(model, selected, path, fingerprint, device, workers=0, batch=batch_size)


def ensure_local_cache(run, local_cache, rows, device, batch_size):
    from .evaluate_global_local import cached_upper
    required = [local_cache / f"{split}_{domain}.pt"
                for split in ("train", "val", "test")
                for domain in ("query", "reference")]
    if all(path.is_file() for path in required):
        return
    model, _ = load_model(run / "best.pt", device)
    manifest = DATA / "manifest.jsonl"
    fingerprint = {
        "checkpoint_sha256": digest_file(run / "best.pt"),
        "device_type": torch.device(device).type,
        "preprocess": f"upper_{UPPER_BODY_FRACTION:g}_letterbox_clip_224_v1",
        "manifest_sha256": digest_file(manifest),
    }
    for split in ("train", "val", "test"):
        for domain in ("query", "reference"):
            selected = [row for row in rows
                        if row["split"] == split and row["domain"] == domain]
            paths = [row["path"] for row in selected]
            cached_upper(model, paths, local_cache / f"{split}_{domain}.pt",
                         fingerprint, device, batch_size)


def add_local_views(loaded, local_cache, split, weight):
    query, references, anchors, query_rows, reference_rows = loaded
    local_query = torch.load(
        local_cache / f"{split}_query.pt", map_location="cpu", weights_only=True)
    local_references = torch.load(
        local_cache / f"{split}_reference.pt", map_location="cpu", weights_only=True)
    if local_query["paths"] != [row["path"] for row in query_rows]:
        raise ValueError(f"{split} local query cache paths do not match the manifest")
    if local_references["paths"] != [row["path"] for row in reference_rows]:
        raise ValueError(f"{split} local reference cache paths do not match the manifest")
    return (fuse_global_local(query, local_query["features"].float(), weight),
            fuse_global_local(references, local_references["features"].float(), weight),
            anchors, query_rows, reference_rows)


def prepare(loaded):
    query, references, anchors, query_rows, reference_rows = loaded
    by_identity = defaultdict(list)
    for index, row in enumerate(reference_rows):
        by_identity[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in by_identity.items()}
    numbers = {}
    for row in query_rows:
        numbers.setdefault(row["pid"], number_label(row.get("number")))
    by_game = defaultdict(list)
    for index, row in enumerate(query_rows):
        by_game[row["game"]].append(index)

    games = []
    for game, indices in sorted(by_game.items()):
        roster = sorted({query_rows[index]["pid"] for index in indices
                         if query_rows[index]["pid"] in photos and
                         numbers.get(query_rows[index]["pid"], -1) >= 0})
        if len(roster) < 2:
            continue
        prototypes = torch.stack([
            F.normalize(0.4 * photos[pid] + 0.6 * anchors[numbers[pid]], dim=0)
            for pid in roster
        ])
        grouped = defaultdict(list)
        for index in indices:
            if query_rows[index]["pid"] in roster:
                grouped[query_rows[index]["pid"]].append(index)
        groups = [(query[group], roster.index(pid), pid)
                  for pid, group in sorted(grouped.items())]
        games.append((game, prototypes, groups))
    return games


@torch.inference_mode()
def evaluate(head, games, quality_scale=1.0):
    head.eval()
    ranks, assignment_hits, players, game_labels = [], [], [], []
    for game, prototypes, groups in games:
        score_rows, truths = [], []
        for frames, truth, player in groups:
            frame_scores = frames @ prototypes.T
            quality = head(frames)
            weights = torch.softmax(
                10 * frame_scores + quality_scale * quality[:, None], dim=0)
            score_rows.append((weights * frame_scores).sum(0))
            truths.append(truth)
            players.append(player)
            game_labels.append(game)
        scores = sinkhorn_scores(torch.stack(score_rows).numpy(), 40, 20)
        assignment = linear_assignment(-scores)
        for row, truth in enumerate(truths):
            order = np.argsort(-scores[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            assignment_hits.append(assignment[row] == truth)
    return {
        **metrics(ranks),
        "assignment_rank1": float(np.mean(assignment_hits)),
        "detail": {
            "ranks": np.asarray(ranks),
            "assignment_hits": np.asarray(assignment_hits, dtype=float),
            "players": np.asarray(players),
            "games": np.asarray(game_labels),
        },
    }


def public_metrics(result):
    return {key: value for key, value in result.items() if key != "detail"}


def clustered_interval(before, after, labels, statistic, draws=5000, seed=42):
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[str(label)].append(index)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(draws):
        selected = rng.integers(0, len(keys), len(keys))
        indices = np.concatenate([groups[keys[index]] for index in selected])
        differences.append(float(statistic(after[indices]) - statistic(before[indices])))
    point = float(statistic(after) - statistic(before))
    return {"difference": point,
            "ci95": [float(np.quantile(differences, 0.025)),
                     float(np.quantile(differences, 0.975))],
            "clusters": len(keys)}


def comparisons(baseline, learned):
    before, after = baseline["detail"], learned["detail"]
    result = {}
    for cluster in ("players", "games"):
        labels = before[cluster]
        result[cluster] = {
            "rank1": clustered_interval(
                before["ranks"], after["ranks"], labels,
                lambda ranks: np.mean(ranks == 1)),
            "MRR": clustered_interval(
                before["ranks"], after["ranks"], labels,
                lambda ranks: np.mean(1 / ranks)),
            "assignment_rank1": clustered_interval(
                before["assignment_hits"], after["assignment_hits"], labels,
                np.mean),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--head", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/score_quality_head.pt")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/soccernet_full_v2/score_quality_ablation.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--regularization", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--local-weight", type=float, default=0.0)
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.regularization < 0:
        parser.error("epochs/lr must be positive and regularization nonnegative")
    if not 0 <= args.local_weight <= 1:
        parser.error("local-weight must be in [0, 1]")

    rows = [json.loads(line) for line in
            (DATA / "manifest.jsonl").read_text().splitlines()]
    validation_cache = torch.load(
        args.feature_cache / "val_query.pt", map_location="cpu", weights_only=True)
    device = validation_cache.get("fingerprint", {}).get("device_type")
    if device is None:
        raise ValueError("Feature cache has no device fingerprint")
    ensure_train_cache(args.run, args.feature_cache, rows, device, args.batch_size)
    loaded = {split: load_cached(args.run, args.feature_cache, split, rows)[:-1]
              for split in ("train", "val", "test")}
    if args.local_weight:
        ensure_local_cache(args.run, args.local_cache, rows, device, args.batch_size)
        loaded = {split: add_local_views(value, args.local_cache, split,
                                         args.local_weight)
                  for split, value in loaded.items()}
    games = {split: prepare(value) for split, value in loaded.items()}

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    head = ScoreQualityHead()
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.lr, weight_decay=args.regularization)
    baseline_validation = evaluate(head, games["val"], quality_scale=0)
    baseline_test = evaluate(head, games["test"], quality_scale=0)
    history = []
    best_key = (-1.0, -1.0, -1.0)
    best_state, best_epoch, best_scale = None, None, None
    for epoch in range(args.epochs):
        head.train()
        order = list(range(len(games["train"])))
        random.Random(args.seed + epoch).shuffle(order)
        total = 0.0
        for index in order:
            _, prototypes, groups = games["train"][index]
            score_rows, truths, penalties = [], [], []
            for frames, truth, _ in groups:
                frame_scores = frames @ prototypes.T
                quality = head(frames)
                centered = quality - quality.mean()
                weights = torch.softmax(10 * frame_scores + centered[:, None], dim=0)
                score_rows.append((weights * frame_scores).sum(0))
                truths.append(truth)
                penalties.append(centered.square().mean())
            loss = F.cross_entropy(25 * torch.stack(score_rows), torch.tensor(truths))
            loss = loss + args.regularization * torch.stack(penalties).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5)
            optimizer.step()
            total += float(loss.detach())
        scale_results = [(scale, evaluate(head, games["val"], scale))
                         for scale in QUALITY_SCALES]
        scale, validation = max(scale_results, key=lambda item: (
            item[1]["MRR"], item[1]["rank1"], item[1]["assignment_rank1"],
            -abs(item[0] - 1)))
        record = {"epoch": epoch + 1, "loss": total / len(order),
                  "quality_scale": scale, **public_metrics(validation)}
        history.append(record)
        key = (validation["MRR"], validation["rank1"],
               validation["assignment_rank1"])
        if key > best_key:
            best_key = key
            best_state = copy.deepcopy(head.state_dict())
            best_epoch = epoch + 1
            best_scale = scale
        print(f"epoch {epoch + 1} loss {record['loss']:.4f} "
              f"val R1 {100 * validation['rank1']:.2f}% "
              f"MRR {100 * validation['MRR']:.2f}% scale {scale:g}", flush=True)

    head.load_state_dict(best_state)
    selected_validation = evaluate(head, games["val"], best_scale)
    selected_test = evaluate(head, games["test"], best_scale)
    config = {"epochs": args.epochs, "lr": args.lr,
              "regularization": args.regularization, "seed": args.seed,
              "score_pool_temperature": 10, "sinkhorn": "40x20",
              "photo_weight": 0.4, "quality_scales": QUALITY_SCALES,
              "local_feature_weight": args.local_weight,
              "best_epoch": best_epoch, "quality_scale": best_scale}
    args.head.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.head, lambda path: torch.save({
        "head": head.state_dict(), "config": config,
        "validation": public_metrics(selected_validation)}, path))
    report = {
        "selection": "Head epoch selected on validation MRR; test scored once.",
        "checkpoint": str(args.run / "best.pt"),
        "head": str(args.head),
        "config": config,
        "data": {split: {"matches": len(value),
                          "tracklets": sum(len(game[2]) for game in value)}
                 for split, value in games.items()},
        "validation": {"baseline": public_metrics(baseline_validation),
                       "learned": public_metrics(selected_validation)},
        "test": {"baseline": public_metrics(baseline_test),
                 "learned": public_metrics(selected_test),
                 "clustered_intervals": comparisons(baseline_test, selected_test)},
        "history": history,
        "caveats": [
            "The test split was reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
            "A learned bias is optional unless its gain transfers to a new labelled match.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({"best_epoch": best_epoch,
                      "validation": report["validation"],
                      "test": report["test"]}, indent=2))


if __name__ == "__main__":
    main()
