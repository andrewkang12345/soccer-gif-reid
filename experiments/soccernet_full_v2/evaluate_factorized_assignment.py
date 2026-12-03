"""Evaluate separate photo/number scores for complete-tracklet assignment.

The ordinary ranker compares each crop with one normalized photo+number prototype.  This
ablation keeps that ranker unchanged and tests whether complete-roster assignment benefits from
pooling a weighted sum of photo and number cosine scores instead.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import atomic_json, digest_file

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import linear_assignment, sinkhorn_scores
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .views import fuse_global_local


PHOTO_WEIGHTS = tuple(float(value) for value in np.round(np.arange(0, 1.01, 0.05), 2))


def prepare(loaded, local_query, local_reference):
    query, references, anchors, query_rows, reference_rows = loaded
    query = fuse_global_local(query, local_query, 0.4)
    references = fuse_global_local(references, local_reference, 0.4)
    reference_indices = defaultdict(list)
    for index, row in enumerate(reference_rows):
        reference_indices[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in reference_indices.items()}
    numbers = {}
    games = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(query_rows):
        numbers.setdefault(row["pid"], number_label(row.get("number")))
        if row["pid"] in photos:
            games[row["game"]][row["pid"]].append(index)
    return query, anchors, photos, numbers, games


def evaluate(prepared, photo_weight, factorized):
    query, anchors, photos, numbers, games = prepared
    ranks, assignment_hits, players, game_labels = [], [], [], []
    for game, groups in sorted(games.items()):
        roster = sorted(groups)
        photo_prototypes = torch.stack([photos[pid] for pid in roster])
        number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
        if not factorized:
            prototypes = F.normalize(
                photo_weight * photo_prototypes +
                (1 - photo_weight) * number_prototypes, dim=1)
        score_rows, truths = [], []
        for pid, indices in sorted(groups.items()):
            frames = query[indices]
            if factorized:
                frame_scores = (
                    photo_weight * (frames @ photo_prototypes.T) +
                    (1 - photo_weight) * (frames @ number_prototypes.T))
            else:
                frame_scores = frames @ prototypes.T
            frame_weights = torch.softmax(10 * frame_scores, dim=0)
            score_rows.append((frame_weights * frame_scores).sum(0))
            truths.append(roster.index(pid))
            players.append(pid)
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


def public(result):
    return {key: value for key, value in result.items() if key != "detail"}


def assignment_interval(before, after, labels, draws, seed):
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[str(label)].append(index)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    differences = np.empty(draws)
    for draw in range(draws):
        selected = rng.integers(0, len(keys), len(keys))
        indices = np.concatenate([groups[keys[index]] for index in selected])
        differences[draw] = after[indices].mean() - before[indices].mean()
    return {
        "difference": float(after.mean() - before.mean()),
        "ci95": [float(value) for value in np.quantile(differences, (0.025, 0.975))],
        "clusters": len(keys),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/factorized_assignment_ablation.json"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("Bootstrap draws must be positive")

    rows = [json.loads(line) for line in
            (DATA / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    prepared = {}
    for split in ("val", "test"):
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        local_query = torch.load(
            args.local_cache / f"{split}_query.pt", map_location="cpu",
            weights_only=True)["features"].float()
        local_reference = torch.load(
            args.local_cache / f"{split}_reference.pt", map_location="cpu",
            weights_only=True)["features"].float()
        prepared[split] = prepare(loaded, local_query, local_reference)

    baseline_validation = evaluate(prepared["val"], 0.4, factorized=False)
    validation = {weight: evaluate(prepared["val"], weight, factorized=True)
                  for weight in PHOTO_WEIGHTS}
    chosen = max(PHOTO_WEIGHTS, key=lambda weight: (
        validation[weight]["assignment_rank1"], validation[weight]["MRR"],
        validation[weight]["rank1"], -abs(weight - 0.4)))
    baseline_test = evaluate(prepared["test"], 0.4, factorized=False)
    factorized_test = evaluate(prepared["test"], chosen, factorized=True)
    before = baseline_test["detail"]
    after = factorized_test["detail"]
    report = {
        "selection": (
            "Factorized photo weight selected on validation assignment Rank-1, then MRR and "
            "independent Rank-1; test scored once."),
        "policy": (
            "Keep normalized-prototype scores for independent ranking; use factorized scores "
            "only for complete-tracklet Sinkhorn and Hungarian assignment."),
        "checkpoint": str(args.run / "best.pt"),
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "feature_cache": str(args.feature_cache),
        "local_cache": str(args.local_cache),
        "bootstrap_draws": args.bootstrap,
        "weights": PHOTO_WEIGHTS,
        "chosen_photo_weight": chosen,
        "validation": {
            "baseline_normalized_prototype": public(baseline_validation),
            "factorized_sweep": {str(weight): public(result)
                                 for weight, result in validation.items()},
        },
        "test": {
            "baseline_normalized_prototype": public(baseline_test),
            "factorized_scores": public(factorized_test),
            "assignment_only_policy": {
                **{key: public(baseline_test)[key]
                   for key in ("rank1", "top3", "MRR", "median_rank", "units")},
                "assignment_rank1": factorized_test["assignment_rank1"],
            },
        },
        "assignment_clustered_intervals": {
            "players": assignment_interval(
                before["assignment_hits"], after["assignment_hits"], before["players"],
                args.bootstrap, args.seed),
            "games": assignment_interval(
                before["assignment_hits"], after["assignment_hits"], before["games"],
                args.bootstrap, args.seed + 1),
        },
        "recipe": {
            "local_feature_weight": 0.4,
            "independent_photo_weight": 0.4,
            "factorized_assignment_photo_weight": chosen,
            "score_pool_temperature": 10,
            "score_normalization": "sinkhorn40x20",
            "assignment": "Hungarian",
        },
        "caveats": [
            "This policy is valid only for complete tracklet batches with at most one tracklet per identity.",
            "The player- and match-cluster confidence intervals should be considered before deployment.",
            "The test split was reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
