"""Test confidence-adaptive photo/number fusion without tuning on test.

The fixed v8 rule gives every observation the same photo weight. This experiment uses
the margin between the two best roster-number anchors as a legibility signal: confident
observations may use more number evidence, while ambiguous ones stay closer to photos.
Both weights and the margin threshold are selected on validation MRR and then frozen.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import atomic_json, digest_file
from .metadata import DATA, ROOT
from .numbers import label as number_label


# The original number-channel report used 0.1 increments. A validation-only refinement found
# a stable crop optimum between two grid points, so experiments use 0.05 without changing the
# checkpoint or any default inference setting.
ALPHAS = tuple(float(x) for x in np.round(np.arange(0, 1.001, 0.05), 2))
FRAME_WEIGHT_BETAS = (0, 2, 5, 10, 20, 40, 80, 160)


def metrics(ranks):
    ranks = np.asarray(ranks)
    return {
        "rank1": float(np.mean(ranks == 1)),
        "top3": float(np.mean(ranks <= 3)),
        "MRR": float(np.mean(1 / ranks)),
        "median_rank": int(np.median(ranks)),
        "units": len(ranks),
    }


def load_cached(run, cache, split, rows):
    query_rows = [r for r in rows if r["split"] == split and r["domain"] == "query"]
    reference_rows = [r for r in rows if r["split"] == split and r["domain"] == "reference"]
    query = torch.load(cache / f"{split}_query.pt", map_location="cpu", weights_only=True)
    reference = torch.load(cache / f"{split}_reference.pt", map_location="cpu", weights_only=True)
    adapter = torch.load(cache / "adapter.pt", map_location="cpu", weights_only=True)
    expected = {
        "checkpoint_sha256": digest_file(run / "best.pt"),
        "device_type": query.get("fingerprint", {}).get("device_type"),
        "preprocess": "letterbox_clip_224_v1",
    }
    if expected["device_type"] is None:
        raise ValueError("Feature cache has no device fingerprint; regenerate it with number_channel.py")
    for name, saved in (("query", query), ("reference", reference), ("adapter", adapter)):
        if saved.get("fingerprint") != expected:
            raise ValueError(f"{split} {name} cache fingerprint does not match the checkpoint/device")
    if query["paths"] != [r["path"] for r in query_rows]:
        raise ValueError(f"{split} query cache paths do not match the manifest")
    if reference["paths"] != [r["path"] for r in reference_rows]:
        raise ValueError(f"{split} reference cache paths do not match the manifest")
    return (F.normalize(query["features"].float(), dim=-1),
            F.normalize(reference["features"].float(), dim=-1),
            F.normalize(adapter["adapted_anchors"].float(), dim=-1),
            query_rows, reference_rows, expected)


def observations(query, references, anchors, query_rows, reference_rows, tracklet=False):
    by_identity = defaultdict(list)
    for index, row in enumerate(reference_rows):
        by_identity[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in by_identity.items()}
    numbers = {}
    for row in query_rows:
        value = number_label(row.get("number"))
        if row["pid"] in numbers and numbers[row["pid"]] != value:
            raise ValueError(f"Conflicting roster numbers for {row['pid']}")
        numbers[row["pid"]] = value

    by_game = defaultdict(list)
    for index, row in enumerate(query_rows):
        by_game[row["game"]].append(index)
    ranks = {alpha: [] for alpha in ALPHAS}
    margins, pids = [], []
    for game, indices in sorted(by_game.items()):
        roster = sorted({query_rows[i]["pid"] for i in indices if query_rows[i]["pid"] in photos})
        if len(roster) < 2:
            continue
        roster_numbers = sorted({numbers[pid] for pid in roster if numbers[pid] >= 0})
        if tracklet:
            grouped = defaultdict(list)
            for index in indices:
                grouped[query_rows[index]["pid"]].append(index)
            units = [(pid, F.normalize(query[group].mean(0), dim=0))
                     for pid, group in sorted(grouped.items()) if pid in photos]
        else:
            units = [(query_rows[index]["pid"], query[index]) for index in indices
                     if query_rows[index]["pid"] in photos]
        for truth, embedding in units:
            number_scores = embedding @ anchors[roster_numbers].T
            top = torch.topk(number_scores, min(2, len(number_scores))).values
            margins.append(float(top[0] - top[1]) if len(top) > 1 else float("inf"))
            pids.append(truth)
            truth_index = roster.index(truth)
            for alpha in ALPHAS:
                prototypes = []
                for pid in roster:
                    anchor = anchors[numbers[pid]] if numbers[pid] >= 0 else torch.zeros_like(photos[pid])
                    prototypes.append(F.normalize(alpha * photos[pid] + (1 - alpha) * anchor, dim=0))
                order = torch.argsort(torch.stack(prototypes) @ embedding,
                                      descending=True, stable=True).tolist()
                ranks[alpha].append(1 + order.index(truth_index))
    return {
        "ranks": {alpha: np.asarray(values) for alpha, values in ranks.items()},
        "number_margin": np.asarray(margins),
        "pid": np.asarray(pids),
    }


def number_weighted_tracklet_ranks(query, references, anchors, query_rows, reference_rows,
                                   beta, alpha):
    """Aggregate frames using softmax weights over roster-number score margins."""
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
    ranks, pids = [], []
    for game, indices in sorted(by_game.items()):
        roster = sorted({query_rows[index]["pid"] for index in indices
                         if query_rows[index]["pid"] in photos})
        roster_numbers = sorted({numbers[pid] for pid in roster if numbers[pid] >= 0})
        prototypes = torch.stack([
            F.normalize(alpha * photos[pid] + (1 - alpha) * anchors[numbers[pid]], dim=0)
            for pid in roster
        ])
        grouped = defaultdict(list)
        for index in indices:
            grouped[query_rows[index]["pid"]].append(index)
        for truth, group in sorted(grouped.items()):
            frames = query[group]
            number_scores = frames @ anchors[roster_numbers].T
            top = torch.topk(number_scores, min(2, len(roster_numbers)), dim=1).values
            margins = top[:, 0] - top[:, 1] if top.shape[1] > 1 else torch.ones(len(frames))
            weights = (torch.softmax(beta * margins, dim=0) if beta else
                       torch.full_like(margins, 1 / len(margins)))
            embedding = F.normalize((weights[:, None] * frames).sum(0), dim=0)
            order = torch.argsort(prototypes @ embedding, descending=True, stable=True).tolist()
            ranks.append(1 + order.index(roster.index(truth)))
            pids.append(truth)
    return np.asarray(ranks), np.asarray(pids)


def batch_normalized_tracklet_ranks(query, references, anchors, query_rows, reference_rows,
                                    beta, alpha, score_normalization="none",
                                    score_pool_temperature=None):
    """Score complete player-match pools with an optional roster-hub correction."""
    from .assign_tracklets import (
        csls_scores, inverted_softmax_scores, linear_assignment, sinkhorn_scores,
    )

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
    ranks, assignment_hits, pids, game_labels = [], [], [], []
    for game, indices in sorted(by_game.items()):
        roster = sorted({query_rows[index]["pid"] for index in indices
                         if query_rows[index]["pid"] in photos})
        roster_numbers = sorted({numbers[pid] for pid in roster if numbers[pid] >= 0})
        prototypes = torch.stack([
            F.normalize(alpha * photos[pid] + (1 - alpha) * anchors[numbers[pid]], dim=0)
            for pid in roster
        ])
        grouped = defaultdict(list)
        for index in indices:
            grouped[query_rows[index]["pid"]].append(index)
        score_rows, embeddings, truths = [], [], []
        for truth, group in sorted(grouped.items()):
            frames = query[group]
            if score_pool_temperature is not None:
                frame_scores = frames @ prototypes.T
                weights = torch.softmax(score_pool_temperature * frame_scores, dim=0)
                score_rows.append((weights * frame_scores).sum(0))
            else:
                number_scores = frames @ anchors[roster_numbers].T
                top = torch.topk(number_scores, min(2, len(roster_numbers)), dim=1).values
                margins = top[:, 0] - top[:, 1] if top.shape[1] > 1 else torch.ones(len(frames))
                weights = torch.softmax(beta * margins, dim=0)
                embeddings.append(F.normalize((weights[:, None] * frames).sum(0), dim=0))
            truths.append(roster.index(truth))
            pids.append(truth)
            game_labels.append(game)
        scores = (torch.stack(score_rows) if score_pool_temperature is not None else
                  torch.stack(embeddings) @ prototypes.T).numpy()
        if score_normalization.startswith("csls"):
            scores = csls_scores(scores, int(score_normalization.removeprefix("csls")))
        elif score_normalization.startswith("inverted"):
            scores = inverted_softmax_scores(
                scores, int(score_normalization.removeprefix("inverted")))
        elif score_normalization.startswith("sinkhorn"):
            temperature, iterations = score_normalization.removeprefix("sinkhorn").split("x")
            scores = sinkhorn_scores(scores, int(temperature), int(iterations))
        elif score_normalization != "none":
            raise ValueError(f"Unsupported score normalization: {score_normalization}")
        assignment = linear_assignment(-scores)
        for row, truth in enumerate(truths):
            order = np.argsort(-scores[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            assignment_hits.append(assignment[row] == truth)
    return (np.asarray(ranks), np.asarray(pids), np.asarray(assignment_hits),
            np.asarray(game_labels))


def select_batch_normalization(loaded, beta, alpha):
    candidates = []
    methods = ("none", "csls1", "csls2", "csls3", "csls5",
               "inverted5", "inverted10", "inverted20", "inverted40",
               "sinkhorn10x5", "sinkhorn10x10", "sinkhorn10x20",
               "sinkhorn20x5", "sinkhorn20x10", "sinkhorn20x20",
               "sinkhorn40x5", "sinkhorn40x10", "sinkhorn40x20")
    temperatures = (None, 2, 5, 10, 20, 40)
    for temperature in temperatures:
        for method in methods:
            ranks, _, assigned, _ = batch_normalized_tracklet_ranks(
                *loaded, beta, alpha, score_normalization=method,
                score_pool_temperature=temperature)
            result = metrics(ranks)
            order = temperatures.index(temperature) * len(methods) + methods.index(method)
            policy = {"score_pool_temperature": temperature,
                      "score_normalization": method}
            candidates.append((result["MRR"], result["rank1"], -order,
                               policy, result, float(assigned.mean())))
    _, _, _, policy, result, assignment_rank1 = max(candidates, key=lambda row: row[:3])
    return policy, result, assignment_rank1, len(candidates)


def leave_one_game_out_batch_selection(loaded, beta, alpha):
    query, references, anchors, query_rows, reference_rows = loaded
    choices = []
    for held_out in sorted({row["game"] for row in query_rows}):
        keep = [index for index, row in enumerate(query_rows) if row["game"] != held_out]
        reduced = (query[keep], references, anchors,
                   [query_rows[index] for index in keep], reference_rows)
        choices.append(select_batch_normalization(reduced, beta, alpha)[0])
    labels = [json.dumps(value, sort_keys=True) for value in choices]
    return {value: labels.count(value) for value in sorted(set(labels))}


def batch_normalized_crop_ranks(query, references, anchors, query_rows, reference_rows,
                                alpha, csls_neighbors=None):
    from .assign_tracklets import csls_scores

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
        if row["pid"] in photos:
            by_game[row["game"]].append(index)
    ranks, pids, game_labels = [], [], []
    for game, indices in sorted(by_game.items()):
        roster = sorted({query_rows[index]["pid"] for index in indices})
        prototypes = torch.stack([
            F.normalize(alpha * photos[pid] + (1 - alpha) * anchors[numbers[pid]], dim=0)
            for pid in roster
        ])
        scores = (query[indices] @ prototypes.T).numpy()
        if csls_neighbors is not None:
            scores = csls_scores(scores, csls_neighbors)
        for row, index in enumerate(indices):
            truth = roster.index(query_rows[index]["pid"])
            order = np.argsort(-scores[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            pids.append(query_rows[index]["pid"])
            game_labels.append(game)
    return np.asarray(ranks), np.asarray(pids), np.asarray(game_labels)


def select_crop_batch_normalization(loaded, alpha):
    candidates = []
    for neighbors in (None, 1, 2, 3, 5, 10, 20):
        ranks, _, _ = batch_normalized_crop_ranks(
            *loaded, alpha, csls_neighbors=neighbors)
        result = metrics(ranks)
        candidates.append((result["MRR"], result["rank1"],
                           -1 if neighbors is None else -neighbors,
                           neighbors, result))
    _, _, _, neighbors, result = max(candidates, key=lambda row: row[:3])
    return neighbors, result, len(candidates)


def select_number_weighted_tracklets(loaded):
    query, references, anchors, query_rows, reference_rows = loaded
    candidates = []
    for beta in FRAME_WEIGHT_BETAS:
        for alpha in ALPHAS:
            ranks, _ = number_weighted_tracklet_ranks(
                query, references, anchors, query_rows, reference_rows, beta, alpha)
            result = metrics(ranks)
            candidates.append((result["MRR"], result["rank1"], -beta,
                               {"number_margin_softmax_beta": beta, "photo_weight": alpha}, result))
    _, _, _, policy, result = max(candidates, key=lambda row: row[:3])
    return policy, result, len(candidates)


def apply_policy(saved, policy):
    low = saved["ranks"][policy["confident_photo_weight"]]
    high = saved["ranks"][policy["ambiguous_photo_weight"]]
    confident = saved["number_margin"] >= policy["number_margin_threshold"]
    return np.where(confident, low, high), float(np.mean(confident))


def select(saved):
    fixed_alpha = max(ALPHAS, key=lambda alpha: (metrics(saved["ranks"][alpha])["MRR"],
                                                 metrics(saved["ranks"][alpha])["rank1"]))
    fixed = {"photo_weight": fixed_alpha, "metrics": metrics(saved["ranks"][fixed_alpha])}
    finite = saved["number_margin"][np.isfinite(saved["number_margin"])]
    thresholds = {0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2}
    thresholds.update(float(np.quantile(finite, q)) for q in np.linspace(0.1, 0.9, 9))
    candidates = []
    for low in ALPHAS:
        for high in ALPHAS:
            if low > high:
                continue
            for threshold in sorted(thresholds):
                policy = {"confident_photo_weight": low, "ambiguous_photo_weight": high,
                          "number_margin_threshold": threshold}
                ranks, fraction = apply_policy(saved, policy)
                result = metrics(ranks)
                candidates.append((result["MRR"], result["rank1"], -abs(high - low),
                                   policy, result, fraction))
    _, _, _, policy, result, fraction = max(candidates, key=lambda row: row[:3])
    return fixed, {"policy": policy, "metrics": result,
                   "confident_fraction": fraction, "candidates": len(candidates)}


def cluster_bootstrap(baseline, adaptive, pids, draws=5000, seed=42):
    unique = np.unique(pids)
    groups = {pid: np.flatnonzero(pids == pid) for pid in unique}
    rng = np.random.default_rng(seed)
    deltas = np.empty((draws, 3), dtype=np.float64)
    for draw in range(draws):
        indices = np.concatenate([groups[pid] for pid in rng.choice(unique, len(unique), replace=True)])
        base, changed = baseline[indices], adaptive[indices]
        deltas[draw] = (np.mean(changed == 1) - np.mean(base == 1),
                        np.mean(changed <= 3) - np.mean(base <= 3),
                        np.mean(1 / changed) - np.mean(1 / base))
    names = ("rank1", "top3", "MRR")
    point = (np.mean(adaptive == 1) - np.mean(baseline == 1),
             np.mean(adaptive <= 3) - np.mean(baseline <= 3),
             np.mean(1 / adaptive) - np.mean(1 / baseline))
    return {name: {"delta": float(value),
                   "ci95": [float(x) for x in np.quantile(deltas[:, index], (0.025, 0.975))]}
            for index, (name, value) in enumerate(zip(names, point))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    cache = args.cache_dir or args.run / "number_cache"
    rows = [json.loads(line) for line in (DATA / "manifest.jsonl").read_text().splitlines()]
    loaded = {split: load_cached(args.run, cache, split, rows) for split in ("val", "test")}
    report = {"run": str(args.run), "cache": str(cache),
              "checkpoint_sha256": loaded["val"][-1]["checkpoint_sha256"],
              "feature_device_type": loaded["val"][-1]["device_type"], "units": {}}
    saved_units = {}
    for name, tracklet in (("crop", False), ("tracklet", True)):
        val = observations(*loaded["val"][:-1], tracklet=tracklet)
        test = observations(*loaded["test"][:-1], tracklet=tracklet)
        saved_units[name] = {"val": val, "test": test}
        fixed, adaptive = select(val)
        fixed_test = test["ranks"][fixed["photo_weight"]]
        adaptive_test, fraction = apply_policy(test, adaptive["policy"])
        report["units"][name] = {
            "selection": "All policy parameters selected on validation MRR; test is scored once.",
            "fixed": {"photo_weight": fixed["photo_weight"],
                      "validation": fixed["metrics"], "test": metrics(fixed_test)},
            "adaptive": {"policy": adaptive["policy"],
                         "validation": adaptive["metrics"],
                         "validation_confident_fraction": adaptive["confident_fraction"],
                         "test": metrics(adaptive_test),
                         "test_confident_fraction": fraction,
                         "validation_candidates": adaptive["candidates"]},
            "paired_player_bootstrap": cluster_bootstrap(
                fixed_test, adaptive_test, test["pid"], args.bootstrap, args.seed),
        }
    policy, validation, candidate_count = select_number_weighted_tracklets(loaded["val"][:-1])
    weighted_test, weighted_pids = number_weighted_tracklet_ranks(
        *loaded["test"][:-1], policy["number_margin_softmax_beta"], policy["photo_weight"])
    fixed_alpha = report["units"]["tracklet"]["fixed"]["photo_weight"]
    fixed_test = saved_units["tracklet"]["test"]["ranks"][fixed_alpha]
    report["number_weighted_tracklet"] = {
        "selection": "Beta and photo weight selected on validation MRR; test is scored once.",
        "policy": policy,
        "validation": validation,
        "test": metrics(weighted_test),
        "fixed_mean_test": metrics(fixed_test),
        "validation_candidates": candidate_count,
        "paired_player_bootstrap": cluster_bootstrap(
            fixed_test, weighted_test, weighted_pids, args.bootstrap, args.seed),
    }
    batch_policy, normalized_validation, validation_assignment, normalization_candidates = (
        select_batch_normalization(
            loaded["val"][:-1], policy["number_margin_softmax_beta"], policy["photo_weight"]))
    normalized_test, normalized_pids, assigned_test, normalized_games = batch_normalized_tracklet_ranks(
        *loaded["test"][:-1], policy["number_margin_softmax_beta"], policy["photo_weight"],
        **batch_policy)
    csls_validation, _, csls_validation_assignment, _ = batch_normalized_tracklet_ranks(
        *loaded["val"][:-1], policy["number_margin_softmax_beta"], policy["photo_weight"],
        score_normalization="csls2")
    csls_test, _, csls_test_assignment, _ = batch_normalized_tracklet_ranks(
        *loaded["test"][:-1], policy["number_margin_softmax_beta"], policy["photo_weight"],
        score_normalization="csls2")
    selected_pool_csls_test, _, selected_pool_csls_assignment, _ = (
        batch_normalized_tracklet_ranks(
            *loaded["test"][:-1], policy["number_margin_softmax_beta"], policy["photo_weight"],
            score_normalization="csls2",
            score_pool_temperature=batch_policy["score_pool_temperature"]))
    embedding_sinkhorn_test, _, embedding_sinkhorn_assignment, _ = (
        batch_normalized_tracklet_ranks(
            *loaded["test"][:-1], policy["number_margin_softmax_beta"], policy["photo_weight"],
            score_normalization="sinkhorn40x10"))
    report["batch_normalized_tracklet"] = {
        "selection": "Query pooling and batch normalization selected jointly on validation MRR; test is scored once.",
        "requires": "A batch of distinct player tracklets scored against the same complete roster.",
        **batch_policy,
        "validation": normalized_validation,
        "validation_assignment_rank1": validation_assignment,
        "test": metrics(normalized_test),
        "test_assignment_rank1": float(assigned_test.mean()),
        "raw_test": metrics(weighted_test),
        "csls2_reference": {
            "validation": metrics(csls_validation),
            "validation_assignment_rank1": float(csls_validation_assignment.mean()),
            "test": metrics(csls_test),
            "test_assignment_rank1": float(csls_test_assignment.mean()),
        },
        "selected_pool_csls2_reference": {
            "test": metrics(selected_pool_csls_test),
            "test_assignment_rank1": float(selected_pool_csls_assignment.mean()),
        },
        "embedding_pool_sinkhorn40x10_reference": {
            "test": metrics(embedding_sinkhorn_test),
            "test_assignment_rank1": float(embedding_sinkhorn_assignment.mean()),
        },
        "validation_candidates": normalization_candidates,
        "leave_one_game_out_selection_frequency": leave_one_game_out_batch_selection(
            loaded["val"][:-1], policy["number_margin_softmax_beta"], policy["photo_weight"]),
        "paired_player_bootstrap": cluster_bootstrap(
            weighted_test, normalized_test, normalized_pids, args.bootstrap, args.seed),
        "paired_match_bootstrap": cluster_bootstrap(
            weighted_test, normalized_test, normalized_games, args.bootstrap, args.seed + 1),
        "paired_player_bootstrap_vs_csls2": cluster_bootstrap(
            csls_test, normalized_test, normalized_pids, args.bootstrap, args.seed),
        "paired_match_bootstrap_vs_csls2": cluster_bootstrap(
            csls_test, normalized_test, normalized_games, args.bootstrap, args.seed + 1),
        "paired_player_bootstrap_vs_embedding_pool_sinkhorn": cluster_bootstrap(
            embedding_sinkhorn_test, normalized_test, normalized_pids, args.bootstrap, args.seed),
        "paired_match_bootstrap_vs_embedding_pool_sinkhorn": cluster_bootstrap(
            embedding_sinkhorn_test, normalized_test, normalized_games, args.bootstrap, args.seed + 1),
    }
    crop_alpha = report["units"]["crop"]["fixed"]["photo_weight"]
    crop_neighbors, crop_validation, crop_candidates = select_crop_batch_normalization(
        loaded["val"][:-1], crop_alpha)
    normalized_crops, crop_pids, crop_games = batch_normalized_crop_ranks(
        *loaded["test"][:-1], crop_alpha, csls_neighbors=crop_neighbors)
    raw_crops = saved_units["crop"]["test"]["ranks"][crop_alpha]
    report["batch_normalized_crop"] = {
        "selection": "CSLS neighbors selected on validation crop MRR; test is scored once.",
        "requires": "A compatible batch of observations scored against the same complete roster.",
        "csls_neighbors": crop_neighbors,
        "photo_weight": crop_alpha,
        "validation": crop_validation,
        "test": metrics(normalized_crops),
        "raw_test": metrics(raw_crops),
        "validation_candidates": crop_candidates,
        "paired_player_bootstrap": cluster_bootstrap(
            raw_crops, normalized_crops, crop_pids, args.bootstrap, args.seed),
        "paired_match_bootstrap": cluster_bootstrap(
            raw_crops, normalized_crops, crop_games, args.bootstrap, args.seed + 1),
    }
    report["caveats"] = [
        "The frozen test was reused in earlier project development; this is a paired comparison, not a new final test.",
        "MPS and CUDA can reorder near-tied similarities, so a CUDA reproduction is required before adoption.",
        "Ground-truth player-by-match pools are not tracker-generated tracklets.",
        "Batch normalization is transductive: its identity-hub correction depends on the other tracklets in the batch.",
        "Inverted softmax was weaker than CSLS in very sparse batches, so CSLS remains the CLI default.",
        "Identity-conditioned score pooling plus Sinkhorn was weaker than CSLS below about 75% tracklet coverage.",
    ]
    atomic_json(args.output, report)
    print(json.dumps({"units": report["units"],
                      "number_weighted_tracklet": report["number_weighted_tracklet"],
                      "batch_normalized_tracklet": report["batch_normalized_tracklet"],
                      "batch_normalized_crop": report["batch_normalized_crop"]}, indent=2))


if __name__ == "__main__":
    main()
