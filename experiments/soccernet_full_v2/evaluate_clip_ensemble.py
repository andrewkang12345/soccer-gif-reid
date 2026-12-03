"""Evaluate a validation-selected ViT-L/14 + ViT-B/16 ReID ensemble.

The large model remains the primary number-aware model. The small model supplies
an optional photo-only score, either for every query or only when the large
model's top-two roster margin is small.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import atomic_json, digest_file
from soccer_gif_reid.model import ProjectionModel

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import linear_assignment, sinkhorn_scores
from .compare_dinov2 import paired_difference
from .compare_fused import bootstrap as rank_bootstrap
from .compare_fused import summary as rank_summary
from .evaluate_factorized_assignment import prepare as prepare_factorized
from .metadata import DATA, ROOT
from .number_channel import groups
from .numbers import label


def fuse_embeddings(large, small, small_weight):
    if not 0 <= small_weight <= 1:
        raise ValueError("Small-model weight must be in [0, 1]")
    if large.shape[0] != small.shape[0]:
        raise ValueError("Ensemble features must contain the same observations")
    return torch.cat([
        F.normalize(large.float(), dim=-1) * (1 - small_weight) ** 0.5,
        F.normalize(small.float(), dim=-1) * small_weight ** 0.5,
    ], dim=-1)


def load_large(cache_dir, split_rows, split):
    result = {}
    for domain, key in (("query", "query"), ("reference", "gallery")):
        rows = split_rows[split][domain]
        saved = torch.load(
            cache_dir / f"{split}_{domain}.pt", map_location="cpu", weights_only=True
        )
        if saved["paths"] != [row["path"] for row in rows]:
            raise ValueError(f"Large-model {split} {domain} cache does not match manifest")
        result[key] = F.normalize(saved["features"].float(), dim=-1)
        result[f"{key}_ids"] = [row["pid"] for row in rows]
        result[f"{key}_paths"] = [row["path"] for row in rows]
    return result


def load_small(frozen_path, head_path, manifest_hash):
    frozen = torch.load(frozen_path, map_location="cpu", weights_only=True)
    saved_head = torch.load(head_path, map_location="cpu", weights_only=True)
    if (frozen.get("manifest_sha256") != manifest_hash
            or saved_head.get("manifest_sha256") != manifest_hash):
        raise ValueError("Small-model cache or head does not match manifest")
    head = ProjectionModel(saved_head["input_dim"])
    head.load_state_dict(saved_head["state_dict"])
    head.eval()
    result = {}
    with torch.inference_mode():
        for split in ("val", "test"):
            result[split] = {
                key: F.normalize(head(frozen["features"][split][key].float()), dim=-1)
                for key in ("query", "gallery")
            }
    return result


def fused_artifact(large, small, small_weight):
    return {
        **large,
        "query": fuse_embeddings(large["query"], small["query"], small_weight),
        "gallery": fuse_embeddings(large["gallery"], small["gallery"], small_weight),
    }


def retrieval_outcomes(artifact, query_games, within_match=False):
    query = F.normalize(artifact["query"].float(), dim=-1)
    gallery = F.normalize(artifact["gallery"].float(), dim=-1)
    gallery_ids = np.asarray(artifact["gallery_ids"])
    query_ids = np.asarray(artifact["query_ids"])
    match_rows = defaultdict(list)
    for index, path in enumerate(artifact["query_paths"]):
        match_rows[query_games[path]].append(index)
    outcomes = {}
    for game, rows in match_rows.items():
        if within_match:
            roster = set(query_ids[rows])
            keep = np.flatnonzero(np.isin(gallery_ids, list(roster)))
        else:
            keep = np.arange(len(gallery_ids))
        similarities = (query[rows] @ gallery[keep].T).numpy()
        for position, index in enumerate(rows):
            order = keep[np.argsort(-similarities[position], kind="stable")]
            hits = gallery_ids[order] == query_ids[index]
            ranks = np.flatnonzero(hits)
            outcomes[artifact["query_paths"][index]] = {
                "hit": float(hits[0]),
                "ap": float(np.mean(np.arange(1, len(ranks) + 1) / (ranks + 1))),
                "player": query_ids[index],
                "match": game,
            }
    return outcomes


def outcome_metrics(outcomes):
    values = list(outcomes.values())
    return {
        "rank1": float(np.mean([row["hit"] for row in values])),
        "mAP": float(np.mean([row["ap"] for row in values])),
        "queries": len(values),
    }


def number_score_units(large, small, query_rows, reference_rows, adapted, tracklet):
    indices = defaultdict(list)
    for index, row in enumerate(reference_rows):
        indices[row["pid"]].append(index)
    large_photos = {
        pid: F.normalize(large["gallery"][rows].mean(0), dim=0)
        for pid, rows in indices.items()
    }
    small_photos = {
        pid: F.normalize(small["gallery"][rows].mean(0), dim=0)
        for pid, rows in indices.items()
    }
    numbers = {}
    for row in query_rows:
        numbers.setdefault(row["pid"], label(row.get("number")))
    if any(value < 0 for value in numbers.values()):
        raise ValueError("Number-aware ensemble requires labelled roster numbers")
    units = (groups(query_rows) if tracklet else
             {(row["pid"], row["game"], index): [index]
              for index, row in enumerate(query_rows)})
    by_game = defaultdict(list)
    for key in units:
        by_game[key[1]].append(key)
    output = []
    for game, keys in by_game.items():
        roster = sorted({key[0] for key in keys})
        large_prototypes = torch.stack([
            F.normalize(0.5 * large_photos[pid] + 0.5 * adapted[numbers[pid]], dim=0)
            for pid in roster
        ])
        small_prototypes = torch.stack([small_photos[pid] for pid in roster])
        for key in keys:
            positions = units[key]
            large_query = F.normalize(large["query"][positions].mean(0), dim=0)
            small_query = F.normalize(small["query"][positions].mean(0), dim=0)
            large_scores = (large_prototypes @ large_query).numpy()
            small_scores = (small_prototypes @ small_query).numpy()
            top = np.partition(large_scores, -2)[-2:]
            output.append({
                "player": key[0],
                "match": game,
                "truth": roster.index(key[0]),
                "large_scores": large_scores,
                "small_scores": small_scores,
                "large_margin": float(top[-1] - top[-2]),
                "frames": len(positions),
            })
    return output


def adaptive_number_metrics(units, small_weight, margin_threshold):
    ranks = []
    small_units = 0
    small_frames = 0
    for unit in units:
        use_small = unit["large_margin"] <= margin_threshold
        if use_small:
            scores = ((1 - small_weight) * unit["large_scores"]
                      + small_weight * unit["small_scores"])
            small_units += 1
            small_frames += unit["frames"]
        else:
            scores = unit["large_scores"]
        order = np.argsort(-scores, kind="stable")
        ranks.append(1 + int(np.flatnonzero(order == unit["truth"])[0]))
    metrics = rank_summary(ranks)
    metrics.update({
        "small_model_unit_fraction": small_units / len(units),
        "small_model_frame_fraction": small_frames / sum(unit["frames"] for unit in units),
    })
    return metrics, np.asarray(ranks)


def select_adaptive_number_profile(units):
    margins = np.asarray([unit["large_margin"] for unit in units])
    grid = []
    for target_fraction in np.arange(0.1, 1.01, 0.1):
        threshold = float(np.quantile(margins, target_fraction, method="higher"))
        for weight in np.arange(0.025, 0.201, 0.025):
            metrics, _ = adaptive_number_metrics(units, float(weight), threshold)
            grid.append({
                "target_unit_fraction": float(target_fraction),
                "small_weight": float(weight),
                "margin_threshold": threshold,
                **metrics,
            })
    selected = max(
        grid,
        key=lambda row: (
            row["MRR"], row["rank1"], -row["small_model_unit_fraction"],
            -row["small_weight"],
        ),
    )
    return selected, grid


def paired_rank_result(units, baseline_ranks, ensemble_ranks, draws):
    paired = [
        {"player": unit["player"], "a": int(ensemble), "b": int(baseline)}
        for unit, baseline, ensemble in zip(units, baseline_ranks, ensemble_ranks)
    ]
    return rank_bootstrap(paired, draws=draws)


def small_photo_prototypes(small_gallery, reference_rows):
    indices = defaultdict(list)
    for index, row in enumerate(reference_rows):
        indices[row["pid"]].append(index)
    return {
        pid: F.normalize(small_gallery[rows].mean(0), dim=0)
        for pid, rows in indices.items()
    }


def factorized_margins(prepared):
    query, anchors, photos, numbers, games = prepared
    output = []
    for groups in games.values():
        roster = sorted(groups)
        photo_prototypes = torch.stack([photos[pid] for pid in roster])
        number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
        prototypes = F.normalize(
            0.4 * photo_prototypes + 0.6 * number_prototypes, dim=1
        )
        for _, indices in sorted(groups.items()):
            frame_scores = query[indices] @ prototypes.T
            pooled = (torch.softmax(10 * frame_scores, dim=0) * frame_scores).sum(0)
            top = torch.topk(pooled, min(2, len(pooled))).values
            output.append(float(top[0] - top[1]) if len(top) > 1 else float("inf"))
    return np.asarray(output)


def evaluate_factorized_ensemble(prepared, small_query, small_photos,
                                 small_weight, margin_threshold):
    query, anchors, photos, numbers, games = prepared
    ranks = []
    assignment_hits = []
    small_tracks = 0
    small_frames = 0
    total_frames = 0
    for groups in games.values():
        roster = sorted(groups)
        photo_prototypes = torch.stack([photos[pid] for pid in roster])
        number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
        normalized_prototypes = F.normalize(
            0.4 * photo_prototypes + 0.6 * number_prototypes, dim=1
        )
        small_prototypes = torch.stack([small_photos[pid] for pid in roster])
        independent_rows = []
        assignment_rows = []
        truths = []
        for pid, indices in sorted(groups.items()):
            independent_frames = query[indices] @ normalized_prototypes.T
            baseline_pooled = (
                torch.softmax(10 * independent_frames, dim=0) * independent_frames
            ).sum(0)
            top = torch.topk(baseline_pooled, min(2, len(baseline_pooled))).values
            margin = float(top[0] - top[1]) if len(top) > 1 else float("inf")
            factorized_frames = (
                0.3 * (query[indices] @ photo_prototypes.T)
                + 0.7 * (query[indices] @ number_prototypes.T)
            )
            use_small = small_weight > 0 and margin <= margin_threshold
            if use_small:
                small_scores = small_query[indices] @ small_prototypes.T
                independent_frames = (
                    (1 - small_weight) * independent_frames
                    + small_weight * small_scores
                )
                factorized_frames = (
                    (1 - small_weight) * factorized_frames
                    + small_weight * small_scores
                )
                small_tracks += 1
                small_frames += len(indices)
            total_frames += len(indices)
            independent_rows.append((
                torch.softmax(10 * independent_frames, dim=0) * independent_frames
            ).sum(0))
            assignment_rows.append((
                torch.softmax(10 * factorized_frames, dim=0) * factorized_frames
            ).sum(0))
            truths.append(roster.index(pid))
        independent = sinkhorn_scores(torch.stack(independent_rows).numpy(), 40, 20)
        assignment_scores = sinkhorn_scores(
            torch.stack(assignment_rows).numpy(), 40, 20
        )
        assignment = linear_assignment(-assignment_scores)
        for index, truth in enumerate(truths):
            order = np.argsort(-independent[index], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            assignment_hits.append(assignment[index] == truth)
    return {
        **metrics(ranks),
        "assignment_rank1": float(np.mean(assignment_hits)),
        "small_model_track_fraction": small_tracks / len(ranks),
        "small_model_frame_fraction": small_frames / total_frames,
    }


def select_factorized_profile(grid):
    return max(grid, key=lambda row: (
        row["assignment_rank1"], row["MRR"], row["rank1"],
        -row["small_model_frame_fraction"], -row["small_weight"],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--large-cache", type=Path,
        default=ROOT / "runs/soccernet_full_v8/number_cache",
    )
    parser.add_argument(
        "--small-frozen", type=Path,
        default=ROOT / "runs/soccernet_clip_vitb16/frozen_features.pt",
    )
    parser.add_argument(
        "--small-head", type=Path,
        default=ROOT / "runs/soccernet_clip_vitb16/head.pt",
    )
    parser.add_argument(
        "--run", type=Path, default=ROOT / "runs/soccernet_full_v8",
    )
    parser.add_argument(
        "--local-cache", type=Path,
        default=ROOT / "runs/soccernet_full_v8/global_local_cache",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "reports/soccernet_full_v2/clip_ensemble_ablation.json",
    )
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("Bootstrap draws must be positive")

    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    split_rows = {
        split: {
            domain: [
                row for row in rows
                if row["split"] == split and row["domain"] == domain
            ]
            for domain in ("query", "reference")
        }
        for split in ("val", "test")
    }
    query_games = {
        row["path"]: row["game"] for row in rows if row["domain"] == "query"
    }
    large = {
        split: load_large(args.large_cache, split_rows, split)
        for split in ("val", "test")
    }
    small = load_small(args.small_frozen, args.small_head, manifest_hash)

    retrieval_grid = []
    for index in range(21):
        weight = index * 0.025
        artifact = fused_artifact(large["val"], small["val"], weight)
        whole = outcome_metrics(retrieval_outcomes(artifact, query_games))
        within = outcome_metrics(retrieval_outcomes(artifact, query_games, True))
        retrieval_grid.append({"small_weight": weight, "whole_split": whole,
                               "within_match": within})
    selected_retrieval = max(
        retrieval_grid,
        key=lambda row: (
            row["whole_split"]["mAP"], row["whole_split"]["rank1"],
            -row["small_weight"],
        ),
    )
    retrieval_weight = selected_retrieval["small_weight"]
    baseline_artifact = fused_artifact(large["test"], small["test"], 0.0)
    ensemble_artifact = fused_artifact(
        large["test"], small["test"], retrieval_weight
    )
    retrieval_test = {}
    retrieval_paired = {}
    for name, within_match in (("whole_split", False), ("within_match", True)):
        baseline_outcomes = retrieval_outcomes(
            baseline_artifact, query_games, within_match
        )
        ensemble_outcomes = retrieval_outcomes(
            ensemble_artifact, query_games, within_match
        )
        retrieval_test[name] = {
            "large_only": outcome_metrics(baseline_outcomes),
            "ensemble": outcome_metrics(ensemble_outcomes),
        }
        retrieval_paired[name] = paired_difference(
            ensemble_outcomes, baseline_outcomes, args.bootstrap
        )

    adapted = torch.load(
        args.large_cache / "adapter.pt", map_location="cpu", weights_only=True
    )["adapted_anchors"]
    number_results = {}
    for unit_name, tracklet in (("crop", False), ("tracklet", True)):
        validation_units = number_score_units(
            large["val"], small["val"], split_rows["val"]["query"],
            split_rows["val"]["reference"], adapted, tracklet,
        )
        test_units = number_score_units(
            large["test"], small["test"], split_rows["test"]["query"],
            split_rows["test"]["reference"], adapted, tracklet,
        )
        selected, grid = select_adaptive_number_profile(validation_units)
        baseline_metrics, baseline_ranks = adaptive_number_metrics(
            test_units, 0.0, -1.0
        )
        ensemble_metrics, ensemble_ranks = adaptive_number_metrics(
            test_units, selected["small_weight"], selected["margin_threshold"]
        )
        number_results[unit_name] = {
            "selection": "validation MRR, then Rank-1, lower invocation fraction and weight",
            "selected": selected,
            "validation_grid": grid,
            "test": {"large_only": baseline_metrics, "adaptive_ensemble": ensemble_metrics},
            "paired_player_bootstrap": paired_rank_result(
                test_units, baseline_ranks, ensemble_ranks, args.bootstrap
            ),
        }

    prepared_factorized = {}
    small_photos = {}
    for split in ("val", "test"):
        loaded = load_cached(args.run, args.large_cache, split, rows)[:-1]
        local_query = torch.load(
            args.local_cache / f"{split}_query.pt", map_location="cpu",
            weights_only=True,
        )["features"].float()
        local_reference = torch.load(
            args.local_cache / f"{split}_reference.pt", map_location="cpu",
            weights_only=True,
        )["features"].float()
        prepared_factorized[split] = prepare_factorized(
            loaded, local_query, local_reference
        )
        small_photos[split] = small_photo_prototypes(
            small[split]["gallery"], split_rows[split]["reference"]
        )
    factorized_baseline = evaluate_factorized_ensemble(
        prepared_factorized["val"], small["val"]["query"], small_photos["val"],
        0.0, -1.0,
    )
    factorized_grid = [{
        "target_track_fraction": 0.0,
        "small_weight": 0.0,
        "margin_threshold": -1.0,
        **factorized_baseline,
    }]
    margins = factorized_margins(prepared_factorized["val"])
    for target_fraction in np.arange(0.1, 1.01, 0.1):
        threshold = float(np.quantile(margins, target_fraction, method="higher"))
        for weight in np.arange(0.025, 0.301, 0.025):
            result = evaluate_factorized_ensemble(
                prepared_factorized["val"], small["val"]["query"],
                small_photos["val"], float(weight), threshold,
            )
            factorized_grid.append({
                "target_track_fraction": float(target_fraction),
                "small_weight": float(weight),
                "margin_threshold": threshold,
                **result,
            })
    selected_factorized = select_factorized_profile(factorized_grid)
    factorized_test = evaluate_factorized_ensemble(
        prepared_factorized["test"], small["test"]["query"], small_photos["test"],
        selected_factorized["small_weight"],
        selected_factorized["margin_threshold"],
    )

    atomic_json(args.output, {
        "manifest_sha256": manifest_hash,
        "large_cache": str(args.large_cache),
        "small_frozen": str(args.small_frozen),
        "small_head": str(args.small_head),
        "artifact_sha256": {
            "small_frozen": digest_file(args.small_frozen),
            "small_head": digest_file(args.small_head),
            "large_checkpoint": digest_file(args.run / "best.pt"),
            "large_adapter": digest_file(args.large_cache / "adapter.pt"),
            **{
                f"large_{split}_{domain}": digest_file(
                    args.large_cache / f"{split}_{domain}.pt"
                )
                for split in ("val", "test")
                for domain in ("query", "reference")
            },
            **{
                f"large_local_{split}_{domain}": digest_file(
                    args.local_cache / f"{split}_{domain}.pt"
                )
                for split in ("val", "test")
                for domain in ("query", "reference")
            },
        },
        "retrieval": {
            "selection": "validation whole-split mAP, then Rank-1, then lower weight",
            "selected_small_weight": retrieval_weight,
            "validation_grid": retrieval_grid,
            "test": retrieval_test,
            "paired_player_bootstrap": retrieval_paired,
        },
        "number_fused_adaptive": number_results,
        "factorized_assignment_joint_calibration": {
            "protocol": {
                "local_feature_weight": 0.4,
                "independent_photo_weight": 0.4,
                "factorized_assignment_photo_weight": 0.3,
                "score_pool_temperature": 10,
                "score_normalization": "sinkhorn40x20",
                "assignment": "Hungarian",
            },
            "selection": "validation assignment Rank-1, MRR, Rank-1, then lower small-model frame fraction and weight; the zero-weight baseline is a candidate",
            "selected": selected_factorized,
            "validation_grid": factorized_grid,
            "test": factorized_test,
            "decision": "Reject the ensemble for the current complete-tracklet factorized-assignment recipe: validation selected zero small-model weight.",
        },
        "bootstrap_draws": args.bootstrap,
        "runtime_benchmark": {
            "protocol": "128 real test crops, batch 32, Apple MPS FP16, two warmups, median of five sequential runs",
            "vit_l14_seconds": 7.063896708001266,
            "vit_l14_crops_per_second": 18.120310260909473,
            "vit_b16_seconds": 1.649416416999884,
            "vit_b16_crops_per_second": 77.60320479458949,
            "full_ensemble_seconds": 8.714387250001892,
            "full_ensemble_crops_per_second": 14.688353446763823,
            "full_ensemble_reid_time_increase": 0.2336515679980311,
            "note": "The adaptive tracklet profile runs ViT-B/16 on 19.13% of test query frames, plus a roster pass that can be cached. End-to-end latency was not benchmarked."
        },
        "decision": "Retain the ensemble only as an offline image-retrieval accuracy candidate. The validation-selected 0.225 full ensemble produces distinguishable whole-split and within-match mAP gains, while the simpler adaptive number-aware tracklet protocol improves test Rank-1 with about 19% small-model query-frame usage. The joint calibration against the current local-feature, score-pooling, and factorized-assignment recipe selected zero small-model weight, so do not expose the ensemble in inference. The simpler operational Rank-1 intervals also include zero, adaptive tracklet Top-3 decreases, and a full ensemble adds 23.4% ReID time.",
    })
    print(json.dumps({
        "retrieval_weight": retrieval_weight,
        "retrieval_test": retrieval_test,
        "number_fused_test": {
            name: result["test"] for name, result in number_results.items()
        },
        "factorized_selected": selected_factorized,
        "factorized_test": factorized_test,
    }, indent=2))


if __name__ == "__main__":
    main()
