"""Test factorized assignment scores with the frozen best external-JNR cue stack."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import atomic_json, default_device

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import (
    linear_assignment, resolve_number_constraints, sinkhorn_scores,
    soft_number_adjustment, soft_team_color_adjustment,
)
from .evaluate_jnr_gating import (
    binary_cluster_bootstrap, confirm_predictions, constrain_scores,
    load_or_generate_predictions, prediction_fingerprint,
)
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .team_color import mean_shirt_descriptor


PHOTO_WEIGHTS = tuple(float(value) for value in np.round(np.arange(0, 1.01, 0.05), 2))


def prepare(loaded, predictions, min_score, max_uncertainty, min_votes,
            single_vote_min_score, single_vote_max_uncertainty,
            capacity_aware_single_votes, team_color_weight, soft_number_weight):
    query, references, anchors, query_rows, reference_rows = loaded
    reference_indices = defaultdict(list)
    for index, row in enumerate(reference_rows):
        reference_indices[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in reference_indices.items()}
    numbers, teams = {}, {}
    by_game = defaultdict(list)
    for index, row in enumerate(query_rows):
        numbers.setdefault(row["pid"], number_label(row.get("number")))
        teams.setdefault(row["pid"], row["team"])
        by_game[row["game"]].append(index)
    prediction_by_path = {row["path"]: row for row in predictions}

    games = []
    for game, indices in sorted(by_game.items()):
        roster = sorted({query_rows[index]["pid"] for index in indices
                         if query_rows[index]["pid"] in photos})
        photo_prototypes = torch.stack([photos[pid] for pid in roster])
        number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
        normalized_prototypes = F.normalize(
            0.4 * photo_prototypes + 0.6 * number_prototypes, dim=1)
        grouped = defaultdict(list)
        for index in indices:
            grouped[query_rows[index]["pid"]].append(index)
        standard_rows, photo_frames, number_frames = [], [], []
        truths, pids, evidence_rows, descriptors = [], [], [], []
        allowed = {numbers[pid] for pid in roster}
        for pid, group in sorted(grouped.items()):
            if pid not in roster:
                continue
            frames = query[group]
            frame_scores = frames @ normalized_prototypes.T
            frame_weights = torch.softmax(10 * frame_scores, dim=0)
            standard_rows.append((frame_weights * frame_scores).sum(0))
            photo_frames.append(frames @ photo_prototypes.T)
            number_frames.append(frames @ number_prototypes.T)
            truths.append(roster.index(pid))
            pids.append(pid)
            raw = [prediction_by_path[query_rows[index]["path"]] for index in group]
            evidence_rows.append(confirm_predictions(
                raw, allowed, min_score, max_uncertainty, min_votes,
                single_vote_min_score, single_vote_max_uncertainty))
            descriptors.append(mean_shirt_descriptor([
                cv2.imread(query_rows[index]["path"]) for index in group]))
        confirmed, _ = resolve_number_constraints(
            evidence_rows, {pid: numbers[pid] for pid in roster},
            capacity_aware_single_votes)
        adjustment = np.zeros((len(truths), len(roster)), dtype=np.float64)
        if soft_number_weight:
            values, _ = soft_number_adjustment(
                evidence_rows, {pid: numbers[pid] for pid in roster})
            adjustment += soft_number_weight * values
        if team_color_weight:
            values, _ = soft_team_color_adjustment(
                descriptors, confirmed,
                {pid: numbers[pid] for pid in roster},
                {pid: teams[pid] for pid in roster})
            adjustment += team_color_weight * values
        games.append({
            "game": game,
            "roster": roster,
            "numbers": numbers,
            "truths": np.asarray(truths),
            "pids": pids,
            "standard_scores": torch.stack(standard_rows).numpy(),
            "photo_frames": photo_frames,
            "number_frames": number_frames,
            "adjustment": adjustment,
            "confirmed": confirmed,
        })
    return games


def evaluate(games, photo_weight=None):
    ranks, raw_ranks = [], []
    assignment, raw_assignment, pids, labels = [], [], [], []
    for item in games:
        if photo_weight is None:
            score_rows = item["standard_scores"].copy()
        else:
            score_rows = []
            for photo, number in zip(item["photo_frames"], item["number_frames"]):
                frame_scores = photo_weight * photo + (1 - photo_weight) * number
                weights = torch.softmax(10 * frame_scores, dim=0)
                score_rows.append((weights * frame_scores).sum(0))
            score_rows = torch.stack(score_rows).numpy()
        normalized = sinkhorn_scores(score_rows + item["adjustment"], 40, 20)
        constrained = constrain_scores(
            normalized, item["roster"], item["numbers"], item["confirmed"])
        raw_order = np.argsort(-normalized, axis=1, kind="stable")
        order = np.argsort(-constrained, axis=1, kind="stable")
        for row, truth in enumerate(item["truths"]):
            raw_ranks.append(1 + int(np.flatnonzero(raw_order[row] == truth)[0]))
            ranks.append(1 + int(np.flatnonzero(order[row] == truth)[0]))
        raw_assignment.extend(linear_assignment(-normalized) == item["truths"])
        assignment.extend(linear_assignment(-constrained) == item["truths"])
        pids.extend(item["pids"])
        labels.extend([item["game"]] * len(item["truths"]))
    ranks, raw_ranks = np.asarray(ranks), np.asarray(raw_ranks)
    assignment = np.asarray(assignment, dtype=float)
    raw_assignment = np.asarray(raw_assignment, dtype=float)
    return {
        **metrics(ranks),
        "assignment_rank1": float(assignment.mean()),
        "pre_constraint": {
            **metrics(raw_ranks),
            "assignment_rank1": float(raw_assignment.mean()),
        },
        "detail": {
            "assignment_hits": assignment,
            "players": np.asarray(pids),
            "games": np.asarray(labels),
        },
    }


def public(result):
    return {key: value for key, value in result.items() if key != "detail"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--prediction-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/jnr_predictions.json")
    parser.add_argument("--jnr-checkpoint", type=Path,
                        default=ROOT / "weights/uncertainty_jnr_small.pt")
    parser.add_argument("--jnr-source", type=Path,
                        default=ROOT / "weights/uncertainty_jnr_source")
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/factorized_jnr_assignment_ablation.json"))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.bootstrap < 1:
        parser.error("Batch size and bootstrap draws must be positive")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    fingerprint = prediction_fingerprint(args.jnr_checkpoint, args.jnr_source, manifest)
    predictions = load_or_generate_predictions(
        rows, args.prediction_cache, fingerprint, args.jnr_checkpoint,
        args.jnr_source, args.device, args.batch_size)
    settings = {
        "min_score": 0.5,
        "max_uncertainty": 0.5,
        "min_votes": 2,
        "single_vote_min_score": 0.97,
        "single_vote_max_uncertainty": 0.05,
        "capacity_aware_single_votes": True,
        "team_color_weight": 0.05,
        "soft_number_weight": 0.05,
    }
    prepared = {}
    for split in ("val", "test"):
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        prepared[split] = prepare(loaded, predictions[split], **settings)

    baseline_validation = evaluate(prepared["val"])
    validation = {weight: evaluate(prepared["val"], weight)
                  for weight in PHOTO_WEIGHTS}
    # Final constrained assignment is primary.  Validation is saturated, so use the
    # pre-constraint assignment and retrieval metrics as declared tie-breakers.
    chosen = max(PHOTO_WEIGHTS, key=lambda weight: (
        validation[weight]["assignment_rank1"],
        validation[weight]["pre_constraint"]["assignment_rank1"],
        validation[weight]["pre_constraint"]["MRR"],
        validation[weight]["pre_constraint"]["rank1"],
        -abs(weight - 0.4)))
    baseline_test = evaluate(prepared["test"])
    factorized_test = evaluate(prepared["test"], chosen)
    before, after = baseline_test["detail"], factorized_test["detail"]
    report = {
        "selection": (
            "Factorized photo weight selected on validation constrained assignment; "
            "pre-constraint assignment, MRR, and Rank-1 are declared tie-breakers."),
        "policy": (
            "Keep the standard JNR-constrained independent ranking; use factorized scores only "
            "for complete-tracklet assignment."),
        "prediction_fingerprint": fingerprint,
        "feature_cache": str(args.feature_cache),
        "weights": PHOTO_WEIGHTS,
        "chosen_photo_weight": chosen,
        "jnr_settings": settings,
        "validation": {
            "standard": public(baseline_validation),
            "factorized_sweep": {str(weight): public(result)
                                 for weight, result in validation.items()},
        },
        "test": {
            "standard": public(baseline_test),
            "factorized": public(factorized_test),
            "assignment_only_policy": {
                **{key: public(baseline_test)[key]
                   for key in ("rank1", "top3", "MRR", "median_rank", "units")},
                "assignment_rank1": factorized_test["assignment_rank1"],
            },
        },
        "assignment_bootstrap_vs_standard": {
            "players": binary_cluster_bootstrap(
                before["assignment_hits"], after["assignment_hits"], before["players"],
                args.bootstrap, args.seed),
            "games": binary_cluster_bootstrap(
                before["assignment_hits"], after["assignment_hits"], before["games"],
                args.bootstrap, args.seed + 1),
        },
        "caveats": [
            "Validation constrained assignment is saturated, so the selected weight depends on declared pre-constraint tie-breakers.",
            "The test split was reused during project development.",
            "The external JNR model has a SoccerNet training-overlap caveat.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
