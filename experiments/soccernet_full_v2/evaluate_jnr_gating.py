"""Evaluate repeated uncertainty-JNR reads as hard evidence for complete tracklets."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import atomic_json, digest_file
from .adaptive_fusion import cluster_bootstrap, load_cached, metrics
from .assign_tracklets import (
    linear_assignment, resolve_number_constraints, sinkhorn_scores,
    soft_number_adjustment, soft_team_color_adjustment,
)
from .jersey_model import JerseyModelReader, confirm_predictions
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .team_color import mean_shirt_descriptor


def prediction_fingerprint(checkpoint, source, manifest):
    return {
        "checkpoint_sha256": digest_file(checkpoint),
        "source_model_sha256": digest_file(source / "src/uncertainty_jnr/model.py"),
        "manifest_sha256": digest_file(manifest),
        "preprocess": "upper_body_sixth_to_two_thirds_resize_224_full_probabilities_v2",
    }


def generate_predictions(rows, checkpoint, source, device, batch_size):
    reader = JerseyModelReader(
        checkpoint, source, range(100), device=device, min_score=0,
        max_uncertainty=1, batch_size=batch_size)
    output = {}
    for split in ("val", "test"):
        selected = [row for row in rows if row["split"] == split and row["domain"] == "query"]
        predictions = []
        for start in range(0, len(selected), 128):
            block = selected[start:start + 128]
            crops = [cv2.imread(row["path"]) for row in block]
            if any(crop is None for crop in crops):
                raise ValueError("A query crop could not be read")
            raw = reader.predict_crops(crops)
            predictions.extend({"path": row["path"], **prediction}
                               for row, prediction in zip(block, raw))
        output[split] = predictions
    return output


def load_or_generate_predictions(rows, cache, fingerprint, checkpoint, source, device,
                                 batch_size):
    if cache.is_file():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        if payload.get("fingerprint") != fingerprint:
            raise ValueError("JNR prediction cache fingerprint does not match the inputs")
        predictions = payload["predictions"]
    else:
        predictions = generate_predictions(rows, checkpoint, source, device, batch_size)
        atomic_json(cache, {"fingerprint": fingerprint, "predictions": predictions})
    for split in ("val", "test"):
        expected = [row["path"] for row in rows
                    if row["split"] == split and row["domain"] == "query"]
        if [row["path"] for row in predictions[split]] != expected:
            raise ValueError(f"{split} JNR prediction paths do not match the manifest")
    return predictions


def constrain_scores(scores, roster, numbers, confirmed):
    constrained = scores.copy()
    roster_numbers = np.asarray([numbers[pid] for pid in roster])
    for index, number in enumerate(confirmed):
        if number is not None:
            constrained[index, roster_numbers != number] = -1e9
    return constrained


def binary_cluster_bootstrap(baseline, changed, labels, draws=5000, seed=42):
    baseline = np.asarray(baseline, dtype=np.float64)
    changed = np.asarray(changed, dtype=np.float64)
    labels = np.asarray(labels)
    unique = np.unique(labels)
    groups = {label: np.flatnonzero(labels == label) for label in unique}
    rng = np.random.default_rng(seed)
    deltas = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        indices = np.concatenate([
            groups[label] for label in rng.choice(unique, len(unique), replace=True)])
        deltas[draw] = changed[indices].mean() - baseline[indices].mean()
    return {
        "delta": float(changed.mean() - baseline.mean()),
        "ci95": [float(value) for value in np.quantile(deltas, (0.025, 0.975))],
    }


def evaluate_split(loaded, predictions, min_score, max_uncertainty, min_votes,
                   bootstrap=5000, seed=42, single_vote_min_score=None,
                   single_vote_max_uncertainty=None,
                   capacity_aware_single_votes=False, team_color_weight=0.,
                   soft_number_weight=0.):
    query, references, anchors, query_rows, reference_rows = loaded
    by_identity = defaultdict(list)
    for index, row in enumerate(reference_rows):
        by_identity[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in by_identity.items()}
    numbers = {}
    teams = {}
    for row in query_rows:
        numbers.setdefault(row["pid"], number_label(row.get("number")))
        teams.setdefault(row["pid"], row["team"])
    prediction_by_path = {row["path"]: row for row in predictions}
    by_game = defaultdict(list)
    for index, row in enumerate(query_rows):
        by_game[row["game"]].append(index)

    baseline_ranks, constrained_ranks = [], []
    baseline_assignment, constrained_assignment = [], []
    pids, game_labels = [], []
    confirmed_total = confirmed_correct = 0
    team_color_totals = defaultdict(int)
    soft_number_totals = defaultdict(int)
    for _, indices in sorted(by_game.items()):
        roster = sorted({query_rows[index]["pid"] for index in indices
                         if query_rows[index]["pid"] in photos})
        prototypes = torch.stack([
            F.normalize(0.4 * photos[pid] + 0.6 * anchors[numbers[pid]], dim=0)
            for pid in roster
        ])
        grouped = defaultdict(list)
        for index in indices:
            grouped[query_rows[index]["pid"]].append(index)
        score_rows, truths, evidence_rows, track_pids, color_descriptors = [], [], [], [], []
        allowed = {numbers[pid] for pid in roster}
        for pid, group in sorted(grouped.items()):
            if pid not in roster:
                continue
            frame_scores = query[group] @ prototypes.T
            weights = torch.softmax(10 * frame_scores, dim=0)
            score_rows.append((weights * frame_scores).sum(0))
            truths.append(roster.index(pid))
            track_pids.append(pid)
            pids.append(pid)
            game_labels.append(query_rows[group[0]]["game"])
            raw = [prediction_by_path[query_rows[index]["path"]] for index in group]
            evidence = confirm_predictions(
                raw, allowed, min_score, max_uncertainty, min_votes,
                single_vote_min_score, single_vote_max_uncertainty)
            evidence_rows.append(evidence)
            color_descriptors.append(mean_shirt_descriptor([
                cv2.imread(query_rows[index]["path"]) for index in group]))
        confirmed, _ = resolve_number_constraints(
            evidence_rows, {pid: numbers[pid] for pid in roster},
            capacity_aware_single_votes)
        for number, pid in zip(confirmed, track_pids):
            if number is not None:
                confirmed_total += 1
                confirmed_correct += int(number == numbers[pid])
        raw_scores = torch.stack(score_rows).numpy()
        if soft_number_weight:
            adjustment, diagnostic = soft_number_adjustment(
                evidence_rows, {pid: numbers[pid] for pid in roster})
            raw_scores = raw_scores + soft_number_weight * adjustment
            for key, value in diagnostic.items():
                soft_number_totals[key] += value
        if team_color_weight:
            adjustment, diagnostic = soft_team_color_adjustment(
                color_descriptors, confirmed,
                {pid: numbers[pid] for pid in roster},
                {pid: teams[pid] for pid in roster})
            raw_scores = raw_scores + team_color_weight * adjustment
            for key, value in diagnostic.items():
                team_color_totals[key] += value
        normalized = sinkhorn_scores(raw_scores, 40, 20)
        constrained = constrain_scores(normalized, roster, numbers, confirmed)
        for store, scores in ((baseline_ranks, normalized),
                              (constrained_ranks, constrained)):
            store.extend(1 + int(np.flatnonzero(
                np.argsort(-scores[row], kind="stable") == truth)[0])
                for row, truth in enumerate(truths))
        baseline_assignment.extend(linear_assignment(-normalized) == truths)
        constrained_assignment.extend(linear_assignment(-constrained) == truths)
    units = len(baseline_ranks)
    baseline_ranks = np.asarray(baseline_ranks)
    constrained_ranks = np.asarray(constrained_ranks)
    baseline_assignment = np.asarray(baseline_assignment)
    constrained_assignment = np.asarray(constrained_assignment)
    return {
        "baseline": metrics(baseline_ranks),
        "number_constrained": metrics(constrained_ranks),
        "baseline_assignment_rank1": float(np.mean(baseline_assignment)),
        "number_constrained_assignment_rank1": float(np.mean(constrained_assignment)),
        "confirmed_tracklets": confirmed_total,
        "confirmed_coverage": confirmed_total / units,
        "confirmed_precision": confirmed_correct / confirmed_total if confirmed_total else None,
        "team_color": {"weight": team_color_weight, **team_color_totals},
        "soft_number": {"weight": soft_number_weight, **soft_number_totals},
        "paired_player_bootstrap": cluster_bootstrap(
            baseline_ranks, constrained_ranks, np.asarray(pids), bootstrap, seed),
        "paired_match_bootstrap": cluster_bootstrap(
            baseline_ranks, constrained_ranks, np.asarray(game_labels), bootstrap, seed + 1),
        "assignment_player_bootstrap": binary_cluster_bootstrap(
            baseline_assignment, constrained_assignment, pids, bootstrap, seed),
        "assignment_match_bootstrap": binary_cluster_bootstrap(
            baseline_assignment, constrained_assignment, game_labels, bootstrap, seed + 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--jnr-checkpoint", type=Path,
                        default=ROOT / "weights/uncertainty_jnr_small.pt")
    parser.add_argument("--jnr-source", type=Path,
                        default=ROOT / "weights/uncertainty_jnr_source")
    parser.add_argument("--prediction-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--max-uncertainty", type=float, default=0.5)
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--single-vote-min-score", type=float)
    parser.add_argument("--single-vote-max-uncertainty", type=float)
    parser.add_argument("--capacity-aware-single-votes", action="store_true")
    parser.add_argument("--team-color-weight", type=float, default=0.)
    parser.add_argument("--soft-number-weight", type=float, default=0.)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.min_votes < 1 or args.bootstrap < 1:
        parser.error("Batch size, minimum votes, and bootstrap draws must be positive")
    if not np.isfinite(args.team_color_weight) or args.team_color_weight < 0:
        parser.error("Team-color weight must be nonnegative")
    if not np.isfinite(args.soft_number_weight) or args.soft_number_weight < 0:
        parser.error("Soft-number weight must be nonnegative")
    if not 0 <= args.min_score <= 1 or not 0 <= args.max_uncertainty <= 1:
        parser.error("JNR score and uncertainty gates must be in [0, 1]")
    if ((args.single_vote_min_score is None) !=
            (args.single_vote_max_uncertainty is None)):
        parser.error("Set both single-vote gates or neither")
    if (args.single_vote_min_score is not None and
            not 0 <= args.single_vote_min_score <= 1):
        parser.error("Single-vote score must be in [0, 1]")
    if (args.single_vote_max_uncertainty is not None and
            not 0 <= args.single_vote_max_uncertainty <= 1):
        parser.error("Single-vote uncertainty must be in [0, 1]")
    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    fingerprint = prediction_fingerprint(
        args.jnr_checkpoint, args.jnr_source, manifest)
    predictions = load_or_generate_predictions(
        rows, args.prediction_cache, fingerprint, args.jnr_checkpoint,
        args.jnr_source, args.device, args.batch_size)
    report = {
        "selection": (f"JNR gates and the supplied soft cue weights "
                      f"(team color={args.team_color_weight:g}, "
                      f"number={args.soft_number_weight:g}) were frozen before scoring test."
                      if args.team_color_weight or args.soft_number_weight else
                      "All JNR gates frozen before scoring test."),
        "prediction_fingerprint": fingerprint,
        "feature_cache": str(args.feature_cache),
        "gates": {"min_score": args.min_score,
                  "max_uncertainty": args.max_uncertainty,
                  "min_votes": args.min_votes,
                  "single_vote_min_score": args.single_vote_min_score,
                  "single_vote_max_uncertainty": args.single_vote_max_uncertainty,
                  "capacity_aware_single_votes": args.capacity_aware_single_votes,
                  "team_color_weight": args.team_color_weight,
                  "soft_number_weight": args.soft_number_weight},
        "splits": {},
        "caveats": [
            "Ground-truth player-by-match pools are not tracker-generated tracklets.",
            "The test split was reused during project development.",
            "The public JNR checkpoint config trains on upstream SoccerNet ReID train, valid, test, and challenge partitions, so this is not strict unseen-dataset evaluation of that external model.",
            "uncertainty-JNR is an external CC-BY-SA-4.0 dependency.",
            "Team color is an 18-bin upper-shirt HSV hue histogram and is only a soft score.",
            "Soft number evidence uses the full external JNR probability vector and is only a soft score.",
        ],
    }
    for split in ("val", "test"):
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        report["splits"][split] = evaluate_split(
            loaded, predictions[split], args.min_score,
            args.max_uncertainty, args.min_votes, args.bootstrap, args.seed,
            args.single_vote_min_score, args.single_vote_max_uncertainty,
            args.capacity_aware_single_votes, args.team_color_weight,
            args.soft_number_weight)
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
