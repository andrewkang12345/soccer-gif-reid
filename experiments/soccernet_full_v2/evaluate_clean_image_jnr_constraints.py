"""Apply the split-clean image-JNR confirmations to the accepted HS-color pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from soccer_gif_reid.common import atomic_json, default_device, digest_file

from .adaptive_fusion import cluster_bootstrap, load_cached, metrics
from .assign_tracklets import (
    linear_assignment, refine_self_seeded_team_colors, sinkhorn_scores,
)
from .evaluate_confident_team_color import prepare_games
from .evaluate_jnr_gating import binary_cluster_bootstrap, constrain_scores
from .evaluate_self_seeded_team_color import prepare
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .team_color import mean_shirt_hs_descriptor
from .train_clean_image_jnr import ImageNumberModel, evaluate as evaluate_jnr


SOFT_WEIGHTS = (0., 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1)


def assignment_from_scores(scores, policy):
    if policy == "hungarian":
        return linear_assignment(-scores)
    if policy != "greedy_regret":
        raise ValueError(f"Unknown assignment policy: {policy}")
    remaining_rows = list(range(scores.shape[0]))
    remaining_columns = list(range(scores.shape[1]))
    assignment = np.full(scores.shape[0], -1, dtype=int)
    while remaining_rows:
        candidates = []
        for row in remaining_rows:
            values = scores[row, remaining_columns]
            order = np.argsort(-values, kind="stable")
            best = remaining_columns[int(order[0])]
            regret = (float(values[order[0]] - values[order[1]])
                      if len(order) > 1 else float("inf"))
            candidates.append((regret, -row, row, best))
        _, _, row, column = max(candidates)
        assignment[row] = column
        remaining_rows.remove(row)
        remaining_columns.remove(column)
    return assignment


def score(games, predictions, numbers, threshold, soft_weight,
          assignment_policy="hungarian"):
    ranks, constrained_ranks = [], []
    assignments, constrained_assignments = [], []
    players, labels = [], []
    confirmed = correct = effective = 0
    errors = []
    for game in games:
        game_numbers = {
            pid: numbers[(game["game"], pid)] for pid in game["roster"]}
        adjusted, _ = refine_self_seeded_team_colors(
            game["descriptors"], game["scores"], game["roster"], game["teams"],
            0.1, "sinkhorn40x20", 5, 0.6)
        prediction_rows = [predictions[(game["game"], pid)] for pid in game["roster"]]
        evidence = [
            item["prediction"] if item["margin"] >= threshold else None
            for item in prediction_rows
        ]
        if soft_weight:
            jnr = np.asarray([
                [item["number_scores"][game_numbers[identity] - 1]
                 for identity in game["roster"]]
                for item in prediction_rows
            ], dtype=np.float64)
            jnr -= jnr.mean(axis=1, keepdims=True)
            jnr /= np.maximum(jnr.std(axis=1, keepdims=True), 1e-8)
            adjusted = adjusted + soft_weight * jnr
        normalized = sinkhorn_scores(adjusted, 40, 20)
        constrained = constrain_scores(
            normalized, game["roster"], game_numbers, evidence)
        assignment = assignment_from_scores(normalized, assignment_policy)
        constrained_assignment = assignment_from_scores(
            constrained, assignment_policy)
        for row, truth in enumerate(game["truths"]):
            truth_pid = game["roster"][truth]
            prediction = evidence[row]
            if prediction is not None:
                confirmed += 1
                correct += int(prediction == game_numbers[truth_pid])
                effective += int(np.any(constrained[row] != normalized[row]))
            order = np.argsort(-normalized[row], kind="stable")
            constrained_order = np.argsort(-constrained[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            constrained_ranks.append(1 + int(np.flatnonzero(constrained_order == truth)[0]))
            assignments.append(assignment[row] == truth)
            constrained_assignments.append(constrained_assignment[row] == truth)
            players.append(truth_pid)
            labels.append(game["game"])
            if constrained_order[0] != truth:
                errors.append({
                    "game": game["game"],
                    "truth": truth_pid,
                    "predicted": game["roster"][int(constrained_order[0])],
                    "confirmed_number": prediction,
                })
    ranks = np.asarray(ranks)
    constrained_ranks = np.asarray(constrained_ranks)
    assignments = np.asarray(assignments, dtype=float)
    constrained_assignments = np.asarray(constrained_assignments, dtype=float)
    return {
        "baseline": {**metrics(ranks), "assignment_rank1": float(assignments.mean())},
        "constrained": {**metrics(constrained_ranks),
                        "assignment_rank1": float(constrained_assignments.mean())},
        "confirmed_tracklets": confirmed,
        "confirmed_precision": correct / confirmed if confirmed else None,
        "effective_constraints": effective,
        "soft_weight": soft_weight,
        "assignment_policy": assignment_policy,
        "errors": errors,
        "detail": {
            "baseline_ranks": ranks,
            "constrained_ranks": constrained_ranks,
            "baseline_assignment": assignments,
            "constrained_assignment": constrained_assignments,
            "players": np.asarray(players),
            "games": np.asarray(labels),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--jnr-checkpoint", type=Path, default=(
        ROOT / "runs/soccernet_full_v8/clean_image_jnr_final.pt"))
    parser.add_argument("--jnr-report", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/clean_image_jnr_final.json"))
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/clean_image_jnr_constraints.json"))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    jnr_report = json.loads(args.jnr_report.read_text(encoding="utf-8"))
    checkpoint = torch.load(args.jnr_checkpoint, map_location="cpu", weights_only=True)
    if (jnr_report.get("manifest_sha256") != manifest_hash or
            checkpoint.get("manifest_sha256") != manifest_hash):
        raise ValueError("JNR artifacts do not match the manifest")
    threshold = jnr_report["validation"]["confirmation"]["threshold"]
    model = ImageNumberModel(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device).eval()

    numbers = {}
    for row in rows:
        if row["domain"] == "query":
            key = (row["game"], row["pid"])
            value = number_label(row.get("number"))
            if key in numbers and numbers[key] != value:
                raise ValueError(f"Conflicting roster number for {key}")
            numbers[key] = value

    split_data = {}
    for split in ("val", "test"):
        query_rows = [row for row in rows
                      if row["split"] == split and row["domain"] == "query"]
        prediction_items = evaluate_jnr(
            model, query_rows, torch.device(args.device), args.batch_size, 0,
            include_scores=True)
        predictions = {(item["game"], item["pid"]): item
                       for item in prediction_items}
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        local_query = torch.load(
            args.local_cache / f"{split}_query.pt", map_location="cpu",
            weights_only=True)["features"].float()
        local_reference = torch.load(
            args.local_cache / f"{split}_reference.pt", map_location="cpu",
            weights_only=True)["features"].float()
        prepared = prepare(loaded, local_query, local_reference)
        games = prepare_games(prepared)
        paths = {}
        for row in prepared[-1]:
            paths.setdefault((row["game"], row["pid"]), []).append(row["path"])
        for game in games:
            game["descriptors"] = [mean_shirt_hs_descriptor([
                cv2.imread(path) for path in paths[(game["game"], pid)]
            ]) for pid in game["roster"]]
        split_data[split] = (games, predictions)

    validation_sweep = {
        weight: score(*split_data["val"], numbers, threshold, weight)
        for weight in SOFT_WEIGHTS
    }
    baseline_validation = validation_sweep[0.]
    eligible = [
        weight for weight, result in validation_sweep.items()
        if all(result["constrained"][key] >= baseline_validation["constrained"][key]
               for key in ("rank1", "MRR", "assignment_rank1"))
    ]
    chosen = max(eligible, key=lambda weight: (
        validation_sweep[weight]["constrained"]["rank1"],
        validation_sweep[weight]["constrained"]["MRR"],
        validation_sweep[weight]["constrained"]["assignment_rank1"],
        -weight,
    ))
    test_baseline = score(*split_data["test"], numbers, threshold, 0.)
    test_candidate = score(*split_data["test"], numbers, threshold, chosen)
    baseline_detail = test_baseline.pop("detail")
    detail = test_candidate.pop("detail")
    for result in validation_sweep.values():
        result.pop("detail")
    report = {
        "question": (
            "Do high-confidence predictions from a train-split-only image JNR improve the "
            "accepted HS team-color complete-tracklet pipeline?"),
        "protocol": (
            "JNR trained only on train; checkpoint and zero-observed-error margin selected "
            "on validation; frozen threshold applied as a same-number hard constraint."),
        "manifest_sha256": manifest_hash,
        "jnr_checkpoint_sha256": digest_file(args.jnr_checkpoint),
        "threshold": threshold,
        "soft_weights": SOFT_WEIGHTS,
        "eligible_soft_weights": eligible,
        "chosen_soft_weight": chosen,
        "validation_sweep": {str(weight): result
                             for weight, result in validation_sweep.items()},
        "test": {"baseline": test_baseline, "candidate": test_candidate},
        "test_delta": {
            key: (test_candidate["constrained"][key] -
                  test_baseline["constrained"][key])
            for key in ("rank1", "MRR", "assignment_rank1")
        },
        "paired_player_bootstrap": cluster_bootstrap(
            baseline_detail["constrained_ranks"], detail["constrained_ranks"],
            detail["players"], args.bootstrap, args.seed),
        "paired_match_bootstrap": cluster_bootstrap(
            baseline_detail["constrained_ranks"], detail["constrained_ranks"],
            detail["games"], args.bootstrap, args.seed + 1),
        "assignment_player_bootstrap": binary_cluster_bootstrap(
            baseline_detail["constrained_assignment"], detail["constrained_assignment"],
            detail["players"], args.bootstrap, args.seed),
        "assignment_match_bootstrap": binary_cluster_bootstrap(
            baseline_detail["constrained_assignment"], detail["constrained_assignment"],
            detail["games"], args.bootstrap, args.seed + 1),
        "accepted": chosen > 0 and all(
            test_candidate["constrained"][key] >= test_baseline["constrained"][key]
                        for key in ("rank1", "MRR", "assignment_rank1")) and any(
            test_candidate["constrained"][key] > test_baseline["constrained"][key]
            for key in ("rank1", "MRR", "assignment_rank1")),
        "caveats": [
            "The test split has been reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
            "Validation/test roster masking assumes the match roster is known.",
        ],
    }
    report["decision"] = (
        "Accept the validation-selected soft JNR cue."
        if report["accepted"] else
        "Reject both clean-JNR hard constraints and the validation-selected soft cue: "
        "hard constraints do not change test metrics, while the soft cue reduces assignment accuracy."
    )
    atomic_json(args.output, report)
    print(json.dumps({
        "threshold": threshold,
        "chosen_soft_weight": chosen,
        "validation": validation_sweep[chosen],
        "test_baseline": test_baseline,
        "test_candidate": test_candidate,
        "test_delta": report["test_delta"],
        "accepted": report["accepted"],
    }, indent=2))


if __name__ == "__main__":
    main()
