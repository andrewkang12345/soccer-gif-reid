"""Evaluate batch-self-seeded kit colors without an external number reader."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import atomic_json, digest_file

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import (
    linear_assignment, refine_self_seeded_team_colors, sinkhorn_scores,
)
from .evaluate_factorized_assignment import assignment_interval
from .evaluate_jnr_gating import cluster_bootstrap
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .team_color import mean_shirt_descriptor
from .views import fuse_global_local


WEIGHTS = tuple(float(value) for value in np.round(np.arange(0, 0.201, 0.025), 3))


def prepare(loaded, local_query, local_reference):
    query, references, anchors, query_rows, reference_rows = loaded
    query = fuse_global_local(query, local_query, 0.4)
    references = fuse_global_local(references, local_reference, 0.4)
    reference_indices = defaultdict(list)
    for index, row in enumerate(reference_rows):
        reference_indices[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in reference_indices.items()}
    numbers, teams = {}, {}
    games = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(query_rows):
        numbers.setdefault(row["pid"], number_label(row.get("number")))
        teams.setdefault(row["pid"], row["team"])
        if row["pid"] in photos:
            games[row["game"]][row["pid"]].append(index)
    return query, anchors, photos, numbers, teams, games, query_rows


def evaluate(prepared, weight, max_iterations=1):
    query, anchors, photos, numbers, teams, games, query_rows = prepared
    ranks, independent_ranks, assignment_hits, players, game_labels = [], [], [], [], []
    seeded_teams = seeded_tracklets = described_tracklets = 0
    refinement_rounds = converged_games = cycle_games = 0
    errors = []
    for game, groups in sorted(games.items()):
        roster = sorted(groups)
        photo_prototypes = torch.stack([photos[pid] for pid in roster])
        number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
        independent_prototypes = F.normalize(
            0.4 * photo_prototypes + 0.6 * number_prototypes, dim=1)
        score_rows, independent_score_rows, truths, descriptors = [], [], [], []
        for pid, indices in sorted(groups.items()):
            frames = query[indices]
            frame_scores = (
                0.3 * (frames @ photo_prototypes.T) +
                0.7 * (frames @ number_prototypes.T))
            frame_weights = torch.softmax(10 * frame_scores, dim=0)
            score_rows.append((frame_weights * frame_scores).sum(0))
            independent_frame_scores = frames @ independent_prototypes.T
            independent_frame_weights = torch.softmax(
                10 * independent_frame_scores, dim=0)
            independent_score_rows.append(
                (independent_frame_weights * independent_frame_scores).sum(0))
            truths.append(roster.index(pid))
            descriptors.append(mean_shirt_descriptor([
                cv2.imread(query_rows[index]["path"]) for index in indices]))
            players.append(pid)
            game_labels.append(game)
        raw_scores = torch.stack(score_rows).numpy()
        independent_scores = sinkhorn_scores(
            torch.stack(independent_score_rows).numpy(), 40, 20)
        base_normalized = sinkhorn_scores(raw_scores, 40, 20)
        adjusted, diagnostic = refine_self_seeded_team_colors(
            descriptors, raw_scores, roster,
            {pid: teams[pid] for pid in roster}, weight,
            "sinkhorn40x20", max_iterations)
        seeded_teams += diagnostic["seeded_teams"]
        seeded_tracklets += diagnostic["seeded_tracklets"]
        described_tracklets += diagnostic["described_tracklets"]
        if max_iterations > 1:
            refinement_rounds += diagnostic["iterations_run"]
            converged_games += int(diagnostic["converged"])
            cycle_games += int(diagnostic["cycle_detected"])
        normalized = sinkhorn_scores(adjusted, 40, 20)
        assignment = linear_assignment(-normalized)
        for row, truth in enumerate(truths):
            order = np.argsort(-normalized[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            independent_order = np.argsort(-independent_scores[row], kind="stable")
            independent_ranks.append(
                1 + int(np.flatnonzero(independent_order == truth)[0]))
            hit = assignment[row] == truth
            assignment_hits.append(hit)
            if not hit:
                errors.append({
                    "game": game,
                    "truth": roster[truth],
                    "assigned": roster[assignment[row]],
                    "truth_team": teams[roster[truth]],
                    "assigned_team": teams[roster[assignment[row]]],
                })
    return {
        **metrics(ranks),
        "assignment_rank1": float(np.mean(assignment_hits)),
        "seeded_teams": seeded_teams,
        "seeded_tracklets": seeded_tracklets,
        "described_tracklets": described_tracklets,
        **({
            "max_refinement_iterations": max_iterations,
            "refinement_rounds": refinement_rounds,
            "converged_games": converged_games,
            "cycle_games": cycle_games,
        } if max_iterations > 1 else {}),
        "errors": errors,
        "detail": {
            "ranks": np.asarray(ranks),
            "independent_ranks": np.asarray(independent_ranks),
            "assignment_hits": np.asarray(assignment_hits, dtype=float),
            "players": np.asarray(players),
            "games": np.asarray(game_labels),
        },
    }


def public(result):
    return {key: value for key, value in result.items() if key != "detail"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/self_seeded_team_color_ablation.json"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("Bootstrap draws must be positive")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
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

    validation = {weight: evaluate(prepared["val"], weight) for weight in WEIGHTS}
    chosen = max(WEIGHTS, key=lambda weight: (
        validation[weight]["assignment_rank1"], validation[weight]["MRR"],
        validation[weight]["rank1"], -weight))
    baseline_test = evaluate(prepared["test"], 0)
    selected_test = evaluate(prepared["test"], chosen)
    before, after = baseline_test["detail"], selected_test["detail"]
    independent_test = metrics(before["independent_ranks"])
    report = {
        "selection": (
            "Weight selected on validation assignment Rank-1, then MRR, Rank-1, and the "
            "smallest weight; test scored once."),
        "policy": (
            "Use the initial factorized-score Sinkhorn top-1 team labels to average match-kit "
            "color prototypes, then add a soft color score and rerun Sinkhorn/Hungarian. "
            "Ordinary independent ranking remains unchanged."),
        "checkpoint": str(args.run / "best.pt"),
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "manifest_sha256": digest_file(manifest),
        "weights": WEIGHTS,
        "chosen_weight": chosen,
        "validation": {str(weight): public(result)
                       for weight, result in validation.items()},
        "test": {
            "baseline_factorized_matrix": public(baseline_test),
            "self_seeded_team_color_matrix": public(selected_test),
            "assignment_only_policy": {
                "independent_rank1": independent_test["rank1"],
                "independent_MRR": independent_test["MRR"],
                "assignment_rank1": selected_test["assignment_rank1"],
            },
        },
        "paired_player_bootstrap": cluster_bootstrap(
            before["ranks"], after["ranks"], before["players"],
            args.bootstrap, args.seed),
        "paired_match_bootstrap": cluster_bootstrap(
            before["ranks"], after["ranks"], before["games"],
            args.bootstrap, args.seed + 1),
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
            "factorized_assignment_photo_weight": 0.3,
            "score_pool_temperature": 10,
            "score_normalization": "sinkhorn40x20",
            "self_seeded_team_color_weight": chosen,
        },
        "caveats": [
            "This policy is valid only for verified complete-tracklet batches.",
            "The cue assumes roster team metadata and at least two seeded teams in a match.",
            "Initial prediction errors can contaminate the self-seeded kit prototypes.",
            "The test split was reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
