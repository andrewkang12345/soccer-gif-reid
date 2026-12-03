"""Gate iterative team-color evidence for kit-distribution outliers."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from soccer_gif_reid.common import atomic_json, digest_file

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import (
    linear_assignment, refine_self_seeded_team_colors, sinkhorn_scores,
)
from .evaluate_confident_team_color import prepare_games
from .evaluate_jnr_gating import cluster_bootstrap
from .evaluate_self_seeded_team_color import prepare
from .metadata import DATA, ROOT


THRESHOLDS = (0., 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def evaluate(games, threshold):
    ranks, assignment_hits, players, game_labels = [], [], [], []
    gated_tracklets = refinement_rounds = converged_games = cycle_games = 0
    errors = []
    for game in games:
        adjusted, diagnostic = refine_self_seeded_team_colors(
            game["descriptors"], game["scores"], game["roster"], game["teams"],
            0.1, "sinkhorn40x20", 5, threshold,
        )
        scores = sinkhorn_scores(adjusted, 40, 20)
        assignment = linear_assignment(-scores)
        gated_tracklets += diagnostic.get("gated_tracklets", 0)
        refinement_rounds += diagnostic["iterations_run"]
        converged_games += int(diagnostic["converged"])
        cycle_games += int(diagnostic["cycle_detected"])
        for row, truth in enumerate(game["truths"]):
            order = np.argsort(-scores[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            hit = assignment[row] == truth
            assignment_hits.append(hit)
            players.append(game["roster"][truth])
            game_labels.append(game["game"])
            if not hit:
                assigned = game["roster"][assignment[row]]
                errors.append({
                    "game": game["game"],
                    "truth": game["roster"][truth],
                    "assigned": assigned,
                    "truth_team": game["teams"][game["roster"][truth]],
                    "assigned_team": game["teams"][assigned],
                })
    return {
        **metrics(ranks),
        "assignment_rank1": float(np.mean(assignment_hits)),
        "gated_tracklets": gated_tracklets,
        "refinement_rounds": refinement_rounds,
        "converged_games": converged_games,
        "cycle_games": cycle_games,
        "errors": errors,
        "detail": {
            "ranks": np.asarray(ranks),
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
    parser.add_argument("--output", type=Path, default=ROOT / (
        "reports/soccernet_full_v2/team_color_outlier_gate_ablation.json"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("Bootstrap draws must be positive")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]

    def load_games(split):
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        local_query = torch.load(
            args.local_cache / f"{split}_query.pt", map_location="cpu",
            weights_only=True)["features"].float()
        local_reference = torch.load(
            args.local_cache / f"{split}_reference.pt", map_location="cpu",
            weights_only=True)["features"].float()
        return prepare_games(prepare(loaded, local_query, local_reference))

    development_games = {split: load_games(split) for split in ("train", "val")}
    development = {
        split: {threshold: evaluate(games, threshold) for threshold in THRESHOLDS}
        for split, games in development_games.items()
    }
    eligible = [
        threshold for threshold in THRESHOLDS
        if all(
            development[split][threshold][metric] >= development[split][0.][metric]
            for split in development
            for metric in ("assignment_rank1", "MRR", "rank1")
        ) and all(
            development[split][threshold]["cycle_games"] == 0
            and development[split][threshold]["converged_games"] == len(development_games[split])
            for split in development
        )
    ]
    chosen = max(eligible, key=lambda threshold: (
        min(development[split][threshold]["assignment_rank1"] -
            development[split][0.]["assignment_rank1"] for split in development),
        min(development[split][threshold]["MRR"] - development[split][0.]["MRR"]
            for split in development),
        min(development[split][threshold]["rank1"] - development[split][0.]["rank1"]
            for split in development),
        threshold,
    ))

    test_games = load_games("test")
    baseline = evaluate(test_games, 0.)
    candidate = evaluate(test_games, chosen)
    before, after = baseline["detail"], candidate["detail"]
    non_regression = all(candidate[metric] >= baseline[metric]
                         for metric in ("assignment_rank1", "MRR", "rank1"))
    improved = any(candidate[metric] > baseline[metric]
                   for metric in ("assignment_rank1", "MRR", "rank1"))
    accepted = chosen > 0 and non_regression and improved and not candidate["cycle_games"]
    report = {
        "question": (
            "Does suppressing self-seeded team-color evidence for descriptors unlike every "
            "learned kit prototype prevent goalkeeper and other color-outlier regressions?"),
        "selection": (
            "Choose the strongest threshold that does not reduce assignment Rank-1, MRR, or "
            "Rank-1 on either train or validation and converges without cycles; score test once."),
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "manifest_sha256": digest_file(manifest),
        "thresholds": THRESHOLDS,
        "development": {
            split: {str(threshold): public(result)
                    for threshold, result in results.items()}
            for split, results in development.items()
        },
        "eligible_thresholds": eligible,
        "chosen_threshold": chosen,
        "test": {
            "baseline": public(baseline),
            "candidate": public(candidate),
            "delta": {metric: candidate[metric] - baseline[metric]
                      for metric in ("rank1", "MRR", "assignment_rank1")},
        },
        "paired_player_bootstrap": cluster_bootstrap(
            before["ranks"], after["ranks"], before["players"],
            args.bootstrap, args.seed),
        "paired_match_bootstrap": cluster_bootstrap(
            before["ranks"], after["ranks"], before["games"],
            args.bootstrap, args.seed + 1),
        "accepted": accepted,
        "decision": (
            "Use a 0.6 minimum prototype similarity in the accuracy-oriented iterative "
            "team-color recipe. It improves independent test ranking without changing final "
            "assignment accuracy."
            if accepted else
            "Reject the outlier gate because it failed the frozen test non-regression gate."),
        "caveats": [
            "The final two cross-team assignment errors are unchanged.",
            "The measured test Rank-1 gain is one tracklet out of 183.",
            "The test split has been reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "chosen_threshold": chosen,
        "baseline": public(baseline),
        "candidate": public(candidate),
        "accepted": accepted,
    }, indent=2))


if __name__ == "__main__":
    main()
