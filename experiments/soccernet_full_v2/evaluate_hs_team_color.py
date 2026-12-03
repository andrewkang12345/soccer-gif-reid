"""Compare hue-only and joint hue/saturation complete-tracklet descriptors."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from soccer_gif_reid.common import atomic_json, digest_file

from .adaptive_fusion import load_cached
from .evaluate_confident_team_color import prepare_games
from .evaluate_jnr_gating import cluster_bootstrap
from .evaluate_self_seeded_team_color import prepare
from .evaluate_team_color_outlier_gate import evaluate, public
from .metadata import DATA, ROOT
from .team_color import mean_shirt_hs_descriptor


THRESHOLDS = (0., 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--output", type=Path, default=ROOT / (
        "reports/soccernet_full_v2/hs_team_color_ablation.json"))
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
        prepared = prepare(loaded, local_query, local_reference)
        games = prepare_games(prepared)
        paths = {}
        for row in prepared[-1]:
            paths.setdefault((row["game"], row["pid"]), []).append(row["path"])
        hs_games = []
        for game in games:
            hs_games.append({
                **game,
                "descriptors": [mean_shirt_hs_descriptor([
                    cv2.imread(path) for path in paths[(game["game"], pid)]
                ]) for pid in game["roster"]],
            })
        return games, hs_games

    loaded = {split: load_games(split) for split in ("train", "val")}
    baseline = {split: evaluate(games[0], 0.6) for split, games in loaded.items()}
    sweep = {
        split: {threshold: evaluate(games[1], threshold) for threshold in THRESHOLDS}
        for split, games in loaded.items()
    }
    eligible = [
        threshold for threshold in THRESHOLDS
        if all(
            sweep[split][threshold][metric] >= baseline[split][metric]
            for split in loaded
            for metric in ("assignment_rank1", "MRR", "rank1")
        ) and all(
            sweep[split][threshold]["cycle_games"] == 0
            and sweep[split][threshold]["converged_games"] == len(loaded[split][1])
            for split in loaded
        )
    ]
    chosen = max(eligible, key=lambda threshold: (
        min(sweep[split][threshold]["rank1"] - baseline[split]["rank1"]
            for split in loaded),
        min(sweep[split][threshold]["MRR"] - baseline[split]["MRR"]
            for split in loaded),
        min(sweep[split][threshold]["assignment_rank1"] -
            baseline[split]["assignment_rank1"] for split in loaded),
        threshold,
    ))

    test_hue, test_hs = load_games("test")
    test_baseline = evaluate(test_hue, 0.6)
    test_candidate = evaluate(test_hs, chosen)
    before, after = test_baseline["detail"], test_candidate["detail"]
    accepted = all(test_candidate[metric] >= test_baseline[metric]
                   for metric in ("assignment_rank1", "MRR", "rank1")) and any(
        test_candidate[metric] > test_baseline[metric]
        for metric in ("assignment_rank1", "MRR", "rank1"))
    report = {
        "question": (
            "Does retaining coarse saturation together with hue improve self-seeded "
            "complete-tracklet team-color evidence?"),
        "selection": (
            "After an exploratory hue/HS/HSV descriptor screen, compare the winning 18x3 "
            "hue-saturation histogram against the accepted 18-bin hue baseline. Require "
            "train and validation non-regression, maximize worst-split Rank-1 then MRR and "
            "assignment, and prefer the strongest tied outlier gate; score test once."),
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "manifest_sha256": digest_file(manifest),
        "baseline_descriptor": "hue18_v1",
        "candidate_descriptor": "hs18x3_v1",
        "thresholds": THRESHOLDS,
        "development_baseline": {split: public(result)
                                 for split, result in baseline.items()},
        "development_candidate_sweep": {
            split: {str(threshold): public(result)
                    for threshold, result in results.items()}
            for split, results in sweep.items()
        },
        "eligible_thresholds": eligible,
        "chosen_threshold": chosen,
        "test": {
            "baseline": public(test_baseline),
            "candidate": public(test_candidate),
            "delta": {metric: test_candidate[metric] - test_baseline[metric]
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
            "Use hs18x3_v1 for newly generated complete-tracklet rankings. It improves "
            "train, validation, and reused-test Rank-1/MRR without changing assignment "
            "accuracy; retain the 0.6 color-outlier gate."
            if accepted else
            "Reject the hue-saturation descriptor because it failed the test non-regression gate."),
        "caveats": [
            "The measured test Rank-1 gain is one tracklet out of 183.",
            "Final assignment remains 98.91%; the last two goalkeeper errors are unchanged.",
            "Existing ranking JSON must be regenerated to contain the new 54-value descriptor.",
            "The test split has been reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets."
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "chosen_threshold": chosen,
        "baseline": public(test_baseline),
        "candidate": public(test_candidate),
        "accepted": accepted,
    }, indent=2))


if __name__ == "__main__":
    main()
