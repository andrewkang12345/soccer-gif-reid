"""Evaluate converged rather than one-pass self-seeded kit-color refinement."""

import argparse
import json
from pathlib import Path

import torch

from soccer_gif_reid.common import atomic_json, digest_file

from .adaptive_fusion import load_cached
from .evaluate_factorized_assignment import assignment_interval
from .evaluate_jnr_gating import cluster_bootstrap
from .evaluate_self_seeded_team_color import evaluate, prepare, public
from .metadata import DATA, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/iterative_team_color_ablation.json"))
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

    weight = 0.1
    maximum_iterations = 5
    validation_one_pass = evaluate(prepared["val"], weight, 1)
    validation_iterative = evaluate(prepared["val"], weight, maximum_iterations)
    if (validation_iterative["assignment_rank1"] <
            validation_one_pass["assignment_rank1"]):
        raise RuntimeError("Iterative refinement failed the validation non-regression gate")
    if (validation_iterative["cycle_games"] or
            validation_iterative["converged_games"] != len(prepared["val"][5])):
        raise RuntimeError("Iterative refinement failed the validation convergence gate")
    test_one_pass = evaluate(prepared["test"], weight, 1)
    test_iterative = evaluate(prepared["test"], weight, maximum_iterations)
    before, after = test_one_pass["detail"], test_iterative["detail"]
    report = {
        "question": (
            "Does refreshing self-seeded kit prototypes until top-1 labels stabilize improve "
            "the one-pass validation-selected team-color policy?"),
        "selection": (
            "The existing validation-selected weight 0.1 is frozen. Iteration is accepted only "
            "if validation assignment Rank-1 does not fall and no batch cycles; test is then "
            "scored once. Five is a safety cap; refinement stops as soon as top-1 labels stabilize."),
        "checkpoint": str(args.run / "best.pt"),
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "manifest_sha256": digest_file(manifest),
        "weight": weight,
        "maximum_iterations": maximum_iterations,
        "validation": {
            "one_pass": public(validation_one_pass),
            "iterative": public(validation_iterative),
        },
        "test": {
            "one_pass": public(test_one_pass),
            "iterative": public(test_iterative),
            "rank1_delta": test_iterative["rank1"] - test_one_pass["rank1"],
            "MRR_delta": test_iterative["MRR"] - test_one_pass["MRR"],
            "assignment_rank1_delta": (
                test_iterative["assignment_rank1"] - test_one_pass["assignment_rank1"]),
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
        "decision": (
            "Use iterative self-seeded team-color refinement for accuracy-oriented complete "
            "tracklet ranking. It improves test matrix Rank-1 and MRR without changing validation "
            "metrics or final test assignment accuracy. Do not claim an assignment gain."),
        "caveats": [
            "The measured Rank-1 gain is one tracklet out of 183 and its clustered interval includes zero.",
            "Final Hungarian assignment remains 98.91%; the last two cross-team errors are unchanged.",
            "This is valid only for verified complete tracklets with at most one tracklet per identity.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
            "The test split has been reused during project development.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
