"""Test the split-clean JNR ensemble as a small soft identity-score cue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from soccer_gif_reid.common import atomic_json, default_device, digest_file

from .adaptive_fusion import cluster_bootstrap
from .evaluate_clean_image_jnr_constraints import score
from .evaluate_clean_jnr_ensemble import (
    ImageNumberModel, fuse, load_feature_items, standardize,
)
from .evaluate_clean_jnr_ensemble_constraints import load_games
from .evaluate_jnr_gating import binary_cluster_bootstrap
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .train_clean_image_jnr import evaluate as evaluate_image


SOFT_WEIGHTS = (0., 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075)
ASSIGNMENT_POLICIES = ("hungarian", "greedy_regret")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--feature-checkpoint", type=Path, default=(
        ROOT / "runs/soccernet_full_v8/clean_factorized_jnr.pt"))
    parser.add_argument("--image-checkpoint", type=Path, default=(
        ROOT / "runs/soccernet_full_v8/clean_image_jnr_self_paced.pt"))
    parser.add_argument("--ensemble-report", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/clean_jnr_self_paced_ensemble.json"))
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/clean_jnr_self_paced_soft.json"))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    ensemble = json.loads(args.ensemble_report.read_text(encoding="utf-8"))
    if ensemble.get("manifest_sha256") != manifest_hash:
        raise ValueError("Ensemble report does not match the manifest")
    feature_payload = torch.load(
        args.feature_checkpoint, map_location="cpu", weights_only=True)
    image_payload = torch.load(args.image_checkpoint, map_location="cpu", weights_only=True)
    if (feature_payload.get("manifest_sha256") != manifest_hash or
            image_payload.get("manifest_sha256") != manifest_hash):
        raise ValueError("JNR checkpoints do not match the manifest")
    image_model = ImageNumberModel(pretrained=False)
    image_model.load_state_dict(image_payload["state_dict"])
    image_model.to(args.device).eval()

    train_tracklets = {}
    numbers = {}
    for row in rows:
        if row["domain"] != "query":
            continue
        value = number_label(row.get("number"))
        numbers[(row["game"], row["pid"])] = value
        if row["split"] == "train":
            train_tracklets.setdefault((row["game"], row["pid"]), value)
    counts = np.bincount(list(train_tracklets.values()), minlength=100)[1:]
    log_prior = standardize(np.log(counts + 1.))

    split_data = {}
    for split in ("val", "test"):
        split_rows = [row for row in rows
                      if row["split"] == split and row["domain"] == "query"]
        image_items = evaluate_image(
            image_model, split_rows, torch.device(args.device), args.batch_size, 0,
            include_scores=True)
        feature_items = load_feature_items(
            args, rows, split, feature_payload, torch.device(args.device))
        items = fuse(
            image_items, feature_items, split_rows,
            ensemble["chosen_image_weight"], log_prior,
            ensemble["chosen_prior_strength"])
        predictions = {(item["game"], item["pid"]): item for item in items}
        split_data[split] = (load_games(args, rows, split), predictions)

    validation = {
        (weight, policy): score(
            *split_data["val"], numbers, threshold=float("inf"),
            soft_weight=weight, assignment_policy=policy)
        for weight in SOFT_WEIGHTS for policy in ASSIGNMENT_POLICIES
    }
    baseline_validation = validation[(0., "hungarian")]["constrained"]
    eligible = [
        candidate for candidate, result in validation.items()
        if all(result["constrained"][metric] >= baseline_validation[metric]
               for metric in ("rank1", "MRR", "assignment_rank1"))
    ]
    chosen = max(eligible, key=lambda candidate: (
        validation[candidate]["constrained"]["rank1"],
        validation[candidate]["constrained"]["MRR"],
        validation[candidate]["constrained"]["assignment_rank1"],
        candidate[1] == "hungarian",
        -candidate[0],
    ))
    test_baseline = score(
        *split_data["test"], numbers, threshold=float("inf"), soft_weight=0.,
        assignment_policy="hungarian")
    test_candidate = score(
        *split_data["test"], numbers, threshold=float("inf"),
        soft_weight=chosen[0], assignment_policy=chosen[1])
    before = test_baseline.pop("detail")
    after = test_candidate.pop("detail")
    for result in validation.values():
        result.pop("detail")
    baseline = test_baseline["constrained"]
    candidate = test_candidate["constrained"]
    accepted = chosen != (0., "hungarian") and all(candidate[key] >= baseline[key]
                                  for key in ("rank1", "MRR", "assignment_rank1")) and any(
        candidate[key] > baseline[key]
        for key in ("rank1", "MRR", "assignment_rank1"))
    report = {
        "question": (
            "Can the improved split-clean JNR distribution safely contribute as a small "
            "soft score to the accepted HS team-color pipeline?"),
        "selection": (
            "Choose on validation only; Rank-1, MRR, and assignment may not regress, then "
            "maximize them in that order and prefer the smallest weight."),
        "manifest_sha256": manifest_hash,
        "ensemble_report_sha256": digest_file(args.ensemble_report),
        "soft_weights": SOFT_WEIGHTS,
        "assignment_policies": ASSIGNMENT_POLICIES,
        "eligible_candidates": [
            {"weight": weight, "assignment_policy": policy}
            for weight, policy in eligible
        ],
        "chosen_weight": chosen[0],
        "chosen_assignment_policy": chosen[1],
        "validation": {
            f"weight={weight:g},assignment={policy}": result
            for (weight, policy), result in validation.items()
        },
        "test": {"baseline": test_baseline, "candidate": test_candidate},
        "test_delta": {key: candidate[key] - baseline[key]
                       for key in ("rank1", "MRR", "assignment_rank1")},
        "paired_player_bootstrap": cluster_bootstrap(
            before["constrained_ranks"], after["constrained_ranks"],
            before["players"], args.bootstrap, args.seed),
        "paired_match_bootstrap": cluster_bootstrap(
            before["constrained_ranks"], after["constrained_ranks"],
            before["games"], args.bootstrap, args.seed + 1),
        "assignment_player_bootstrap": binary_cluster_bootstrap(
            before["constrained_assignment"], after["constrained_assignment"],
            before["players"], args.bootstrap, args.seed),
        "assignment_match_bootstrap": binary_cluster_bootstrap(
            before["constrained_assignment"], after["constrained_assignment"],
            before["games"], args.bootstrap, args.seed + 1),
        "accepted": accepted,
        "decision": (
            "Accept the validation-selected split-clean soft number cue."
            if accepted else
            "Reject the split-clean soft number cue because it did not pass the frozen test non-regression gate."),
        "caveats": [
            "The test split has been reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "chosen_weight": chosen[0],
        "chosen_assignment_policy": chosen[1],
        "validation": validation[chosen],
        "test_baseline": test_baseline,
        "test_candidate": test_candidate,
        "test_delta": report["test_delta"],
        "accepted": accepted,
    }, indent=2))


if __name__ == "__main__":
    main()
