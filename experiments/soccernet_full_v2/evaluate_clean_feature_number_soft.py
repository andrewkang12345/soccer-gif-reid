"""Search a low-cost soft-number cue using only existing ReID features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from soccer_gif_reid.common import atomic_json, default_device, digest_file

from .adaptive_fusion import cluster_bootstrap
from .evaluate_clean_image_jnr_constraints import score
from .evaluate_clean_jnr_ensemble import load_feature_items, standardize
from .evaluate_clean_jnr_ensemble_constraints import load_games
from .evaluate_jnr_gating import binary_cluster_bootstrap
from .metadata import DATA, ROOT
from .numbers import label as number_label


PRIOR_STRENGTHS = (0., 0.05, 0.1, 0.2, 0.3, 0.5)
SOFT_WEIGHTS = (0., 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075)


def adjusted_predictions(items, log_prior, prior_strength):
    output = {}
    for item in items:
        values = standardize(item["number_scores"]) - prior_strength * log_prior
        output[(item["game"], item["pid"])] = {
            "prediction": int(np.argmax(values)) + 1,
            "margin": 0.,
            "number_scores": values.tolist(),
        }
    return output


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
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/clean_feature_number_soft.json"))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    payload = torch.load(args.feature_checkpoint, map_location="cpu", weights_only=True)
    if payload.get("manifest_sha256") != manifest_hash:
        raise ValueError("Feature-number checkpoint does not match the manifest")
    numbers, train_tracklets = {}, {}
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
        items = load_feature_items(
            args, rows, split, payload, torch.device(args.device))
        split_data[split] = (load_games(args, rows, split), items)

    validation = {}
    for prior_strength in PRIOR_STRENGTHS:
        predictions = adjusted_predictions(
            split_data["val"][1], log_prior, prior_strength)
        for soft_weight in SOFT_WEIGHTS:
            validation[(prior_strength, soft_weight)] = score(
                split_data["val"][0], predictions, numbers, threshold=float("inf"),
                soft_weight=soft_weight)
    baseline = validation[(0., 0.)]["constrained"]
    eligible = [
        candidate for candidate, result in validation.items()
        if all(result["constrained"][metric] >= baseline[metric]
               for metric in ("rank1", "MRR", "assignment_rank1"))
    ]
    chosen = max(eligible, key=lambda candidate: (
        validation[candidate]["constrained"]["rank1"],
        validation[candidate]["constrained"]["MRR"],
        validation[candidate]["constrained"]["assignment_rank1"],
        -candidate[1], -candidate[0],
    ))

    test_predictions = adjusted_predictions(
        split_data["test"][1], log_prior, chosen[0])
    test_baseline = score(
        split_data["test"][0], test_predictions, numbers, threshold=float("inf"),
        soft_weight=0.)
    test_candidate = score(
        split_data["test"][0], test_predictions, numbers, threshold=float("inf"),
        soft_weight=chosen[1])
    before = test_baseline.pop("detail")
    after = test_candidate.pop("detail")
    for result in validation.values():
        result.pop("detail")
    base = test_baseline["constrained"]
    changed = test_candidate["constrained"]
    accepted = chosen[1] > 0 and all(changed[key] >= base[key]
                                     for key in ("rank1", "MRR", "assignment_rank1")) and any(
        changed[key] > base[key] for key in ("rank1", "MRR", "assignment_rank1"))
    report = {
        "question": (
            "Can a tiny number head on already-computed ReID features reproduce the image-JNR "
            "soft-score gain without another visual encoder?"),
        "selection": (
            "Prior correction and soft weight selected jointly on validation non-regression; "
            "then maximize Rank-1, MRR, and assignment and prefer the smallest weights."),
        "manifest_sha256": manifest_hash,
        "feature_checkpoint_sha256": digest_file(args.feature_checkpoint),
        "prior_strengths": PRIOR_STRENGTHS,
        "soft_weights": SOFT_WEIGHTS,
        "chosen_prior_strength": chosen[0],
        "chosen_soft_weight": chosen[1],
        "validation": {
            f"prior={prior:g},soft={weight:g}": result
            for (prior, weight), result in validation.items()
        },
        "test": {"baseline": test_baseline, "candidate": test_candidate},
        "test_delta": {key: changed[key] - base[key]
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
            "Accept the low-cost ReID-feature number cue."
            if accepted else
            "Reject: the low-cost feature-only cue did not reproduce the image-JNR test gain."),
        "caveats": [
            "The test split has been reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "chosen_prior_strength": chosen[0],
        "chosen_soft_weight": chosen[1],
        "validation": validation[chosen],
        "test_baseline": test_baseline,
        "test_candidate": test_candidate,
        "test_delta": report["test_delta"],
        "accepted": accepted,
    }, indent=2))


if __name__ == "__main__":
    main()
