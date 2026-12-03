"""Apply repeated, high-confidence clean-JNR ensemble reads as hard constraints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import torch

from soccer_gif_reid.common import atomic_json, digest_file

from .adaptive_fusion import cluster_bootstrap, load_cached
from .evaluate_clean_image_jnr_constraints import score
from .evaluate_confident_team_color import prepare_games
from .evaluate_jnr_gating import binary_cluster_bootstrap
from .evaluate_self_seeded_team_color import prepare
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .team_color import mean_shirt_hs_descriptor


def load_games(args, rows, split):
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
    return games


def predictions_for(games, confirmed):
    confirmed = {(item["game"], item["pid"]): item["prediction"] for item in confirmed}
    output = {}
    for game in games:
        for pid in game["roster"]:
            value = confirmed.get((game["game"], pid))
            output[(game["game"], pid)] = {
                "prediction": value,
                "margin": 1. if value is not None else -1.,
                "number_scores": [0.] * 99,
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--ensemble-report", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/clean_jnr_ensemble.json"))
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/clean_jnr_ensemble_constraints.json"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    ensemble = json.loads(args.ensemble_report.read_text(encoding="utf-8"))
    if ensemble.get("manifest_sha256") != digest_file(manifest):
        raise ValueError("Ensemble report does not match the manifest")
    numbers = {}
    for row in rows:
        if row["domain"] != "query":
            continue
        key = (row["game"], row["pid"])
        value = number_label(row.get("number"))
        if key in numbers and numbers[key] != value:
            raise ValueError(f"Conflicting roster number for {key}")
        numbers[key] = value

    results = {}
    details = {}
    for split in ("val", "test"):
        games = load_games(args, rows, split)
        report_split = "validation" if split == "val" else "test"
        predictions = predictions_for(games, ensemble[report_split]["confirmed"])
        result = score(games, predictions, numbers, threshold=0., soft_weight=0.)
        details[split] = result.pop("detail")
        results[split] = result

    before, after = details["test"], details["test"]
    baseline = results["test"]["baseline"]
    constrained = results["test"]["constrained"]
    accepted = all(constrained[key] >= baseline[key]
                   for key in ("rank1", "MRR", "assignment_rank1")) and any(
        constrained[key] > baseline[key]
        for key in ("rank1", "MRR", "assignment_rank1"))
    report = {
        "question": (
            "Do repeated, validation-calibrated predictions from the split-clean JNR "
            "ensemble improve the accepted HS team-color pipeline?"),
        "protocol": ensemble["protocol"],
        "manifest_sha256": digest_file(manifest),
        "ensemble_report_sha256": digest_file(args.ensemble_report),
        "minimum_confirmation_frames": ensemble["minimum_confirmation_frames"],
        "threshold": ensemble["validation"]["confirmation"]["threshold"],
        "validation": results["val"],
        "test": results["test"],
        "test_delta": {key: constrained[key] - baseline[key]
                       for key in ("rank1", "MRR", "assignment_rank1")},
        "paired_player_bootstrap": cluster_bootstrap(
            before["baseline_ranks"], after["constrained_ranks"],
            before["players"], args.bootstrap, args.seed),
        "paired_match_bootstrap": cluster_bootstrap(
            before["baseline_ranks"], after["constrained_ranks"],
            before["games"], args.bootstrap, args.seed + 1),
        "assignment_player_bootstrap": binary_cluster_bootstrap(
            before["baseline_assignment"], after["constrained_assignment"],
            before["players"], args.bootstrap, args.seed),
        "assignment_match_bootstrap": binary_cluster_bootstrap(
            before["baseline_assignment"], after["constrained_assignment"],
            before["games"], args.bootstrap, args.seed + 1),
        "accepted": accepted,
        "decision": (
            "Accept repeated clean-JNR ensemble constraints."
            if accepted else
            "Reject as an accuracy change because the safe constraints do not improve test metrics."),
        "caveats": [
            "The test split has been reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "validation": results["val"],
        "test": results["test"],
        "test_delta": report["test_delta"],
        "accepted": accepted,
    }, indent=2))


if __name__ == "__main__":
    main()
