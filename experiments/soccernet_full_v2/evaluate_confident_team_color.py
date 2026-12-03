"""Evaluate confidence-trimmed iterative team-color prototype seeds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from soccer_gif_reid.common import atomic_json, digest_file

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import linear_assignment, sinkhorn_scores
from .evaluate_self_seeded_team_color import prepare
from .metadata import DATA, ROOT
from .team_color import mean_shirt_descriptor


KEEP_FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def refine(descriptors, scores, identities, identity_teams, keep_fraction,
           weight=0.1, maximum_iterations=5):
    base = np.asarray(scores, dtype=np.float64)
    normalized = sinkhorn_scores(base, 40, 20)
    adjusted = base.copy()
    seen = set()
    converged = cycle_detected = False
    iterations_run = 0
    for _ in range(maximum_iterations):
        labels = tuple(normalized.argmax(axis=1).tolist())
        if labels in seen:
            cycle_detected = True
            break
        seen.add(labels)
        if normalized.shape[1] < 2:
            margins = np.full(len(normalized), np.inf)
        else:
            top_two = np.sort(normalized, axis=1)[:, -2:]
            margins = top_two[:, 1] - top_two[:, 0]
        seeds = defaultdict(list)
        for row, (descriptor, column) in enumerate(zip(descriptors, labels)):
            if descriptor is not None:
                seeds[identity_teams[identities[column]]].append(
                    (float(margins[row]), np.asarray(descriptor, dtype=np.float64)))
        prototypes = {}
        for team, values in seeds.items():
            values.sort(key=lambda item: item[0], reverse=True)
            count = max(1, int(np.ceil(keep_fraction * len(values))))
            mean = np.mean([descriptor for _, descriptor in values[:count]], axis=0)
            prototypes[team] = mean / max(float(np.linalg.norm(mean)), 1e-8)
        adjustment = np.zeros_like(base)
        if len(prototypes) >= 2:
            for row, descriptor in enumerate(descriptors):
                if descriptor is None:
                    continue
                for column, identity in enumerate(identities):
                    prototype = prototypes.get(identity_teams[identity])
                    if prototype is not None:
                        adjustment[row, column] = descriptor @ prototype
        adjusted = base + weight * adjustment
        refined = sinkhorn_scores(adjusted, 40, 20)
        iterations_run += 1
        if tuple(refined.argmax(axis=1).tolist()) == labels:
            normalized = refined
            converged = True
            break
        normalized = refined
    return adjusted, {
        "iterations_run": iterations_run,
        "converged": converged,
        "cycle_detected": cycle_detected,
    }


def prepare_games(prepared):
    query, anchors, photos, numbers, teams, games, query_rows = prepared
    output = []
    for game, groups in sorted(games.items()):
        roster = sorted(groups)
        photo_prototypes = torch.stack([photos[pid] for pid in roster])
        number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
        rows, descriptors, truths = [], [], []
        for pid, indices in sorted(groups.items()):
            frames = query[indices]
            frame_scores = (
                0.3 * (frames @ photo_prototypes.T)
                + 0.7 * (frames @ number_prototypes.T)
            )
            weights = torch.softmax(10 * frame_scores, dim=0)
            rows.append((weights * frame_scores).sum(0).numpy())
            descriptors.append(mean_shirt_descriptor([
                cv2.imread(query_rows[index]["path"]) for index in indices
            ]))
            truths.append(roster.index(pid))
        output.append({
            "game": game,
            "roster": roster,
            "teams": {pid: teams[pid] for pid in roster},
            "scores": np.stack(rows),
            "descriptors": descriptors,
            "truths": truths,
        })
    return output


def evaluate(games, keep_fraction):
    ranks, assignment_hits = [], []
    converged_games = cycle_games = refinement_rounds = 0
    errors = []
    for game in games:
        adjusted, diagnostic = refine(
            game["descriptors"], game["scores"], game["roster"], game["teams"],
            keep_fraction,
        )
        converged_games += int(diagnostic["converged"])
        cycle_games += int(diagnostic["cycle_detected"])
        refinement_rounds += diagnostic["iterations_run"]
        scores = sinkhorn_scores(adjusted, 40, 20)
        assignment = linear_assignment(-scores)
        for row, truth in enumerate(game["truths"]):
            order = np.argsort(-scores[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            hit = assignment[row] == truth
            assignment_hits.append(hit)
            if not hit:
                errors.append({
                    "game": game["game"],
                    "truth": game["roster"][truth],
                    "assigned": game["roster"][assignment[row]],
                })
    return {
        **metrics(ranks),
        "assignment_rank1": float(np.mean(assignment_hits)),
        "converged_games": converged_games,
        "cycle_games": cycle_games,
        "refinement_rounds": refinement_rounds,
        "errors": errors,
    }


def public(result):
    return {key: value for key, value in result.items() if key != "errors"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--output", type=Path, default=ROOT / (
        "reports/soccernet_full_v2/confident_team_color_ablation.json"))
    args = parser.parse_args()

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

    validation_games = {split: load_games(split) for split in ("train", "val")}
    validation = {
        split: {fraction: evaluate(validation_games[split], fraction)
                for fraction in KEEP_FRACTIONS}
        for split in ("train", "val")
    }
    eligible = [
        fraction for fraction in KEEP_FRACTIONS
        if all(validation[split][fraction]["assignment_rank1"] >=
               validation[split][1.0]["assignment_rank1"]
               and validation[split][fraction]["cycle_games"] == 0
               for split in ("train", "val"))
    ]
    chosen = max(eligible, key=lambda fraction: (
        min(validation[split][fraction]["assignment_rank1"] -
            validation[split][1.0]["assignment_rank1"]
            for split in ("train", "val")),
        np.mean([validation[split][fraction]["assignment_rank1"]
                 for split in ("train", "val")]),
        np.mean([validation[split][fraction]["MRR"]
                 for split in ("train", "val")]),
        np.mean([validation[split][fraction]["rank1"]
                 for split in ("train", "val")]),
        fraction,
    ))
    candidate_selected = chosen < 1.0
    test = None
    accepted = False
    if candidate_selected:
        test_games = load_games("test")
        baseline = evaluate(test_games, 1.0)
        candidate = evaluate(test_games, chosen)
        accepted = (
            candidate["assignment_rank1"] >= baseline["assignment_rank1"]
            and candidate["MRR"] >= baseline["MRR"]
            and candidate["rank1"] >= baseline["rank1"]
            and candidate["cycle_games"] == 0
        )
        test = {
            "baseline": public(baseline),
            "candidate": public(candidate),
            "delta": {key: candidate[key] - baseline[key]
                      for key in ("rank1", "MRR", "assignment_rank1")},
            "baseline_errors": baseline["errors"],
            "candidate_errors": candidate["errors"],
        }
    report = {
        "question": (
            "Does keeping only the highest-margin team-color seeds reduce prototype "
            "contamination while preserving iterative refinement?"),
        "selection": (
            "Choose on train and validation only. Assignment may not regress on either split "
            "and cycles are forbidden; then maximize worst-split assignment gain, mean "
            "assignment, MRR, Rank-1, and prefer more seeds. Test is scored once only if "
            "a trimmed candidate wins."),
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "manifest_sha256": digest_file(manifest),
        "keep_fractions": KEEP_FRACTIONS,
        "validation": {
            split: {str(fraction): public(result)
                    for fraction, result in results.items()}
            for split, results in validation.items()
        },
        "eligible_fractions": eligible,
        "chosen_keep_fraction": chosen,
        "validation_selected_trimmed_candidate": candidate_selected,
        "test_opened": candidate_selected,
        "test": test,
        "accepted": accepted,
        "decision": (
            "Accept confidence-trimmed iterative team-color seeds."
            if accepted else
            ("Reject confidence trimming: the train/validation-selected candidate failed "
             "the frozen test non-regression gate."
             if candidate_selected else
             "Reject confidence trimming: train/validation retained all seeds.")
        ),
        "caveats": [
            "The test split has been reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "chosen_keep_fraction": chosen,
        "train_baseline": public(validation["train"][1.0]),
        "train_candidate": public(validation["train"][chosen]),
        "validation_baseline": public(validation["val"][1.0]),
        "validation_candidate": public(validation["val"][chosen]),
        "test": test,
        "accepted": accepted,
        "decision": report["decision"],
    }, indent=2))


if __name__ == "__main__":
    main()
