"""Amplify photo evidence only within duplicate jersey-number groups.

Factorized complete-tracklet scoring uses 0.3 photo and 0.7 number evidence.
When two roster identities share a number, their number columns are identical and
the useful within-group photo difference is attenuated.  This ablation adds a
zero-mean photo contrast inside each repeated-number group, preserving the
group's average score against all other numbers.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from soccer_gif_reid.common import atomic_json, digest_file

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import (
    linear_assignment, refine_self_seeded_team_colors, sinkhorn_scores,
)
from .evaluate_self_seeded_team_color import prepare
from .metadata import DATA, ROOT
from .team_color import mean_shirt_descriptor


CONTRAST_WEIGHTS = (0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def prepare_games(prepared):
    query, anchors, photos, numbers, teams, games, query_rows = prepared
    output = []
    for game, groups in sorted(games.items()):
        roster = sorted(groups)
        photo_prototypes = torch.stack([photos[pid] for pid in roster])
        number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
        number_groups = defaultdict(list)
        for column, pid in enumerate(roster):
            number_groups[numbers[pid]].append(column)
        repeated_groups = [columns for columns in number_groups.values()
                           if len(columns) > 1]
        rows = []
        for pid, indices in sorted(groups.items()):
            frames = query[indices]
            photo_scores = frames @ photo_prototypes.T
            number_scores = frames @ number_prototypes.T
            contrast = torch.zeros_like(photo_scores)
            for columns in repeated_groups:
                values = photo_scores[:, columns]
                contrast[:, columns] = values - values.mean(dim=1, keepdim=True)
            rows.append({
                "base_frames": 0.3 * photo_scores + 0.7 * number_scores,
                "contrast_frames": contrast,
                "descriptor": mean_shirt_descriptor([
                    cv2.imread(query_rows[index]["path"]) for index in indices
                ]),
                "truth": roster.index(pid),
            })
        output.append({
            "game": game,
            "roster": roster,
            "numbers": [numbers[pid] for pid in roster],
            "teams": {pid: teams[pid] for pid in roster},
            "rows": rows,
            "repeated_number_groups": len(repeated_groups),
        })
    return output


def evaluate(games, contrast_weight):
    ranks, assignment_hits, players, game_labels = [], [], [], []
    errors = []
    for game in games:
        pooled = []
        for row in game["rows"]:
            frame_scores = (
                row["base_frames"] + contrast_weight * row["contrast_frames"]
            )
            weights = torch.softmax(10 * frame_scores, dim=0)
            pooled.append((weights * frame_scores).sum(0).numpy())
        adjusted, diagnostic = refine_self_seeded_team_colors(
            [row["descriptor"] for row in game["rows"]], np.stack(pooled),
            game["roster"], game["teams"], 0.1, "sinkhorn40x20", 5,
        )
        if diagnostic["cycle_detected"] or not diagnostic["converged"]:
            raise RuntimeError(f"Team-color refinement did not converge for {game['game']}")
        scores = sinkhorn_scores(adjusted, 40, 20)
        assignment = linear_assignment(-scores)
        for row_index, row in enumerate(game["rows"]):
            truth = row["truth"]
            order = np.argsort(-scores[row_index], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            hit = assignment[row_index] == truth
            assignment_hits.append(hit)
            pid = game["roster"][truth]
            players.append(pid)
            game_labels.append(game["game"])
            if not hit:
                errors.append({
                    "game": game["game"],
                    "truth": pid,
                    "assigned": game["roster"][assignment[row_index]],
                    "number": int(game["numbers"][truth]),
                })
    return {
        **metrics(ranks),
        "assignment_rank1": float(np.mean(assignment_hits)),
        "errors": errors,
        "detail": {
            "ranks": np.asarray(ranks),
            "assignment_hits": np.asarray(assignment_hits, dtype=bool),
            "players": np.asarray(players),
            "games": np.asarray(game_labels),
        },
    }

def public(result):
    return {key: value for key, value in result.items()
            if key not in ("detail", "errors")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--output", type=Path, default=ROOT / (
        "reports/soccernet_full_v2/duplicate_number_contrast_ablation.json"))
    args = parser.parse_args()

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    prepared = {}
    for split in ("train", "val"):
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        local_query = torch.load(
            args.local_cache / f"{split}_query.pt", map_location="cpu",
            weights_only=True)["features"].float()
        local_reference = torch.load(
            args.local_cache / f"{split}_reference.pt", map_location="cpu",
            weights_only=True)["features"].float()
        prepared[split] = prepare_games(prepare(loaded, local_query, local_reference))

    validation = {
        split: {weight: evaluate(prepared[split], weight)
                for weight in CONTRAST_WEIGHTS}
        for split in ("train", "val")
    }
    eligible = [
        weight for weight in CONTRAST_WEIGHTS
        if all(validation[split][weight]["assignment_rank1"] >=
               validation[split][0.0]["assignment_rank1"]
               for split in ("train", "val"))
    ]
    chosen = max(eligible, key=lambda weight: (
        min(validation[split][weight]["assignment_rank1"] -
            validation[split][0.0]["assignment_rank1"]
            for split in ("train", "val")),
        np.mean([validation[split][weight]["assignment_rank1"]
                 for split in ("train", "val")]),
        np.mean([validation[split][weight]["MRR"]
                 for split in ("train", "val")]),
        np.mean([validation[split][weight]["rank1"]
                 for split in ("train", "val")]),
        -weight,
    ))
    candidate_selected = chosen > 0
    test = None
    accepted = False
    if candidate_selected:
        loaded = load_cached(args.run, args.feature_cache, "test", rows)[:-1]
        local_query = torch.load(
            args.local_cache / "test_query.pt", map_location="cpu",
            weights_only=True)["features"].float()
        local_reference = torch.load(
            args.local_cache / "test_reference.pt", map_location="cpu",
            weights_only=True)["features"].float()
        test_games = prepare_games(prepare(loaded, local_query, local_reference))
        baseline = evaluate(test_games, 0.0)
        candidate = evaluate(test_games, chosen)
        accepted = (
            candidate["assignment_rank1"] >= baseline["assignment_rank1"]
            and candidate["MRR"] >= baseline["MRR"]
            and candidate["rank1"] >= baseline["rank1"]
        )
        test = {
            "baseline": public(baseline),
            "candidate": public(candidate),
            "delta": {key: candidate[key] - baseline[key]
                      for key in ("rank1", "MRR", "assignment_rank1")},
        }

    report = {
        "question": (
            "Can zero-mean photo contrast separate identities that share a jersey number "
            "without changing the number group's average score?"),
        "selection": (
            "Choose on train and validation only. Assignment may not regress on either split; "
            "then maximize worst-split assignment gain, mean assignment, MRR, Rank-1, and "
            "prefer the lower weight. Test remains unopened if zero wins."),
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "manifest_sha256": digest_file(manifest),
        "weights": CONTRAST_WEIGHTS,
        "validation": {
            split: {str(weight): public(result)
                    for weight, result in results.items()}
            for split, results in validation.items()
        },
        "eligible_weights": eligible,
        "chosen_weight": chosen,
        "validation_selected_nonzero_candidate": candidate_selected,
        "test_opened": candidate_selected,
        "test": test,
        "accepted": accepted,
        "decision": (
            "Accept duplicate-number photo contrast."
            if accepted else
            ("Reject duplicate-number photo contrast: the validation-selected candidate "
             "failed the frozen test non-regression gate."
             if candidate_selected else
             "Reject duplicate-number photo contrast: train/validation selected zero weight.")
        ),
        "caveats": [
            "The test split has been reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "chosen_weight": chosen,
        "train_baseline": public(validation["train"][0.0]),
        "train_chosen": public(validation["train"][chosen]),
        "validation_baseline": public(validation["val"][0.0]),
        "validation_chosen": public(validation["val"][chosen]),
        "test_opened": candidate_selected,
        "test": test,
        "accepted": accepted,
        "decision": report["decision"],
    }, indent=2))


if __name__ == "__main__":
    main()
