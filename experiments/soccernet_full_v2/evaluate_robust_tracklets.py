"""Evaluate medoid trimming after deterministic same-match tracklet contamination.

This is a robustness stress test, not tracker accuracy. It injects crops from another labelled
player in the same match, selects the trigger threshold on validation, and freezes it for test.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import atomic_json
from .adaptive_fusion import load_cached
from .assign_tracklets import linear_assignment, sinkhorn_scores
from .infer import filter_tracklet_outliers
from .metadata import DATA, ROOT
from .numbers import label as number_label


RATES = (0.0, 0.1, 0.2, 0.3, 0.4)
SELECTION_RATES = (0.0, 0.1, 0.2, 0.3)
THRESHOLDS = (-1.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55)
KEEP_FRACTIONS = (0.5, 0.6, 0.7, 0.8, 0.9)
MAX_CLEAN_TRIGGER_RATE = 0.1


def prepare(loaded):
    query, references, anchors, query_rows, reference_rows = loaded
    reference_indices = defaultdict(list)
    for index, row in enumerate(reference_rows):
        reference_indices[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in reference_indices.items()}
    numbers = {}
    for row in query_rows:
        numbers.setdefault(row["pid"], number_label(row.get("number")))
    games = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(query_rows):
        if row["pid"] in photos:
            games[row["game"]][row["pid"]].append(index)
    return query, anchors, photos, numbers, games


def contaminate(own, other, rate, rng):
    if not rate or not other:
        return list(own)
    count = max(1, round(len(own) * rate / (1 - rate)))
    added = rng.choice(other, size=count, replace=len(other) < count).tolist()
    return [*own, *added]


def evaluate(prepared, rate, threshold, seeds, keep_fraction=0.7,
             return_details=False):
    query, anchors, photos, numbers, games = prepared
    runs = []
    for seed in range(seeds):
        rng = np.random.default_rng(20261201 + seed)
        ranks, assignment_hits = [], []
        triggered = units = 0
        for _, groups in sorted(games.items()):
            roster = sorted(groups)
            if len(roster) < 2:
                continue
            prototypes = torch.stack([
                F.normalize(0.4 * photos[pid] + 0.6 * anchors[numbers[pid]], dim=0)
                for pid in roster
            ])
            score_rows, truths = [], []
            for pid in roster:
                other = [index for candidate in roster if candidate != pid
                         for index in groups[candidate]]
                indices = contaminate(groups[pid], other, rate, rng)
                frames = query[indices]
                if threshold >= -1:
                    kept, diagnostic = filter_tracklet_outliers(
                        frames, threshold, keep_fraction)
                    frames = frames[kept]
                    triggered += int(diagnostic["triggered"])
                units += 1
                frame_scores = frames @ prototypes.T
                weights = torch.softmax(10 * frame_scores, dim=0)
                score_rows.append((weights * frame_scores).sum(0))
                truths.append(roster.index(pid))
            scores = sinkhorn_scores(torch.stack(score_rows).numpy(), 40, 20)
            assignment = linear_assignment(-scores)
            for row, truth in enumerate(truths):
                order = np.argsort(-scores[row], kind="stable")
                ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
                assignment_hits.append(assignment[row] == truth)
        ranks = np.asarray(ranks)
        run = {
            "rank1": float(np.mean(ranks == 1)),
            "MRR": float(np.mean(1 / ranks)),
            "assignment_rank1": float(np.mean(assignment_hits)),
            "trigger_rate": triggered / units,
        }
        if return_details:
            run["ranks"] = ranks
            run["assignment_hits"] = np.asarray(assignment_hits, dtype=bool)
        runs.append(run)
    summary = {key: float(np.mean([run[key] for run in runs]))
               for key in ("rank1", "MRR", "assignment_rank1", "trigger_rate")} | {
        "rank1_seed_std": float(np.std([run["rank1"] for run in runs])),
        "assignment_seed_std": float(np.std([run["assignment_rank1"] for run in runs])),
    }
    if return_details:
        summary["ranks"] = runs[0]["ranks"]
        summary["assignment_hits"] = runs[0]["assignment_hits"]
    return summary


def compare(prepared, rate, threshold, seeds, keep_fraction=0.7):
    baseline = evaluate(prepared, rate, -2, seeds)
    robust = evaluate(prepared, rate, threshold, seeds, keep_fraction)
    return {
        "baseline": baseline,
        "robust": robust,
        "rank1_delta": robust["rank1"] - baseline["rank1"],
        "MRR_delta": robust["MRR"] - baseline["MRR"],
        "assignment_rank1_delta": (
            robust["assignment_rank1"] - baseline["assignment_rank1"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/soccernet_full_v2/robust_tracklet_ablation.json")
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    rows = [json.loads(line) for line in
            (DATA / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    loaded = {}
    for split in ("train", "val", "test"):
        loaded[split] = prepare(load_cached(
            args.run, args.feature_cache, split, rows)[:-1])

    clean_baselines = {split: evaluate(
        loaded[split], 0, -2, 1, return_details=True)
        for split in ("train", "val")}
    candidates = []
    for keep_fraction in KEEP_FRACTIONS:
        for threshold in THRESHOLDS:
            clean = {split: evaluate(
                loaded[split], 0, threshold, 1, keep_fraction,
                return_details=True) for split in ("train", "val")}
            eligible = all(
                np.array_equal(clean[split]["ranks"],
                               clean_baselines[split]["ranks"]) and
                np.array_equal(clean[split]["assignment_hits"],
                               clean_baselines[split]["assignment_hits"]) and
                clean[split]["trigger_rate"] <= MAX_CLEAN_TRIGGER_RATE
                for split in ("train", "val"))
            if eligible:
                results = [compare(
                    loaded["val"], rate, threshold, args.seeds, keep_fraction)
                    for rate in SELECTION_RATES]
                objective = float(np.mean([
                    item["robust"]["rank1"] + item["robust"]["assignment_rank1"]
                    for item in results
                ]))
            else:
                objective = float("-inf")
            candidates.append({"threshold": threshold,
                               "keep_fraction": keep_fraction,
                               "eligible": eligible,
                               "objective": objective})
    chosen = max((candidate for candidate in candidates if candidate["eligible"]),
                 key=lambda candidate: candidate["objective"])
    report = {
        "selection": {
            "split": "val", "rates": SELECTION_RATES, "thresholds": THRESHOLDS,
            "keep_fractions": KEEP_FRACTIONS,
            "clean_requirement": (
                "every train and validation rank and assignment decision unchanged, with "
                "at most 10% clean trigger rate"),
            "maximum_clean_trigger_rate": MAX_CLEAN_TRIGGER_RATE,
            "chosen_similarity_threshold": chosen["threshold"],
            "chosen_keep_fraction": chosen["keep_fraction"],
        },
        "recipe": {"photo_weight": 0.4, "score_pool_temperature": 10,
                   "score_normalization": "sinkhorn40x20"},
        "seeds": args.seeds,
        "splits": {
            split: {str(rate): compare(
                loaded[split], rate, chosen["threshold"], args.seeds,
                chosen["keep_fraction"])
                    for rate in RATES}
            for split in ("val", "test")
        },
        "caveats": [
            "Contamination is synthetic and uses labelled same-match players.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
            "The test split was reused during project development.",
            "The filter remains opt-in because contamination is synthetic, despite exact clean validation/test metrics.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
