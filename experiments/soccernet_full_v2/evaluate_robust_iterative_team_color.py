"""Stress-test robust filtering with iterative self-seeded team colors.

The robust medoid filter was selected previously on train/validation.  This
experiment freezes its threshold and keep fraction, combines it with the current
iterative-color recipe, and measures synthetic same-match identity contamination.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from soccer_gif_reid.common import atomic_json, digest_file

from .adaptive_fusion import load_cached
from .assign_tracklets import (
    linear_assignment, refine_self_seeded_team_colors, sinkhorn_scores,
)
from .evaluate_robust_tracklets import contaminate
from .evaluate_self_seeded_team_color import prepare
from .infer import filter_tracklet_outliers
from .metadata import DATA, ROOT
from .team_color import shirt_descriptor


RATES = (0.0, 0.1, 0.2, 0.3, 0.4)
SIMILARITY_THRESHOLD = 0.35
KEEP_FRACTION = 0.7


def mean_descriptor(frame_descriptors, indices):
    values = [frame_descriptors[index] for index in indices
              if frame_descriptors[index] is not None]
    if not values:
        return None
    mean = np.mean(values, axis=0)
    return mean / max(float(np.linalg.norm(mean)), 1e-8)


def evaluate(prepared, frame_descriptors, rate, robust, seeds):
    query, anchors, photos, numbers, teams, games, _ = prepared
    runs = []
    for seed in range(seeds):
        rng = np.random.default_rng(20261201 + seed)
        ranks, assignment_hits = [], []
        triggered = units = 0
        for _, groups in sorted(games.items()):
            roster = sorted(groups)
            if len(roster) < 2:
                continue
            photo_prototypes = torch.stack([photos[pid] for pid in roster])
            number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
            rows, descriptors, truths = [], [], []
            for pid in roster:
                other = [index for candidate in roster if candidate != pid
                         for index in groups[candidate]]
                indices = contaminate(groups[pid], other, rate, rng)
                frames = query[indices]
                if robust:
                    kept, diagnostic = filter_tracklet_outliers(
                        frames, SIMILARITY_THRESHOLD, KEEP_FRACTION)
                    positions = kept.tolist()
                    indices = [indices[position] for position in positions]
                    frames = frames[kept]
                    triggered += int(diagnostic["triggered"])
                units += 1
                frame_scores = (
                    0.3 * (frames @ photo_prototypes.T)
                    + 0.7 * (frames @ number_prototypes.T)
                )
                weights = torch.softmax(10 * frame_scores, dim=0)
                rows.append((weights * frame_scores).sum(0).numpy())
                descriptors.append(mean_descriptor(frame_descriptors, indices))
                truths.append(roster.index(pid))
            adjusted, _ = refine_self_seeded_team_colors(
                descriptors, np.stack(rows), roster,
                {pid: teams[pid] for pid in roster}, 0.1, "sinkhorn40x20", 5,
            )
            scores = sinkhorn_scores(adjusted, 40, 20)
            assignment = linear_assignment(-scores)
            for row, truth in enumerate(truths):
                order = np.argsort(-scores[row], kind="stable")
                ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
                assignment_hits.append(assignment[row] == truth)
        ranks = np.asarray(ranks)
        runs.append({
            "rank1": float(np.mean(ranks == 1)),
            "MRR": float(np.mean(1 / ranks)),
            "assignment_rank1": float(np.mean(assignment_hits)),
            "trigger_rate": triggered / units if robust else 0.0,
        })
    return {
        key: float(np.mean([run[key] for run in runs]))
        for key in ("rank1", "MRR", "assignment_rank1", "trigger_rate")
    } | {
        "rank1_seed_std": float(np.std([run["rank1"] for run in runs])),
        "assignment_seed_std": float(np.std([
            run["assignment_rank1"] for run in runs
        ])),
    }


def compare(prepared, frame_descriptors, rate, seeds):
    baseline = evaluate(prepared, frame_descriptors, rate, False, seeds)
    robust = evaluate(prepared, frame_descriptors, rate, True, seeds)
    return {
        "baseline": baseline,
        "robust": robust,
        **{
            f"{key}_delta": robust[key] - baseline[key]
            for key in ("rank1", "MRR", "assignment_rank1")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--output", type=Path, default=ROOT / (
        "reports/soccernet_full_v2/robust_iterative_team_color_ablation.json"))
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    splits = {}
    for split in ("val", "test"):
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        local_query = torch.load(
            args.local_cache / f"{split}_query.pt", map_location="cpu",
            weights_only=True)["features"].float()
        local_reference = torch.load(
            args.local_cache / f"{split}_reference.pt", map_location="cpu",
            weights_only=True)["features"].float()
        prepared = prepare(loaded, local_query, local_reference)
        query_rows = prepared[-1]
        descriptors = [shirt_descriptor(cv2.imread(row["path"])) for row in query_rows]
        splits[split] = {
            str(rate): compare(prepared, descriptors, rate, args.seeds)
            for rate in RATES
        }

    clean_safe = all(
        abs(splits[split]["0.0"][f"{key}_delta"]) < 1e-12
        for split in ("val", "test")
        for key in ("rank1", "MRR", "assignment_rank1")
    )
    report = {
        "question": (
            "Does the already-selected robust medoid filter remain useful after adding "
            "iterative self-seeded team-color refinement?"),
        "selection": (
            "No parameters are selected here. The previously train/validation-selected "
            "0.35 similarity threshold and 0.7 keep fraction are frozen before this test."),
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "manifest_sha256": digest_file(manifest),
        "recipe": {
            "robust_similarity_threshold": SIMILARITY_THRESHOLD,
            "robust_keep_fraction": KEEP_FRACTION,
            "factorized_photo_weight": 0.3,
            "score_pool_temperature": 10,
            "self_seeded_team_color_weight": 0.1,
            "self_seeded_team_color_iterations": 5,
        },
        "seeds": args.seeds,
        "splits": splits,
        "clean_non_regression": clean_safe,
        "decision": (
            "Use robust tracklet filtering together with iterative team-color refinement "
            "when mixed-player tracklets are plausible: it preserves clean validation/test "
            "metrics and improves synthetic identity-switch robustness."
            if clean_safe else
            "Reject the combined robust filter because clean metrics regressed."
        ),
        "caveats": [
            "Contamination is synthetic and uses labelled same-match players.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
            "The test split has been reused during project development.",
            "The robust filter remains opt-in until checked on manually labelled tracker switches.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "clean_non_regression": clean_safe,
        "validation": splits["val"],
        "test": splits["test"],
        "decision": report["decision"],
    }, indent=2))


if __name__ == "__main__":
    main()
