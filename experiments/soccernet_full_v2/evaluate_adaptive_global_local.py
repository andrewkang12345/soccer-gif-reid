"""Select an uncertainty gate for upper-body query features on validation.

Reference upper-body features are encoded once and cacheable. Query tracklets first use the
global view; only a pooled top-1 margin below the selected threshold pays for a second view.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import atomic_json

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import linear_assignment, sinkhorn_scores
from .evaluate_global_local import score_split as score_full_split
from .infer import adaptive_local_decision, adaptive_reference_mask, pool_identity_scores
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .views import fuse_global_local


THRESHOLDS = (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05,
              0.075, 0.1, 0.15, 0.2, 1.0)
LOCAL_WEIGHT = 0.4
PHOTO_WEIGHT = 0.4
POOL_TEMPERATURE = 10.0
REFERENCE_THRESHOLDS = (0.0, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
                        0.8, 0.85, 0.9, 0.95, 1.0)
REFERENCE_WEIGHTS = (0.2, 0.3, 0.4, 0.5)


def load_upper(cache, split, domain):
    saved = torch.load(cache / f"{split}_{domain}.pt", map_location="cpu", weights_only=True)
    return F.normalize(saved["features"].float(), dim=-1)


def score_adaptive_split(loaded, upper_query, upper_references, threshold,
                         local_weight=LOCAL_WEIGHT, reference_similarity=None,
                         reference_local_weight=None):
    query, references, anchors, query_rows, reference_rows = loaded
    if reference_similarity is None:
        references = fuse_global_local(references, upper_references, local_weight)
        local_reference_frames = len(references)
    else:
        reference_local_weight = (local_weight if reference_local_weight is None
                                  else reference_local_weight)
        selected_references, _ = adaptive_reference_mask(
            references, [row["pid"] for row in reference_rows], reference_similarity)
        references = references.clone()
        if selected_references.any():
            references[selected_references] = fuse_global_local(
                references[selected_references], upper_references[selected_references],
                reference_local_weight)
        local_reference_frames = int(selected_references.sum())
    by_identity = defaultdict(list)
    for index, row in enumerate(reference_rows):
        by_identity[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in by_identity.items()}
    numbers = {}
    games = defaultdict(list)
    for index, row in enumerate(query_rows):
        numbers.setdefault(row["pid"], number_label(row.get("number")))
        games[row["game"]].append(index)

    ranks, assignment_hits = [], []
    selected_tracks = selected_frames = total_tracks = total_frames = 0
    for indices in games.values():
        roster = sorted({query_rows[index]["pid"] for index in indices
                         if query_rows[index]["pid"] in photos})
        prototypes = torch.stack([
            F.normalize(PHOTO_WEIGHT * photos[pid] +
                        (1 - PHOTO_WEIGHT) * anchors[numbers[pid]], dim=0)
            for pid in roster
        ])
        grouped = defaultdict(list)
        for index in indices:
            grouped[query_rows[index]["pid"]].append(index)
        score_rows, truths = [], []
        for pid, group in sorted(grouped.items()):
            if pid not in photos:
                continue
            global_scores = query[group] @ prototypes.T
            _, use_local = adaptive_local_decision(
                global_scores, POOL_TEMPERATURE, threshold)
            frame_scores = global_scores
            if use_local:
                fused = fuse_global_local(query[group], upper_query[group], local_weight)
                frame_scores = fused @ prototypes.T
                selected_tracks += 1
                selected_frames += len(group)
            pooled, _ = pool_identity_scores(frame_scores, POOL_TEMPERATURE)
            score_rows.append(pooled)
            truths.append(roster.index(pid))
            total_tracks += 1
            total_frames += len(group)
        scores = sinkhorn_scores(torch.stack(score_rows).numpy(), 40, 20)
        assignment = linear_assignment(-scores)
        for row, truth in enumerate(truths):
            order = np.argsort(-scores[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            assignment_hits.append(assignment[row] == truth)
    reference_frames = len(references)
    return {
        **metrics(ranks),
        "assignment_rank1": float(np.mean(assignment_hits)),
        "local_track_fraction": selected_tracks / total_tracks,
        "local_query_frame_fraction": selected_frames / total_frames,
        "local_total_frame_fraction": ((local_reference_frames + selected_frames) /
                                       (reference_frames + total_frames)),
        "local_tracks": selected_tracks,
        "total_tracks": total_tracks,
        "local_query_frames": selected_frames,
        "total_query_frames": total_frames,
        "reference_frames": reference_frames,
        "local_reference_frames": local_reference_frames,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/adaptive_global_local_ablation.json"))
    args = parser.parse_args()

    rows = [json.loads(line) for line in (DATA / "manifest.jsonl").read_text().splitlines()]
    loaded = {split: load_cached(args.run, args.feature_cache, split, rows)[:-1]
              for split in ("val", "test")}
    upper = {split: {
        domain: load_upper(args.local_cache, split, domain)
        for domain in ("query", "reference")
    } for split in ("val", "test")}
    validation = {threshold: score_adaptive_split(
        loaded["val"], upper["val"]["query"], upper["val"]["reference"], threshold)
        for threshold in THRESHOLDS}
    chosen = max(THRESHOLDS, key=lambda threshold: (
        validation[threshold]["MRR"], validation[threshold]["rank1"],
        validation[threshold]["assignment_rank1"],
        -validation[threshold]["local_query_frame_fraction"], -threshold))
    reference_sweep = {}
    for weight in REFERENCE_WEIGHTS:
        for similarity in REFERENCE_THRESHOLDS:
            key = f"{weight:g}/{similarity:g}"
            reference_sweep[key] = score_adaptive_split(
                loaded["val"], upper["val"]["query"], upper["val"]["reference"],
                chosen, reference_similarity=similarity,
                reference_local_weight=weight)
    chosen_reference = max(reference_sweep, key=lambda key: (
        reference_sweep[key]["MRR"], reference_sweep[key]["rank1"],
        reference_sweep[key]["assignment_rank1"],
        -reference_sweep[key]["local_total_frame_fraction"], key))
    reference_weight, reference_similarity = (
        float(value) for value in chosen_reference.split("/"))
    test_adaptive_full_reference = score_adaptive_split(
        loaded["test"], upper["test"]["query"], upper["test"]["reference"], chosen)
    test_adaptive = score_adaptive_split(
        loaded["test"], upper["test"]["query"], upper["test"]["reference"], chosen,
        reference_similarity=reference_similarity,
        reference_local_weight=reference_weight)
    runtime_benchmark = None
    if args.output.is_file():
        previous = json.loads(args.output.read_text())
        candidate = previous.get("runtime_benchmark")
        if (candidate is not None and candidate.get("chosen_margin") == chosen and
                candidate.get("chosen_reference_similarity") == reference_similarity and
                candidate.get("reference_local_feature_weight") == reference_weight and
                candidate.get("query_frames") == test_adaptive["total_query_frames"] and
                candidate.get("reference_frames") == test_adaptive["reference_frames"] and
                candidate.get("adaptive_query_local_frames") ==
                test_adaptive["local_query_frames"] and
                candidate.get("adaptive_reference_local_frames") ==
                test_adaptive["local_reference_frames"] and
                candidate.get("local_feature_weight") == LOCAL_WEIGHT):
            runtime_benchmark = candidate
    report = {
        "selection": ("Top-1 pooled-score margin selected first on validation MRR, Rank-1, "
                      "assignment Rank-1, then minimum local-query encoding. After freezing "
                      "that query gate, leave-one-out reference similarity and reference-local "
                      "weight use the same metric order, then minimum total local encoding."),
        "config": {
            "local_feature_weight": LOCAL_WEIGHT,
            "photo_weight": PHOTO_WEIGHT,
            "score_pool_temperature": POOL_TEMPERATURE,
            "sinkhorn": "40x20",
            "thresholds": THRESHOLDS,
            "reference_similarity_thresholds": REFERENCE_THRESHOLDS,
            "reference_local_weights": REFERENCE_WEIGHTS,
        },
        "chosen_margin": chosen,
        "chosen_reference_similarity": reference_similarity,
        "chosen_reference_local_weight": reference_weight,
        "validation_sweep": {str(key): value for key, value in validation.items()},
        "reference_validation_sweep": reference_sweep,
        "test": {
            "global_only": score_full_split(
                loaded["test"], upper["test"]["query"],
                upper["test"]["reference"], 0),
            "adaptive_query_full_reference": test_adaptive_full_reference,
            "adaptive_query_reference": test_adaptive,
            "full_global_local": score_full_split(
                loaded["test"], upper["test"]["query"],
                upper["test"]["reference"], LOCAL_WEIGHT),
        },
        **({"runtime_benchmark": runtime_benchmark} if runtime_benchmark is not None else {}),
        "decision": ("Use --local-feature-weight 0.4 --adaptive-local-margin 0.03 "
                     "--adaptive-reference-similarity 0.8 "
                     "--reference-local-feature-weight 0.5 with identity score pooling for "
                     "accuracy-oriented inference. Query and reference gates preserve most "
                     "of the full second-view gain while skipping consistent views."),
        "caveats": [
            "The reference gate uses only global within-identity consistency; selected local features are reusable across tracklets.",
            "The test split was reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
