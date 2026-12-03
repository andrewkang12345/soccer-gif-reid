"""Test a small CLIP model only on uncertain iterative-color tracklets.

The current complete-tracklet recipe first pools factorized photo/number scores,
then iteratively self-seeds team-color prototypes.  This ablation uses the final
large-model top-two margin to identify uncertain tracklets and asks whether the
already-cached ViT-B/16 photo score is complementary there.  A zero-weight
baseline is part of validation selection; test is not opened when it wins.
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
from .evaluate_clip_ensemble import load_small, small_photo_prototypes
from .evaluate_self_seeded_team_color import prepare
from .metadata import DATA, ROOT
from .team_color import mean_shirt_descriptor


TARGET_FRACTIONS = tuple(float(value) for value in np.arange(0.1, 1.01, 0.1))
SMALL_WEIGHTS = tuple(float(value) for value in np.arange(0.025, 0.301, 0.025))


def game_inputs(prepared, small_query, small_photos):
    query, anchors, photos, numbers, teams, games, query_rows = prepared
    output = []
    for game, groups in sorted(games.items()):
        roster = sorted(groups)
        photo_prototypes = torch.stack([photos[pid] for pid in roster])
        number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
        small_prototypes = torch.stack([small_photos[pid] for pid in roster])
        large_frames, small_frames, descriptors, truths = [], [], [], []
        for pid, indices in sorted(groups.items()):
            frames = query[indices]
            large_frames.append(
                0.3 * (frames @ photo_prototypes.T)
                + 0.7 * (frames @ number_prototypes.T)
            )
            small_frames.append(small_query[indices] @ small_prototypes.T)
            descriptors.append(mean_shirt_descriptor([
                cv2.imread(query_rows[index]["path"]) for index in indices
            ]))
            truths.append(roster.index(pid))
        baseline_raw = np.stack([
            (torch.softmax(10 * frames, dim=0) * frames).sum(0).numpy()
            for frames in large_frames
        ])
        adjusted, _ = refine_self_seeded_team_colors(
            descriptors, baseline_raw, roster,
            {pid: teams[pid] for pid in roster}, 0.1, "sinkhorn40x20", 5,
        )
        normalized = sinkhorn_scores(adjusted, 40, 20)
        margins = []
        for row in normalized:
            top = np.partition(row, -2)[-2:]
            margins.append(float(top[-1] - top[-2]))
        output.append({
            "game": game,
            "roster": roster,
            "teams": {pid: teams[pid] for pid in roster},
            "large_frames": large_frames,
            "small_frames": small_frames,
            "descriptors": descriptors,
            "truths": truths,
            "margins": margins,
        })
    return output


def evaluate(inputs, small_weight, margin_threshold):
    ranks, assignment_hits = [], []
    small_tracklets = small_frames_used = total_frames = 0
    for item in inputs:
        rows = []
        for large, small, margin in zip(
                item["large_frames"], item["small_frames"], item["margins"]):
            use_small = small_weight > 0 and margin <= margin_threshold
            frames = ((1 - small_weight) * large + small_weight * small
                      if use_small else large)
            rows.append((torch.softmax(10 * frames, dim=0) * frames).sum(0).numpy())
            small_tracklets += int(use_small)
            small_frames_used += len(frames) * int(use_small)
            total_frames += len(frames)
        adjusted, _ = refine_self_seeded_team_colors(
            item["descriptors"], np.stack(rows), item["roster"], item["teams"],
            0.1, "sinkhorn40x20", 5,
        )
        normalized = sinkhorn_scores(adjusted, 40, 20)
        assignment = linear_assignment(-normalized)
        for row, truth in enumerate(item["truths"]):
            order = np.argsort(-normalized[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            assignment_hits.append(assignment[row] == truth)
    return {
        **metrics(ranks),
        "assignment_rank1": float(np.mean(assignment_hits)),
        "small_model_track_fraction": small_tracklets / len(ranks),
        "small_model_frame_fraction": small_frames_used / total_frames,
    }


def select(grid):
    return max(grid, key=lambda row: (
        row["assignment_rank1"], row["MRR"], row["rank1"],
        -row["small_model_frame_fraction"], -row["small_weight"],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--small-frozen", type=Path,
                        default=ROOT / "runs/soccernet_clip_vitb16/frozen_features.pt")
    parser.add_argument("--small-head", type=Path,
                        default=ROOT / "runs/soccernet_clip_vitb16/head.pt")
    parser.add_argument("--output", type=Path, default=ROOT / (
        "reports/soccernet_full_v2/iterative_clip_ensemble_ablation.json"))
    args = parser.parse_args()

    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    split_rows = {
        split: {
            domain: [row for row in rows
                     if row["split"] == split and row["domain"] == domain]
            for domain in ("query", "reference")
        }
        for split in ("val", "test")
    }
    small = load_small(args.small_frozen, args.small_head, manifest_hash)

    def load_inputs(split):
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        local_query = torch.load(
            args.local_cache / f"{split}_query.pt", map_location="cpu",
            weights_only=True)["features"].float()
        local_reference = torch.load(
            args.local_cache / f"{split}_reference.pt", map_location="cpu",
            weights_only=True)["features"].float()
        prepared = prepare(loaded, local_query, local_reference)
        photos = small_photo_prototypes(
            small[split]["gallery"], split_rows[split]["reference"])
        return game_inputs(prepared, small[split]["query"], photos)

    validation_inputs = load_inputs("val")
    validation_margins = np.asarray([
        margin for item in validation_inputs for margin in item["margins"]
    ])
    baseline = {
        "target_track_fraction": 0.0,
        "small_weight": 0.0,
        "margin_threshold": -1.0,
        **evaluate(validation_inputs, 0.0, -1.0),
    }
    grid = [baseline]
    for fraction in TARGET_FRACTIONS:
        threshold = float(np.quantile(validation_margins, fraction, method="higher"))
        for weight in SMALL_WEIGHTS:
            grid.append({
                "target_track_fraction": fraction,
                "small_weight": weight,
                "margin_threshold": threshold,
                **evaluate(validation_inputs, weight, threshold),
            })
    selected = select(grid)
    candidate_selected = selected["small_weight"] > 0
    test = None
    accepted = False
    if candidate_selected:
        test_inputs = load_inputs("test")
        test_baseline = evaluate(test_inputs, 0.0, -1.0)
        test_candidate = evaluate(
            test_inputs, selected["small_weight"], selected["margin_threshold"])
        accepted = (
            test_candidate["assignment_rank1"] >= test_baseline["assignment_rank1"]
            and test_candidate["MRR"] >= test_baseline["MRR"]
            and test_candidate["rank1"] >= test_baseline["rank1"]
        )
        test = {
            "baseline": test_baseline,
            "candidate": test_candidate,
            "delta": {
                key: test_candidate[key] - test_baseline[key]
                for key in ("rank1", "MRR", "assignment_rank1")
            },
        }
    report = {
        "question": (
            "Does cached ViT-B/16 photo evidence help only the tracklets that remain "
            "uncertain after iterative self-seeded team-color refinement?"),
        "selection": (
            "Select on validation assignment Rank-1, MRR, Rank-1, then lower small-model "
            "usage and weight. Zero weight is a candidate; test remains unopened if it wins."),
        "manifest_sha256": manifest_hash,
        "artifact_sha256": {
            "checkpoint": digest_file(args.run / "best.pt"),
            "small_frozen": digest_file(args.small_frozen),
            "small_head": digest_file(args.small_head),
        },
        "validation": {"selected": selected, "grid": grid},
        "validation_selected_nonzero_candidate": candidate_selected,
        "test_opened": candidate_selected,
        "test": test,
        "accepted": accepted,
        "decision": (
            "Accept adaptive ViT-B/16 evidence for the iterative-color recipe."
            if accepted else
            ("Reject adaptive ViT-B/16 evidence: the validation-selected candidate "
             "failed the frozen test non-regression gate."
             if candidate_selected else
             "Reject adaptive ViT-B/16 evidence: validation selected the zero-weight baseline.")
        ),
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "selected": selected,
        "validation_selected_nonzero_candidate": candidate_selected,
        "test_opened": candidate_selected,
        "test": test,
        "accepted": accepted,
        "decision": report["decision"],
    }, indent=2))


if __name__ == "__main__":
    main()
