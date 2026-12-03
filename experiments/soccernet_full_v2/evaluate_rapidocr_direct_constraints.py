"""Evaluate direct-recognition RapidOCR jersey-number constraints.

Unlike the ordinary OCR path, this bypasses text detection and asks the recognizer
to decode three fixed torso crops.  Roster filtering, repeated votes, and a high
validation-selected confidence threshold keep the cue conservative.
"""

import argparse
from collections import Counter
from importlib.metadata import version
import json
import re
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
from .jersey_ocr import confirmed_number
from .jersey_model import MULTIVIEW_CROPS
from .metadata import DATA, ROOT
from .team_color import mean_shirt_descriptor


THRESHOLDS = (0.6, 0.7, 0.8, 0.9)
MINIMUM_VOTES = (2, 3)


def prediction_fingerprint(manifest):
    return {
        "manifest_sha256": digest_file(manifest),
        "rapidocr_version": version("rapidocr"),
        "preprocess": "direct_recognition_three_torso_views_center80_v1",
        "views": MULTIVIEW_CROPS,
    }


def generate_predictions(rows):
    from rapidocr import RapidOCR

    reader = RapidOCR()
    predictions = []
    for index, row in enumerate(rows):
        image = cv2.imread(row["path"])
        if image is None:
            raise ValueError(f"Could not read query crop: {row['path']}")
        height, width = image.shape[:2]
        choices = []
        for start_fraction, end_fraction in MULTIVIEW_CROPS:
            start = round(start_fraction * height)
            end = max(start + 1, round(end_fraction * height))
            left = max(0, round(0.1 * width))
            right = min(width, round(0.9 * width))
            output = reader(
                image[start:end, left:right],
                use_det=False, use_cls=False, use_rec=True)
            text = str(output.txts[0]).strip()
            score = float(output.scores[0])
            if re.fullmatch(r"\d{1,2}", text):
                choices.append((score, int(text)))
        score, number = max(choices, default=(0.0, None))
        predictions.append({"path": row["path"], "score": score, "number": number})
        if (index + 1) % 300 == 0:
            print(f"RapidOCR direct {index + 1}/{len(rows)}", flush=True)
    return predictions


def load_or_generate(rows, cache, fingerprint):
    if cache.is_file():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        if payload.get("fingerprint") != fingerprint:
            raise ValueError("Direct RapidOCR cache fingerprint does not match inputs")
        predictions = payload["predictions"]
    else:
        predictions = generate_predictions(rows)
        atomic_json(cache, {"fingerprint": fingerprint, "predictions": predictions})
    if [row["path"] for row in predictions] != [row["path"] for row in rows]:
        raise ValueError("Direct RapidOCR cache paths do not match the manifest")
    return predictions


def evaluate(prepared, predictions, threshold, minimum_votes):
    query, anchors, photos, numbers, teams, games, query_rows = prepared
    prediction_by_path = {row["path"]: row for row in predictions}
    ranks, assignment_hits = [], []
    confirmed_total = confirmed_correct = constrained_changes = 0
    converged_games = cycle_games = 0
    errors = []
    for game, groups in sorted(games.items()):
        roster = sorted(groups)
        allowed = {numbers[pid] for pid in roster}
        photo_prototypes = torch.stack([photos[pid] for pid in roster])
        number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
        score_rows, descriptors, truths, confirmed = [], [], [], []
        for pid, indices in sorted(groups.items()):
            frames = query[indices]
            frame_scores = (
                0.3 * (frames @ photo_prototypes.T)
                + 0.7 * (frames @ number_prototypes.T)
            )
            weights = torch.softmax(10 * frame_scores, dim=0)
            score_rows.append((weights * frame_scores).sum(0).numpy())
            descriptors.append(mean_shirt_descriptor([
                cv2.imread(query_rows[index]["path"]) for index in indices
            ]))
            truths.append(roster.index(pid))
            readings = []
            for index in indices:
                prediction = prediction_by_path[query_rows[index]["path"]]
                number = prediction["number"]
                if prediction["score"] >= threshold and number in allowed:
                    readings.append(number)
            number = confirmed_number(Counter(readings), minimum_votes)
            confirmed.append(number)
            if number is not None:
                confirmed_total += 1
                confirmed_correct += int(number == numbers[pid])
        adjusted, diagnostic = refine_self_seeded_team_colors(
            descriptors, np.stack(score_rows), roster,
            {pid: teams[pid] for pid in roster}, 0.1, "sinkhorn40x20", 5,
        )
        converged_games += int(diagnostic["converged"])
        cycle_games += int(diagnostic["cycle_detected"])
        normalized = sinkhorn_scores(adjusted, 40, 20)
        constrained = normalized.copy()
        roster_numbers = np.asarray([numbers[pid] for pid in roster])
        for row, number in enumerate(confirmed):
            if number is not None:
                constrained[row, roster_numbers != number] = -1e9
        constrained_changes += int(np.sum(
            constrained.argmax(axis=1) != normalized.argmax(axis=1)))
        assignment = linear_assignment(-constrained)
        for row, truth in enumerate(truths):
            order = np.argsort(-constrained[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            hit = assignment[row] == truth
            assignment_hits.append(hit)
            if not hit:
                errors.append({
                    "game": game,
                    "truth": roster[truth],
                    "assigned": roster[assignment[row]],
                    "confirmed_number": confirmed[row],
                })
    return {
        **metrics(ranks),
        "assignment_rank1": float(np.mean(assignment_hits)),
        "confirmed_tracklets": confirmed_total,
        "confirmed_coverage": confirmed_total / len(ranks),
        "confirmed_precision": (
            confirmed_correct / confirmed_total if confirmed_total else None),
        "constrained_top1_changes": constrained_changes,
        "converged_games": converged_games,
        "cycle_games": cycle_games,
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
    parser.add_argument("--prediction-cache", type=Path, default=ROOT / (
        "runs/soccernet_full_v8/rapidocr_direct_predictions"))
    parser.add_argument("--output", type=Path, default=ROOT / (
        "reports/soccernet_full_v2/rapidocr_direct_constraint_ablation.json"))
    args = parser.parse_args()

    manifest = DATA / "manifest.jsonl"
    fingerprint = prediction_fingerprint(manifest)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]

    def load_split(split):
        split_rows = [row for row in rows
                      if row["split"] == split and row["domain"] == "query"]
        predictions = load_or_generate(
            split_rows, args.prediction_cache / f"{split}.json", fingerprint)
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        local_query = torch.load(
            args.local_cache / f"{split}_query.pt", map_location="cpu",
            weights_only=True)["features"].float()
        local_reference = torch.load(
            args.local_cache / f"{split}_reference.pt", map_location="cpu",
            weights_only=True)["features"].float()
        return prepare(loaded, local_query, local_reference), predictions

    validation_prepared, validation_predictions = load_split("val")
    baseline = evaluate(validation_prepared, validation_predictions, 1.01, 99)
    validation = {
        (threshold, votes): evaluate(
            validation_prepared, validation_predictions, threshold, votes)
        for threshold in THRESHOLDS for votes in MINIMUM_VOTES
    }
    eligible = [
        config for config, result in validation.items()
        if result["confirmed_precision"] == 1.0
        and result["cycle_games"] == 0
        and result["assignment_rank1"] >= baseline["assignment_rank1"]
        and result["MRR"] >= baseline["MRR"]
        and result["rank1"] >= baseline["rank1"]
    ]
    chosen = max(eligible, key=lambda config: (
        validation[config]["assignment_rank1"],
        validation[config]["MRR"],
        validation[config]["rank1"],
        config[0], config[1],
        validation[config]["confirmed_coverage"],
    )) if eligible else None
    candidate_selected = chosen is not None and any(
        validation[chosen][key] > baseline[key]
        for key in ("assignment_rank1", "MRR", "rank1"))
    test = None
    accepted = False
    if candidate_selected:
        test_prepared, test_predictions = load_split("test")
        test_baseline = evaluate(test_prepared, test_predictions, 1.01, 99)
        test_candidate = evaluate(
            test_prepared, test_predictions, chosen[0], chosen[1])
        accepted = (
            test_candidate["confirmed_precision"] == 1.0
            and test_candidate["assignment_rank1"] >= test_baseline["assignment_rank1"]
            and test_candidate["MRR"] >= test_baseline["MRR"]
            and test_candidate["rank1"] >= test_baseline["rank1"]
            and test_candidate["cycle_games"] == 0
        )
        test = {
            "baseline": public(test_baseline),
            "candidate": public(test_candidate),
            "delta": {key: test_candidate[key] - test_baseline[key]
                      for key in ("rank1", "MRR", "assignment_rank1")},
            "baseline_errors": test_baseline["errors"],
            "candidate_errors": test_candidate["errors"],
        }
    report = {
        "question": (
            "Can detector-free direct OCR on fixed torso views provide safer number "
            "constraints than the ordinary general-OCR pipeline?"),
        "selection": (
            "Require 100% validation confirmation precision and metric non-regression; then "
            "maximize assignment Rank-1, MRR, Rank-1, confidence threshold, repeated votes, "
            "and coverage. Test is opened only for a strict validation improvement."),
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "manifest_sha256": digest_file(manifest),
        "prediction_fingerprint": fingerprint,
        "thresholds": THRESHOLDS,
        "minimum_votes": MINIMUM_VOTES,
        "validation": {
            "baseline": public(baseline),
            "sweep": {
                f"threshold_{threshold:g}_votes_{votes}": public(result)
                for (threshold, votes), result in validation.items()
            },
        },
        "eligible_configs": eligible,
        "chosen": ({"threshold": chosen[0], "minimum_votes": chosen[1]}
                   if chosen else None),
        "validation_selected_strict_improvement": candidate_selected,
        "test_opened": candidate_selected,
        "test": test,
        "accepted": accepted,
        "decision": (
            "Accept detector-free repeated RapidOCR constraints."
            if accepted else
            ("Reject direct RapidOCR constraints: the validation-selected candidate failed "
             "the frozen test non-regression or precision gate."
             if candidate_selected else
             "Reject direct RapidOCR constraints: validation found no strict safe gain.")
        ),
        "caveats": [
            "RapidOCR is a general OCR dependency rather than a soccer-specific reader.",
            "Coverage is deliberately low because confidence and repeated votes are strict.",
            "The test split has been reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "validation_baseline": public(baseline),
        "chosen": report["chosen"],
        "validation_candidate": public(validation[chosen]) if chosen else None,
        "test": test,
        "accepted": accepted,
        "decision": report["decision"],
    }, indent=2))


if __name__ == "__main__":
    main()
