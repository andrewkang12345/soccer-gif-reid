"""Score manually labelled video tracks without treating predictions as ground truth."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torch.nn import functional as F

from .demo_video import ROOT, RosterMatcher


def read_labels(review_csv, seed_csv=None):
    with review_csv.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("Review CSV has no tracks")
    keys = [(int(row["shot"]), int(row["track_id"])) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Review CSV has duplicate shot/track IDs")
    if seed_csv is not None:
        with seed_csv.open(newline="", encoding="utf-8-sig") as file:
            seeds = list(csv.DictReader(file))
        seen = set()
        lookup = dict(zip(keys, rows))
        for seed in seeds:
            key = int(seed["shot"]), int(seed["track_id"])
            if key in seen or key not in lookup:
                raise ValueError(f"Duplicate or missing seed track: {key}")
            seen.add(key)
            existing = lookup[key]["true_name_or_unknown"].strip()
            proposed = seed["true_name_or_unknown"].strip()
            if not proposed or (existing and existing != proposed):
                raise ValueError(f"Missing or conflicting seed label: {key}")
            lookup[key]["true_name_or_unknown"] = proposed
    return rows


def resolve_sample(path_text, review_csv):
    path = Path(path_text)
    if path.is_absolute():
        return path
    root_path = ROOT / path
    if root_path.is_file():
        return root_path
    return review_csv.parent / path


def rank(feature, prototypes, identities):
    scores = prototypes @ F.normalize(feature, dim=0)
    top = torch.topk(scores, min(3, len(identities)))
    return {
        "top3": [{"name": identities[index], "score": round(float(score), 6)}
                 for index, score in zip(top.indices.tolist(), top.values.tolist())],
        "margin": round(float(top.values[0] - top.values[1]), 6),
    }


def score_tracks(rows, review_csv, matcher, number_prototypes=None,
                 number_reader=None, roster_numbers=None, min_ocr_votes=2):
    methods = {"photo": getattr(matcher, "photo_prototypes", matcher.prototypes)}
    if number_prototypes is not None:
        methods["photo_number"] = number_prototypes
    totals = {name: {"known_correct": 0, "known_total": 0,
                     "unknown_tracks": 0} for name in methods}
    results = []
    ocr_summary = {"known_with_correct_read": 0, "known_with_confirmed_correct_number": 0,
                   "known_total": 0, "unknown_with_confirmed_number": 0}
    for row in rows:
        truth = row["true_name_or_unknown"].strip()
        if not truth:
            continue
        if truth != "Unknown" and truth not in matcher.identities:
            raise ValueError(f"Label not in roster: {truth}")
        paths = [resolve_sample(value, review_csv) for value in row["sample_paths"].split(";") if value]
        if not paths:
            raise ValueError(f"No review samples for track {row['track_id']}")
        crops = []
        for path in paths:
            with Image.open(path) as source:
                crops.append(np.asarray(source.convert("RGB"))[:, :, ::-1].copy())
        features = matcher.encode_crops(crops)
        pooled = F.normalize(features.mean(0), dim=0)
        track_result = {"shot": int(row["shot"]), "track_id": int(row["track_id"]),
                        "truth": truth, "samples": len(crops), "methods": {}}
        if number_reader is not None:
            from .jersey_ocr import confirmed_number

            reads = (number_reader.read_crops(crops)
                     if hasattr(number_reader, "read_crops") else
                     [number_reader(crop) for crop in crops])
            confirmed = confirmed_number(Counter(read for read in reads if read is not None),
                                         min_ocr_votes)
            expected = int(roster_numbers[truth]) if truth != "Unknown" else None
            track_result["ocr"] = {"reads": reads, "confirmed_number": confirmed,
                                   "expected_number": expected}
            if truth == "Unknown":
                ocr_summary["unknown_with_confirmed_number"] += int(confirmed is not None)
            else:
                ocr_summary["known_total"] += 1
                ocr_summary["known_with_correct_read"] += int(expected in reads)
                ocr_summary["known_with_confirmed_correct_number"] += int(confirmed == expected)
        for name, prototypes in methods.items():
            prediction = rank(pooled, prototypes, matcher.identities)
            crop_winners = [rank(feature, prototypes, matcher.identities)["top3"][0]["name"]
                            for feature in features]
            prediction["crop_winners"] = crop_winners
            track_result["methods"][name] = prediction
            if truth == "Unknown":
                totals[name]["unknown_tracks"] += 1
            else:
                totals[name]["known_total"] += 1
                totals[name]["known_correct"] += int(prediction["top3"][0]["name"] == truth)
        results.append(track_result)
    if number_reader is not None:
        totals["ocr"] = ocr_summary
    return {"reviewed_tracks": len(rows), "labelled_tracks": len(results),
            "summary": totals, "tracks": results,
            "caveat": "Selected track crops; no detector recall, tracker accuracy, or calibrated unknown rejection."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-csv", type=Path, required=True)
    parser.add_argument("--seed-labels", type=Path)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/soccernet_full_v8/best.pt")
    parser.add_argument("--roster-numbers", type=Path)
    parser.add_argument("--ocr-numbers", action="store_true")
    parser.add_argument("--number-reader", choices=("rapidocr", "jnr"), default="rapidocr")
    parser.add_argument("--jnr-source", type=Path, default=ROOT / "weights/uncertainty_jnr_source")
    parser.add_argument("--jnr-checkpoint", type=Path, default=ROOT / "weights/uncertainty_jnr_small.pt")
    parser.add_argument("--jnr-min-score", type=float, default=0.5)
    parser.add_argument("--jnr-max-uncertainty", type=float, default=0.5)
    parser.add_argument("--min-ocr-votes", type=int, default=2)
    parser.add_argument("--photo-weight", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for path in (args.review_csv, args.roster, args.checkpoint, args.seed_labels, args.roster_numbers):
        if path is not None and not path.exists():
            parser.error(f"Missing input: {path}")
    if not 0 <= args.photo_weight <= 1:
        parser.error("--photo-weight must be between 0 and 1")
    if args.ocr_numbers and args.roster_numbers is None:
        parser.error("--ocr-numbers requires --roster-numbers")
    if args.min_ocr_votes < 1:
        parser.error("--min-ocr-votes must be positive")
    if args.ocr_numbers and args.number_reader == "jnr" and not args.jnr_checkpoint.is_file():
        parser.error(f"Missing JNR checkpoint: {args.jnr_checkpoint}")
    if args.ocr_numbers and args.number_reader == "jnr" and not args.jnr_source.is_dir():
        parser.error(f"Missing JNR source: {args.jnr_source}")
    if not 0 <= args.jnr_min_score <= 1 or not 0 <= args.jnr_max_uncertainty <= 1:
        parser.error("JNR score and uncertainty gates must be in [0, 1]")
    rows = read_labels(args.review_csv, args.seed_labels)
    photo_weight = args.photo_weight if args.roster_numbers else 1.0
    matcher = RosterMatcher(args.checkpoint, args.roster, args.device,
                            args.roster_numbers, photo_weight)
    numbers = matcher.prototypes if args.roster_numbers else None
    roster_numbers = (json.loads(args.roster_numbers.read_text(encoding="utf-8"))
                      if args.ocr_numbers else None)
    if args.ocr_numbers:
        if args.number_reader == "jnr":
            from .jersey_model import JerseyModelReader

            number_reader = JerseyModelReader(
                args.jnr_checkpoint, args.jnr_source, roster_numbers.values(), args.device,
                args.jnr_min_score, args.jnr_max_uncertainty)
        else:
            from .jersey_ocr import JerseyNumberReader

            number_reader = JerseyNumberReader(roster_numbers.values())
    else:
        number_reader = None
    report = score_tracks(rows, args.review_csv, matcher, numbers, number_reader,
                          roster_numbers, args.min_ocr_votes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
