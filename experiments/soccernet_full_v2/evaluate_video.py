"""Evaluate displayed track names against independently reviewed video tracks."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def evaluate(labels_path, predictions_path, metadata_path, roster_names=None):
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if predictions["video_sha256"] != metadata["video_sha256"]:
        raise ValueError("Review and predictions refer to different videos")
    if predictions["frames_processed"] != metadata["frames_processed"]:
        raise ValueError("Review and predictions used different frame ranges")
    if (predictions.get("tracking_settings") is not None and
            metadata.get("tracking_settings") is not None and
            predictions["tracking_settings"] != metadata["tracking_settings"]):
        raise ValueError("Review and predictions used different tracking settings")
    if metadata["max_tracks"] != 0 or metadata["exported_tracks"] != metadata["detected_tracks"]:
        raise ValueError("Review must export every detected track; use --max-tracks 0 --min-crop-side 1")

    with labels_path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("Review contains no tracks")
    track_predictions = {(int(row["shot"]), int(row["track_id"])): row
                         for row in predictions["tracks"]}
    if len(track_predictions) != len(predictions["tracks"]):
        raise ValueError("Duplicate prediction track IDs")
    label_keys = [(int(row["shot"]), int(row["track_id"])) for row in rows]
    if len(label_keys) != len(set(label_keys)) or set(label_keys) != set(track_predictions):
        raise ValueError("Label and prediction track IDs differ")

    known_frames = Counter()
    unknown_frames = Counter()
    known_tracks = Counter()
    unknown_tracks = Counter()
    mixed_tracks = 0
    unclear_tracks = 0
    name_switches = 0
    for key, row in zip(label_keys, rows):
        predicted = track_predictions[key]
        if (int(row["first_frame"]) != predicted["first_frame"] or
                int(row["last_frame"]) != predicted["last_frame"]):
            raise ValueError(f"Track boundaries differ for {key}; rerun review with matching detector settings")
        truth = row["true_name_or_unknown"].strip()
        if not truth:
            raise ValueError(f"Unlabelled track {key}; label it before scoring")
        if roster_names is not None and truth not in {"Unknown", "Mixed", "Unclear"} and truth not in roster_names:
            raise ValueError(f"Label is not in the roster: {truth}")
        displayed = Counter(predicted["displayed"])
        if not displayed or sum(displayed.values()) != int(row["frames_seen"]):
            raise ValueError(f"Display count differs from review for {key}")
        name_switches += predicted["name_switches"]
        if truth == "Mixed":
            mixed_tracks += 1
            continue
        if truth == "Unclear":
            unclear_tracks += 1
            continue
        majority = max(displayed, key=lambda name: (displayed[name], name == "Unknown", name))
        if truth == "Unknown":
            unknown_tracks["unnamed" if majority == "Unknown" else "false_named"] += 1
            for name, count in displayed.items():
                unknown_frames["unnamed" if name == "Unknown" else "false_named"] += count
        else:
            def category(name):
                return "unnamed" if name == "Unknown" else "correct" if name == truth else "wrong"

            known_tracks[category(majority)] += 1
            for name, count in displayed.items():
                known_frames[category(name)] += count

    def rates(counts):
        total = sum(counts.values())
        return {name: round(value / total, 4) for name, value in counts.items()} if total else {}

    return {
        "video_sha256": predictions["video_sha256"],
        "frames_processed": predictions["frames_processed"],
        "processing_fps": predictions["processing_fps"],
        "tracking_settings": predictions.get("tracking_settings"),
        "reviewed_tracks": len(rows),
        "mixed_identity_tracks": mixed_tracks,
        "unclear_tracks": unclear_tracks,
        "scored_tracks": len(rows) - mixed_tracks - unclear_tracks,
        "scored_track_fraction": round((len(rows) - mixed_tracks - unclear_tracks) / len(rows), 4),
        "known_tracks": dict(known_tracks),
        "known_track_rates": rates(known_tracks),
        "unknown_person_tracks": dict(unknown_tracks),
        "unknown_person_track_rates": rates(unknown_tracks),
        "known_track_frames": dict(known_frames),
        "known_track_frame_rates": rates(known_frames),
        "unknown_person_track_frames": dict(unknown_frames),
        "unknown_person_track_frame_rates": rates(unknown_frames),
        "name_switches": name_switches,
        "scope": "Detected tracks only; this does not measure missed players or detector recall.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = args.labels.parent / "metadata.json"
    for path in (args.labels, args.predictions, metadata):
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not args.roster.is_dir():
        parser.error(f"Missing roster: {args.roster}")
    report = evaluate(args.labels, args.predictions, metadata,
                      {path.name for path in args.roster.iterdir() if path.is_dir()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
