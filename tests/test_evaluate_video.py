import csv
import json

import pytest

from experiments.soccernet_full_v2.evaluate_video import evaluate


def review_files(tmp_path):
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "shot", "track_id", "first_frame", "last_frame", "frames_seen",
            "true_name_or_unknown",
        ])
        writer.writeheader()
        writer.writerows([
            {"shot": 0, "track_id": 1, "first_frame": 0, "last_frame": 2,
             "frames_seen": 3, "true_name_or_unknown": "Alex"},
            {"shot": 0, "track_id": 2, "first_frame": 0, "last_frame": 2,
             "frames_seen": 3, "true_name_or_unknown": "Unknown"},
            {"shot": 0, "track_id": 3, "first_frame": 0, "last_frame": 2,
             "frames_seen": 3, "true_name_or_unknown": "Mixed"},
        ])
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps({
        "video_sha256": "video", "frames_processed": 3, "processing_fps": 10.0,
        "tracking_settings": {"tracker": "bytetrack.yaml"},
        "tracks": [
            {"shot": 0, "track_id": 1, "first_frame": 0, "last_frame": 2,
             "displayed": {"Unknown": 1, "Alex": 2}, "name_switches": 0},
            {"shot": 0, "track_id": 2, "first_frame": 0, "last_frame": 2,
             "displayed": {"Unknown": 1, "Blair": 2}, "name_switches": 0},
            {"shot": 0, "track_id": 3, "first_frame": 0, "last_frame": 2,
             "displayed": {"Alex": 3}, "name_switches": 1},
        ],
    }), encoding="utf-8")
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({
        "video_sha256": "video", "frames_processed": 3,
        "tracking_settings": {"tracker": "bytetrack.yaml"},
        "max_tracks": 0, "detected_tracks": 3, "exported_tracks": 3,
    }), encoding="utf-8")
    return labels, predictions, metadata


def test_video_metrics_separate_correct_abstention_false_names_and_mixed(tmp_path):
    report = evaluate(*review_files(tmp_path))
    assert report["known_tracks"] == {"correct": 1}
    assert report["known_track_frames"] == {"unnamed": 1, "correct": 2}
    assert report["unknown_person_tracks"] == {"false_named": 1}
    assert report["unknown_person_track_frames"] == {"unnamed": 1, "false_named": 2}
    assert report["mixed_identity_tracks"] == 1
    assert report["scored_tracks"] == 2
    assert report["name_switches"] == 1


def test_video_metrics_reject_mismatched_source_and_incomplete_review(tmp_path):
    labels, predictions, metadata = review_files(tmp_path)
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["video_sha256"] = "different"
    metadata.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="different videos"):
        evaluate(labels, predictions, metadata)
    payload["video_sha256"] = "video"
    payload["max_tracks"] = 40
    metadata.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="every detected track"):
        evaluate(labels, predictions, metadata)


def test_video_metrics_reject_mismatched_tracker_settings(tmp_path):
    labels, predictions, metadata = review_files(tmp_path)
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["tracking_settings"] = {"tracker": "botsort.yaml"}
    metadata.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="tracking settings"):
        evaluate(labels, predictions, metadata)
