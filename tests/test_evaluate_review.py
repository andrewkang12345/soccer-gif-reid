import csv

import numpy as np
import pytest
import torch
from PIL import Image

from experiments.soccernet_full_v2.evaluate_review import read_labels, score_tracks


def write_csv(path, fields, records):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def test_seed_labels_join_by_shot_and_track_without_changing_review_csv(tmp_path):
    review = tmp_path / "labels.csv"
    seed = tmp_path / "seed.csv"
    write_csv(review, ["shot", "track_id", "sample_paths", "true_name_or_unknown"], [
        {"shot": 0, "track_id": 3, "sample_paths": "a.jpg", "true_name_or_unknown": ""},
        {"shot": 1, "track_id": 3, "sample_paths": "b.jpg", "true_name_or_unknown": ""},
    ])
    write_csv(seed, ["shot", "track_id", "true_name_or_unknown"], [
        {"shot": 1, "track_id": 3, "true_name_or_unknown": "Alex"},
    ])
    rows = read_labels(review, seed)
    assert [row["true_name_or_unknown"] for row in rows] == ["", "Alex"]
    assert "Alex" not in review.read_text(encoding="utf-8")


def test_seed_labels_reject_missing_track(tmp_path):
    review = tmp_path / "labels.csv"
    seed = tmp_path / "seed.csv"
    write_csv(review, ["shot", "track_id", "true_name_or_unknown"], [
        {"shot": 0, "track_id": 1, "true_name_or_unknown": ""},
    ])
    write_csv(seed, ["shot", "track_id", "true_name_or_unknown"], [
        {"shot": 0, "track_id": 2, "true_name_or_unknown": "Alex"},
    ])
    with pytest.raises(ValueError, match="missing seed track"):
        read_labels(review, seed)


def test_score_tracks_counts_only_confirmed_known_labels(tmp_path):
    crop = tmp_path / "crop.jpg"
    Image.fromarray(np.zeros((12, 12, 3), dtype=np.uint8)).save(crop)
    rows = [
        {"shot": "0", "track_id": "1", "sample_paths": str(crop),
         "true_name_or_unknown": "Alex"},
        {"shot": "0", "track_id": "2", "sample_paths": str(crop),
         "true_name_or_unknown": "Unknown"},
        {"shot": "0", "track_id": "3", "sample_paths": str(crop),
         "true_name_or_unknown": ""},
    ]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def encode_crops(self, crops):
            return torch.tensor([[1.0, 0.0] for _ in crops])

    report = score_tracks(rows, tmp_path / "labels.csv", Matcher())
    assert report["labelled_tracks"] == 2
    assert report["summary"]["photo"] == {
        "known_correct": 1, "known_total": 1, "unknown_tracks": 1,
    }
    assert report["tracks"][1]["methods"]["photo"]["top3"][0]["name"] == "Alex"


def test_score_tracks_reports_ocr_reads_separately_from_name_ranking(tmp_path):
    crop = tmp_path / "crop.jpg"
    Image.fromarray(np.zeros((12, 12, 3), dtype=np.uint8)).save(crop)
    rows = [{"shot": "0", "track_id": "1", "sample_paths": f"{crop};{crop}",
             "true_name_or_unknown": "Alex"}]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def encode_crops(self, crops):
            return torch.tensor([[0.0, 1.0] for _ in crops])

    report = score_tracks(rows, tmp_path / "labels.csv", Matcher(),
                          number_reader=lambda crop: 7,
                          roster_numbers={"Alex": 7, "Blair": 9})
    assert report["summary"]["photo"]["known_correct"] == 0
    assert report["summary"]["ocr"] == {
        "known_with_correct_read": 1, "known_with_confirmed_correct_number": 1,
        "known_total": 1, "unknown_with_confirmed_number": 0,
    }
    assert report["tracks"][0]["ocr"]["reads"] == [7, 7]


def test_score_tracks_keeps_photo_and_fused_rankings_separate(tmp_path):
    crop = tmp_path / "crop.jpg"
    Image.fromarray(np.zeros((12, 12, 3), dtype=np.uint8)).save(crop)
    rows = [{"shot": "0", "track_id": "1", "sample_paths": str(crop),
             "true_name_or_unknown": "Alex"}]

    class Matcher:
        identities = ["Alex", "Blair"]
        photo_prototypes = torch.eye(2)
        prototypes = torch.flip(torch.eye(2), dims=[0])

        def encode_crops(self, crops):
            return torch.tensor([[1.0, 0.0] for _ in crops])

    report = score_tracks(rows, tmp_path / "labels.csv", Matcher(), Matcher.prototypes)
    assert report["summary"]["photo"]["known_correct"] == 1
    assert report["summary"]["photo_number"]["known_correct"] == 0
