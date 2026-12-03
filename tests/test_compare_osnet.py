import pytest
import torch

from experiments.soccernet_full_v2.compare_osnet import fused


def artifact(query, gallery, suffix=""):
    return {
        "query": torch.tensor(query, dtype=torch.float32),
        "gallery": torch.tensor(gallery, dtype=torch.float32),
        "query_ids": ["query" + suffix],
        "gallery_ids": ["gallery" + suffix],
        "query_paths": ["query.jpg" + suffix],
        "gallery_paths": ["gallery.jpg" + suffix],
    }


def test_fused_features_reproduce_weighted_cosine_scores():
    first = artifact([[1.0, 0.0]], [[0.0, 1.0]])
    second = artifact([[1.0, 0.0]], [[1.0, 0.0]])

    combined = fused(first, second, 0.25)

    assert torch.dot(combined["query"][0], combined["gallery"][0]).item() == pytest.approx(0.25)


def test_fused_features_reject_misaligned_artifacts():
    first = artifact([[1.0, 0.0]], [[0.0, 1.0]])
    second = artifact([[1.0, 0.0]], [[1.0, 0.0]], suffix="-other")

    with pytest.raises(ValueError, match="query_ids"):
        fused(first, second, 0.25)
