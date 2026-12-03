import pytest
import torch

from experiments.soccernet_full_v2.evaluate_clip_ensemble import (
    adaptive_number_metrics,
    fuse_embeddings,
    select_factorized_profile,
)


def test_fuse_embeddings_matches_weighted_cosine_scores():
    large_query = torch.tensor([[1.0, 0.0]])
    large_gallery = torch.tensor([[0.0, 1.0]])
    small_query = torch.tensor([[1.0, 0.0]])
    small_gallery = torch.tensor([[1.0, 0.0]])

    query = fuse_embeddings(large_query, small_query, 0.25)
    gallery = fuse_embeddings(large_gallery, small_gallery, 0.25)

    assert torch.dot(query[0], gallery[0]).item() == pytest.approx(0.25)


def test_fuse_embeddings_rejects_misaligned_or_invalid_inputs():
    with pytest.raises(ValueError, match="same observations"):
        fuse_embeddings(torch.eye(2), torch.ones(1, 2), 0.25)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fuse_embeddings(torch.eye(2), torch.eye(2), 1.1)


def test_adaptive_number_metrics_only_invokes_small_model_below_margin():
    units = [
        {
            "player": "a", "match": "m", "truth": 1,
            "large_scores": torch.tensor([0.9, 0.8]).numpy(),
            "small_scores": torch.tensor([0.0, 1.0]).numpy(),
            "large_margin": 0.1, "frames": 3,
        },
        {
            "player": "b", "match": "m", "truth": 0,
            "large_scores": torch.tensor([0.9, 0.1]).numpy(),
            "small_scores": torch.tensor([0.0, 1.0]).numpy(),
            "large_margin": 0.8, "frames": 1,
        },
    ]

    metrics, ranks = adaptive_number_metrics(units, 0.5, 0.2)

    assert ranks.tolist() == [1, 1]
    assert metrics["small_model_unit_fraction"] == 0.5
    assert metrics["small_model_frame_fraction"] == 0.75


def test_factorized_selection_keeps_zero_weight_when_metrics_tie():
    common = {"assignment_rank1": 0.9, "MRR": 0.8, "rank1": 0.7}
    grid = [
        {**common, "small_weight": 0.0, "small_model_frame_fraction": 0.0},
        {**common, "small_weight": 0.1, "small_model_frame_fraction": 0.2},
    ]

    assert select_factorized_profile(grid)["small_weight"] == 0.0
