import torch
import numpy as np

from experiments.soccernet_full_v2 import number_channel
from experiments.soccernet_full_v2.adaptive_fusion import (
    ALPHAS, apply_policy, cluster_bootstrap, metrics,
    number_weighted_tracklet_ranks, select,
)


def test_feature_cache_requires_matching_fingerprint(tmp_path, monkeypatch):
    calls = []

    def fake_encode(model, rows, device, workers, batch):
        calls.append((device, workers, batch))
        return torch.tensor([[float(len(calls))]])

    monkeypatch.setattr(number_channel, "encode", fake_encode)
    path = tmp_path / "features.pt"
    rows = [{"path": "image.jpg"}]
    first = {"checkpoint_sha256": "one", "device_type": "cpu"}
    second = {"checkpoint_sha256": "two", "device_type": "cpu"}

    assert number_channel.cached(object(), rows, path, first, "cpu", 0, 2).item() == 1
    assert number_channel.cached(object(), rows, path, first, "cpu", 0, 2).item() == 1
    assert len(calls) == 1
    assert number_channel.cached(object(), rows, path, second, "cpu", 0, 2).item() == 2
    assert len(calls) == 2
    assert torch.load(path, weights_only=True)["fingerprint"] == second


def test_adaptive_fusion_selects_number_weight_only_for_confident_observations():
    ranks = {alpha: np.array([2, 2]) for alpha in ALPHAS}
    ranks[0.4] = np.array([1, 2])
    ranks[0.5] = np.array([2, 1])
    saved = {"ranks": ranks, "number_margin": np.array([0.1, 0.01]),
             "pid": np.array(["a", "b"])}

    fixed, adaptive = select(saved)
    changed, fraction = apply_policy(saved, adaptive["policy"])

    assert fixed["metrics"]["rank1"] == 0.5
    assert metrics(changed)["rank1"] == 1.0
    assert adaptive["policy"]["confident_photo_weight"] == 0.4
    assert adaptive["policy"]["ambiguous_photo_weight"] == 0.5
    assert fraction == 0.5


def test_player_cluster_bootstrap_reports_paired_deltas():
    result = cluster_bootstrap(np.array([2, 1, 2]), np.array([1, 1, 2]),
                               np.array(["a", "a", "b"]), draws=50, seed=1)
    assert result["rank1"]["delta"] == 1 / 3
    assert set(result) == {"rank1", "top3", "MRR"}


def test_number_weighted_tracklets_preserve_clear_identity_tracks():
    query = torch.tensor([[1.0, 0.0], [1.0, 0.0],
                          [0.0, 1.0], [0.0, 1.0]])
    references = torch.eye(2)
    query_rows = [
        {"game": "g", "pid": "a", "number": 0},
        {"game": "g", "pid": "a", "number": 0},
        {"game": "g", "pid": "b", "number": 1},
        {"game": "g", "pid": "b", "number": 1},
    ]
    reference_rows = [{"pid": "a"}, {"pid": "b"}]

    ranks, pids = number_weighted_tracklet_ranks(
        query, references, torch.eye(2), query_rows, reference_rows, beta=10, alpha=0.5)

    assert ranks.tolist() == [1, 1]
    assert pids.tolist() == ["a", "b"]
