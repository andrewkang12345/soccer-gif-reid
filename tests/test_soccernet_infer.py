import pytest
import torch

from experiments.soccernet_full_v2.infer import (
    _preencode_jnr_tracklets,
    _preencode_stable_tracklets,
    adaptive_local_decision, adaptive_reference_mask, aggregate_tracklet,
    cached_jnr_tracklet, filter_tracklet_outliers,
    pool_identity_scores, rank, rank_many,
    stable_score_pool_prefix,
)
from experiments.soccernet_full_v2.views import fuse_global_local
from experiments.soccernet_full_v2.evaluate_global_local import score_split
from experiments.soccernet_full_v2.evaluate_adaptive_global_local import score_adaptive_split
from experiments.soccernet_full_v2.evaluate_robust_adaptive import (
    evaluate as evaluate_robust_adaptive,
)


def test_tracklet_aggregation_defaults_to_normalized_mean():
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    feature, weights = aggregate_tracklet(features)
    assert torch.allclose(feature, torch.tensor([2 ** -0.5, 2 ** -0.5]))
    assert torch.allclose(weights, torch.tensor([0.5, 0.5]))


def test_tracklet_aggregation_combines_number_margin_and_crop_area():
    features = torch.tensor([[0.6, 0.8], [1.0, 0.0]])
    anchors = torch.eye(2)
    feature, weights = aggregate_tracklet(
        features, anchors, [100, 10_000], number_margin_beta=20, crop_area_beta=0.5)
    assert weights[1] > weights[0]
    assert feature[0] > feature[1]


def test_tracklet_aggregation_rejects_missing_weight_evidence():
    features = torch.eye(2)
    with pytest.raises(ValueError, match='number'):
        aggregate_tracklet(features, number_margin_beta=10)
    with pytest.raises(ValueError, match='area'):
        aggregate_tracklet(features, crop_area_beta=0.5)
    with pytest.raises(ValueError, match='nonnegative'):
        aggregate_tracklet(features, number_margin_beta=-1)


def test_identity_score_pooling_uses_each_identity_best_frames():
    frame_scores = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    pooled, weights = pool_identity_scores(frame_scores, 10)
    assert weights[0, 0] > weights[1, 0]
    assert weights[1, 1] > weights[0, 1]
    assert torch.all(pooled > frame_scores.mean(0))


def test_identity_score_pooling_adds_candidate_independent_quality_bias():
    frame_scores = torch.tensor([[0.9, 0.4], [0.8, 0.5]])
    plain, _ = pool_identity_scores(frame_scores, 10)
    biased, weights = pool_identity_scores(
        frame_scores, 10, torch.tensor([-2.0, 2.0]), quality_scale=1.25)
    assert weights[1, 0] > weights[0, 0]
    assert biased[0] < plain[0]
    assert biased[1] > plain[1]
    with pytest.raises(ValueError, match='one value per frame'):
        pool_identity_scores(frame_scores, 10, torch.ones(3))


def test_tracklet_outlier_filter_keeps_medoid_majority_in_input_order():
    features = torch.tensor([[1.0, 0.0], [.99, .01], [0.0, 1.0], [.98, .02]])
    kept, diagnostic = filter_tracklet_outliers(
        features, similarity_threshold=.45, keep_fraction=.7)
    assert kept.tolist() == [0, 1, 3]
    assert diagnostic["triggered"]
    assert diagnostic["minimum_medoid_similarity"] == pytest.approx(0.0, abs=.03)
    assert diagnostic["input_frames"] == 4
    assert diagnostic["kept_frames"] == 3


def test_tracklet_outlier_filter_leaves_short_or_consistent_tracks_alone():
    kept, diagnostic = filter_tracklet_outliers(torch.eye(2))
    assert kept.tolist() == [0, 1]
    assert not diagnostic["triggered"]


def test_tracklet_outlier_filter_uses_conservative_default_threshold():
    features = torch.tensor([
        [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [.4, .916515],
    ])
    kept, diagnostic = filter_tracklet_outliers(features)
    assert kept.tolist() == [0, 1, 2, 3]
    assert not diagnostic["triggered"]
    kept, diagnostic = filter_tracklet_outliers(features, similarity_threshold=.45)
    assert kept.tolist() == [0, 1, 2]
    assert diagnostic["triggered"]
    consistent = torch.tensor([[1.0, 0.0], [.99, .01], [.98, .02]])
    kept, diagnostic = filter_tracklet_outliers(consistent)
    assert kept.tolist() == [0, 1, 2]
    assert not diagnostic["triggered"]


def test_identity_score_pooling_rejects_invalid_input():
    with pytest.raises(ValueError, match='nonempty'):
        pool_identity_scores(torch.empty(0, 2), 10)
    with pytest.raises(ValueError, match='positive'):
        pool_identity_scores(torch.ones(2, 2), 0)


def test_adaptive_local_decision_gates_ambiguous_global_tracklets():
    ambiguous = torch.tensor([[.51, .49], [.50, .48]])
    margin, triggered = adaptive_local_decision(ambiguous, 10, .03)
    assert margin < .03
    assert triggered
    decisive = torch.tensor([[.8, .2], [.7, .3]])
    margin, triggered = adaptive_local_decision(decisive, 10, .03)
    assert margin > .03
    assert not triggered
    with pytest.raises(ValueError, match='nonnegative'):
        adaptive_local_decision(ambiguous, 10, -.1)


def test_adaptive_reference_mask_selects_identity_outliers():
    features = torch.tensor([
        [1.0, 0.0], [.99, .01], [.98, .02], [0.0, 1.0],
        [0.0, 1.0], [.01, .99],
    ])
    selected, similarities = adaptive_reference_mask(
        features, ["a", "a", "a", "a", "b", "b"], .8)
    assert selected.tolist() == [False, False, False, True, False, False]
    assert similarities[3] < .8
    with pytest.raises(ValueError, match='align'):
        adaptive_reference_mask(features, ["a"], .8)
    with pytest.raises(ValueError, match=r'\[-1, 1\]'):
        adaptive_reference_mask(features, ["a"] * len(features), 1.1)


def test_stable_score_pool_prefix_stops_after_repeated_top_identity():
    scores = torch.tensor([
        [.9, .1], [.8, .2], [.85, .15], [.75, .25],
        [.1, .9], [.2, .8], [.3, .7], [.4, .6],
    ])
    used, stopped = stable_score_pool_prefix(scores, 10, batch_size=2, stable_checks=2)
    assert (used, stopped) == (4, True)
    used, stopped = stable_score_pool_prefix(
        scores, 10, batch_size=2, stable_checks=2, min_margin=1.)
    assert (used, stopped) == (8, False)


def test_stable_score_pool_prefix_rejects_invalid_policy():
    scores = torch.ones(2, 2)
    with pytest.raises(ValueError, match='at least two'):
        stable_score_pool_prefix(scores, 10, stable_checks=1)
    with pytest.raises(ValueError, match='nonnegative'):
        stable_score_pool_prefix(scores, 10, min_margin=-.1)


def test_reid_early_stop_requires_score_pooling_and_valid_policy():
    with pytest.raises(ValueError, match='requires identity score pooling'):
        rank('missing.pt', 'missing-roster', 'missing-query', reid_early_stop_checks=2)
    with pytest.raises(ValueError, match='at least two'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             score_pool_temperature=10, reid_early_stop_checks=1)
    with pytest.raises(ValueError, match='cannot be combined'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             score_pool_temperature=10, reid_early_stop_checks=2,
             robust_tracklet_filter=True)


def test_jnr_tracklet_numbers_require_roster_numbers():
    with pytest.raises(ValueError, match='roster-numbers'):
        rank('missing.pt', 'missing-roster', 'missing-query', jnr_tracklet_numbers=True)


def test_jnr_multiview_requires_tracklet_number_reader():
    with pytest.raises(ValueError, match='jnr-tracklet-numbers'):
        rank('missing.pt', 'missing-roster', 'missing-query', jnr_multiview=True)
    with pytest.raises(ValueError, match='jnr-tracklet-numbers'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             jnr_adaptive_multiview=True)


def test_jnr_full_and_adaptive_multiview_are_mutually_exclusive():
    with pytest.raises(ValueError, match='full or adaptive'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             jnr_tracklet_numbers=True, roster_numbers='missing.json',
             jnr_multiview=True, jnr_adaptive_multiview=True)


def test_jnr_early_stop_requires_adaptive_multiview():
    with pytest.raises(ValueError, match='requires adaptive'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             jnr_tracklet_numbers=True, roster_numbers='missing.json',
             jnr_early_stop_votes=2)
    with pytest.raises(ValueError, match='positive'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             jnr_tracklet_numbers=True, roster_numbers='missing.json',
             jnr_adaptive_multiview=True, jnr_early_stop_votes=0)
    with pytest.raises(ValueError, match='below final'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             jnr_tracklet_numbers=True, roster_numbers='missing.json',
             jnr_adaptive_multiview=True, jnr_early_stop_votes=2,
             jnr_min_votes=3)


def test_global_local_fusion_normalizes_and_checks_inputs():
    global_features = torch.tensor([[1.0, 0.0]])
    local_features = torch.tensor([[0.0, 1.0]])
    fused = fuse_global_local(global_features, local_features, 0.4)
    assert torch.allclose(fused.norm(dim=-1), torch.ones(1))
    assert fused[0, 0] > fused[0, 1]
    with pytest.raises(ValueError, match='same shape'):
        fuse_global_local(global_features, torch.eye(2), 0.4)
    with pytest.raises(ValueError, match=r'\[0, 1\]'):
        fuse_global_local(global_features, local_features, 1.1)


def test_rank_rejects_invalid_local_feature_weight_before_loading_files():
    with pytest.raises(ValueError, match='local-feature-weight'):
        rank('missing.pt', 'missing-roster', 'missing-query', local_feature_weight=-0.1)


def test_adaptive_local_features_require_fusion_and_score_pooling():
    with pytest.raises(ValueError, match='positive local-feature-weight'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             score_pool_temperature=10, adaptive_local_margin=.03)
    with pytest.raises(ValueError, match='identity score pooling'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             local_feature_weight=.4, adaptive_local_margin=.03)
    with pytest.raises(ValueError, match='nonnegative'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             local_feature_weight=.4, score_pool_temperature=10,
             adaptive_local_margin=-.01)
    with pytest.raises(ValueError, match='cannot be combined'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             local_feature_weight=.4, score_pool_temperature=10,
             adaptive_local_margin=.03, score_quality_head='head.pt')
    with pytest.raises(ValueError, match='joint calibration'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             local_feature_weight=.4, score_pool_temperature=10,
             adaptive_local_margin=.03, reid_early_stop_checks=3)
    with pytest.raises(ValueError, match='require adaptive local'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             local_feature_weight=.4, score_pool_temperature=10,
             adaptive_reference_similarity=.8)
    with pytest.raises(ValueError, match=r'\[-1, 1\]'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             local_feature_weight=.4, score_pool_temperature=10,
             adaptive_local_margin=.03, adaptive_reference_similarity=1.1)
    with pytest.raises(ValueError, match='reference-local-feature-weight'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             local_feature_weight=.4, score_pool_temperature=10,
             adaptive_local_margin=.03, adaptive_reference_similarity=.8,
             reference_local_feature_weight=1.1)


def test_rank_requires_score_pooling_for_quality_head():
    with pytest.raises(ValueError, match='requires identity score pooling'):
        rank('missing.pt', 'missing-roster', 'missing-query', score_quality_head='head.pt')


def test_factorized_assignment_scores_require_valid_weight_and_roster_numbers():
    with pytest.raises(ValueError, match='between 0 and 1'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             factorized_assignment_photo_weight=1.1)
    with pytest.raises(ValueError, match='roster-numbers'):
        rank('missing.pt', 'missing-roster', 'missing-query',
             factorized_assignment_photo_weight=0.3, score_pool_temperature=10)


def test_global_local_evaluator_scores_a_complete_roster():
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    references = query.clone()
    anchors = query.clone()
    query_rows = [
        {"pid": "a", "number": 0, "game": "g"},
        {"pid": "b", "number": 1, "game": "g"},
    ]
    reference_rows = [{"pid": "a"}, {"pid": "b"}]
    result = score_split(
        (query, references, anchors, query_rows, reference_rows),
        query, references, 0.4)
    assert result["rank1"] == 1.0
    assert result["assignment_rank1"] == 1.0


def test_adaptive_global_local_evaluator_reports_second_view_usage():
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    references = query.clone()
    anchors = query.clone()
    query_rows = [
        {"pid": "a", "number": 0, "game": "g"},
        {"pid": "b", "number": 1, "game": "g"},
    ]
    reference_rows = [{"pid": "a"}, {"pid": "b"}]
    result = score_adaptive_split(
        (query, references, anchors, query_rows, reference_rows),
        query, references, threshold=2.0)
    assert result["rank1"] == 1.0
    assert result["assignment_rank1"] == 1.0
    assert result["local_query_frame_fraction"] == 1.0
    assert result["local_total_frame_fraction"] == 1.0


def test_robust_adaptive_evaluator_preserves_clean_separable_tracklets():
    prepared = {
        "query": torch.tensor([[1.0, 0.0], [.99, .01], [0.0, 1.0], [.01, .99]]),
        "upper_query": torch.tensor([
            [1.0, 0.0], [.99, .01], [0.0, 1.0], [.01, .99],
        ]),
        "anchors": torch.eye(2),
        "photos": {"a": torch.tensor([1.0, 0.0]),
                   "b": torch.tensor([0.0, 1.0])},
        "numbers": {"a": 0, "b": 1},
        "games": {"g": {"a": [0, 1], "b": [2, 3]}},
        "local_reference_frames": 0,
        "reference_frames": 2,
    }
    result = evaluate_robust_adaptive(
        prepared, rate=0, threshold=.35, seeds=1, keep_fraction=.7)
    assert result["rank1"] == 1.0
    assert result["assignment_rank1"] == 1.0
    assert result["trigger_rate"] == 0.0


def test_rank_many_reuses_shared_models(monkeypatch, tmp_path):
    shared_ids = []

    def fake_rank(checkpoint, roster, query, _shared=None, **kwargs):
        shared_ids.append(id(_shared))
        return {"query": str(query)}

    monkeypatch.setattr("experiments.soccernet_full_v2.infer.rank", fake_rank)
    queries = [tmp_path / "track_a", tmp_path / "track_b"]
    results = rank_many("model.pt", "roster", queries)

    assert list(results) == ["track_a", "track_b"]
    assert len(set(shared_ids)) == 1


def test_rank_many_round_batches_stable_tracklets(monkeypatch, tmp_path):
    queries = [tmp_path / "track_a", tmp_path / "track_b"]
    for query in queries:
        query.mkdir()
        for index in range(6):
            (query / f"{index}.png").touch()
    calls = []

    def fake_encode(model, paths, device, local_feature_weight=0):
        calls.append([str(path) for path in paths])
        return torch.stack([
            torch.tensor([1.0, 0.0]) if path.parent.name == "track_a"
            else torch.tensor([0.0, 1.0]) for path in paths])

    monkeypatch.setattr("experiments.soccernet_full_v2.infer.encode_paths", fake_encode)
    shared = {"_rank_many_context": {
        "model": object(), "prototypes": torch.eye(2), "device": "cpu",
        "local_feature_weight": 0.,
    }}
    _preencode_stable_tracklets(
        queries, shared, max_frames=6, batch_size=2, stable_checks=2,
        min_margin=0., score_pool_temperature=10)

    assert [len(call) for call in calls] == [4, 4]
    assert len(shared["_preencoded_query_features"]) == 8
    assert not any(key.endswith("4.png") or key.endswith("5.png")
                   for key in shared["_preencoded_query_features"])


def test_rank_many_routes_remaining_queries_through_round_batcher(monkeypatch, tmp_path):
    queries = [tmp_path / name for name in ("a", "b", "c")]
    preencoded = []
    jnr_preencoded = []

    def fake_rank(checkpoint, roster, query, _shared=None, **kwargs):
        _shared["_rank_many_context"] = {}
        _shared["_jnr_rank_many_context"] = {}
        return {"query": query.name}

    def fake_preencode(remaining, shared, *args):
        preencoded.extend(path.name for path in remaining)

    def fake_jnr_preencode(remaining, shared, *args):
        jnr_preencoded.extend(path.name for path in remaining)

    monkeypatch.setattr("experiments.soccernet_full_v2.infer.rank", fake_rank)
    monkeypatch.setattr(
        "experiments.soccernet_full_v2.infer._preencode_stable_tracklets", fake_preencode)
    monkeypatch.setattr(
        "experiments.soccernet_full_v2.infer._preencode_jnr_tracklets",
        fake_jnr_preencode)
    results = rank_many(
        "model.pt", "roster", queries, score_pool_temperature=10,
        reid_early_stop_checks=3, jnr_early_stop_votes=2)

    assert list(results) == ["a", "b", "c"]
    assert preencoded == ["b", "c"]
    assert jnr_preencoded == ["b", "c"]


def test_rank_many_round_batches_jnr_tracklets(monkeypatch, tmp_path):
    queries = [tmp_path / "track_a", tmp_path / "track_b"]
    for query in queries:
        query.mkdir()
        for index in range(8):
            (query / f"{index}.png").touch()

    class FakeReader:
        allowed = {7}
        min_score = .5
        max_uncertainty = .5

        def __init__(self):
            self.batch_sizes = []

        def predict_crops(self, crops):
            self.batch_sizes.append(len(crops))
            self.last_view_evaluations_by_crop = [1] * len(crops)
            return [{"number": 7, "score": .8, "uncertainty": .1}
                    for _ in crops]

    reader = FakeReader()
    monkeypatch.setattr("cv2.imread", lambda path: path)
    shared = {"_jnr_rank_many_context": {"reader": reader}}
    _preencode_jnr_tracklets(
        queries, shared, max_frames=8, stop_votes=2, check_every=4)

    assert reader.batch_sizes == [8]
    assert len(shared["_preencoded_jnr_predictions"]) == 8
    assert not any(key.endswith("4.png") for key in shared["_preencoded_jnr_predictions"])


def test_cached_jnr_tracklet_replays_vote_stopping_and_telemetry():
    class Reader:
        allowed = {7}
        min_score = .5
        max_uncertainty = .5

    reader = Reader()
    paths = [f"{index}.png" for index in range(8)]
    prediction = {"number": 7, "score": .8, "uncertainty": .1}
    cache = {path: (prediction, 3) for path in paths[:4]}

    values = cached_jnr_tracklet(reader, paths, cache, stop_votes=2, check_every=4)
    assert len(values) == 4
    assert reader.last_crops_processed == 4
    assert reader.last_view_evaluations == 12
    assert cached_jnr_tracklet(reader, paths, {}, 2, 4) is None


def test_rank_many_rejects_duplicate_query_names(tmp_path):
    with pytest.raises(ValueError, match="unique"):
        rank_many("model.pt", "roster", [tmp_path / "a" / "track", tmp_path / "b" / "track"])
