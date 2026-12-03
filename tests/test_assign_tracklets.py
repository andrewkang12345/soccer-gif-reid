import json

import numpy as np
import pytest

from experiments.soccernet_full_v2.assign_tracklets import (
    assign_complete_tracklets,
    csls_scores,
    inverted_softmax_scores,
    linear_assignment,
    resolve_number_constraints,
    resolve_score_normalization,
    self_seeded_team_color_adjustment,
    refine_self_seeded_team_colors,
    soft_number_adjustment,
    soft_team_color_adjustment,
    sinkhorn_scores,
)
from experiments.soccernet_full_v2.normalize_rankings import normalize_ranking_batch
from experiments.soccernet_full_v2.evaluate_jnr_gating import constrain_scores


def test_linear_assignment_finds_global_optimum_not_rowwise_duplicates():
    scores = np.array([[0.90, 0.80], [0.85, 0.10]])
    assert linear_assignment(-scores).tolist() == [1, 0]


def test_linear_assignment_allows_more_roster_identities_than_tracklets():
    scores = np.array([[0.9, 0.1, 0.2], [0.8, 0.7, 0.3]])
    assigned = linear_assignment(-scores)
    assert assigned.tolist() == [0, 1]
    assert len(set(assigned)) == 2


def test_csls_reduces_identity_hubs():
    scores = np.array([[0.90, 0.80], [0.85, 0.10]])
    normalized = csls_scores(scores, 2)
    assert scores.argmax(axis=1).tolist() == [0, 0]
    assert normalized.argmax(axis=1).tolist() == [1, 0]


def test_inverted_softmax_reduces_identity_hubs():
    scores = np.array([[0.90, 0.80], [0.85, 0.10]])
    normalized = inverted_softmax_scores(scores, 20)
    assert scores.argmax(axis=1).tolist() == [0, 0]
    assert normalized.argmax(axis=1).tolist() == [1, 0]


@pytest.mark.parametrize("inverse_temperature", [0, -1])
def test_inverted_softmax_requires_positive_temperature(inverse_temperature):
    with pytest.raises(ValueError, match="positive"):
        inverted_softmax_scores(np.ones((2, 2)), inverse_temperature)


def test_sinkhorn_reduces_identity_hubs():
    scores = np.array([[0.90, 0.80], [0.85, 0.10]])
    normalized = sinkhorn_scores(scores, 40, 20)
    assert scores.argmax(axis=1).tolist() == [0, 0]
    assert normalized.argmax(axis=1).tolist() == [1, 0]
    assert np.isfinite(normalized).all()


@pytest.mark.parametrize("inverse_temperature,iterations", [(0, 20), (40, 0)])
def test_sinkhorn_requires_positive_parameters(inverse_temperature, iterations):
    with pytest.raises(ValueError, match="positive"):
        sinkhorn_scores(np.ones((2, 2)), inverse_temperature, iterations)


def test_auto_normalization_routes_only_complete_identity_pooled_batches():
    config = {"score_pool_temperature": 10}
    assert resolve_score_normalization("auto", 3, 4, config)[0] == "sinkhorn40x20"
    assert resolve_score_normalization("auto", 2, 3, config)[0] == "csls2"
    assert resolve_score_normalization("auto", 4, 4, {})[0] == "csls2"
    assert resolve_score_normalization("none", 4, 4, config)[0] == "none"


def test_jnr_evaluation_masks_only_confirmed_mismatched_numbers():
    scores = np.array([[0.9, 0.8], [0.7, 0.6]])
    constrained = constrain_scores(
        scores, ["Alex", "Blair"], {"Alex": 1, "Blair": 2}, [2, None])
    assert constrained[0, 0] < -1e8
    assert constrained[0, 1] == scores[0, 1]
    assert np.array_equal(constrained[1], scores[1])


def test_capacity_aware_single_votes_preserve_repeats_and_fill_open_numbers():
    evidence = [
        {"confirmed_number": 1, "used_single_vote": False},
        {"confirmed_number": 1, "used_single_vote": True,
         "single_vote_candidate": {"number": 1, "score": .999, "uncertainty": .001}},
        {"confirmed_number": 2, "used_single_vote": True,
         "single_vote_candidate": {"number": 2, "score": .98, "uncertainty": .01}},
    ]
    resolved, accepted = resolve_number_constraints(
        evidence, {"Alex": 1, "Blair": 2, "Casey": 3}, True)
    assert resolved == [1, None, 2]
    assert accepted == [False, False, True]


def test_soft_team_color_uses_only_team_unique_number_seeds():
    descriptors = [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]]
    adjustment, diagnostic = soft_team_color_adjustment(
        descriptors, [7, 8, None],
        {"Alex": 7, "Blair": 8, "Casey": 9},
        {"Alex": "A", "Blair": "B", "Casey": "A"})
    assert adjustment.shape == (3, 3)
    assert adjustment[2, 0] > adjustment[2, 1]
    assert adjustment[2, 2] == adjustment[2, 0]
    assert diagnostic == {
        "seeded_teams": 2, "seeded_tracklets": 2, "described_tracklets": 3}


def test_soft_team_color_is_zero_without_two_seeded_teams():
    adjustment, diagnostic = soft_team_color_adjustment(
        [[1.0, 0.0], None], [7, None],
        {"Alex": 7, "Blair": 8}, {"Alex": "A", "Blair": "B"})
    assert np.array_equal(adjustment, np.zeros((2, 2)))
    assert diagnostic["seeded_teams"] == 1


def test_self_seeded_team_color_uses_batch_top1_team_prototypes():
    identities = ["A1", "A2", "B1", "B2"]
    teams = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}
    descriptors = [[1.0, 0.0], [.9, .1], [0.0, 1.0], [.1, .9]]
    scores = np.array([
        [3.0, 2.0, 0.0, 0.0],
        [2.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 2.0],
        [0.0, 0.0, 2.0, 3.0],
    ])
    adjustment, diagnostic = self_seeded_team_color_adjustment(
        descriptors, scores, identities, teams)
    assert np.all(adjustment[:2, :2] > adjustment[:2, 2:])
    assert np.all(adjustment[2:, 2:] > adjustment[2:, :2])
    assert diagnostic == {
        "seeded_teams": 2, "seeded_tracklets": 4, "described_tracklets": 4}


def test_iterative_team_color_matches_one_pass_and_reports_convergence():
    identities = ["A1", "A2", "B1", "B2"]
    teams = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}
    descriptors = [[1.0, 0.0], [.9, .1], [0.0, 1.0], [.1, .9]]
    scores = np.array([
        [3.0, 2.0, 0.0, 0.0],
        [2.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 2.0],
        [0.0, 0.0, 2.0, 3.0],
    ])
    adjustment, _ = self_seeded_team_color_adjustment(
        descriptors, sinkhorn_scores(scores, 40, 20), identities, teams)
    adjusted, diagnostic = refine_self_seeded_team_colors(
        descriptors, scores, identities, teams, .1, max_iterations=5)
    assert np.allclose(adjusted, scores + .1 * adjustment)
    assert diagnostic["iterations_run"] == 1
    assert diagnostic["converged"]
    assert not diagnostic["cycle_detected"]


def test_team_color_minimum_similarity_gates_outlier_descriptor():
    identities = ["A1", "A2", "B1", "B2"]
    teams = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}
    descriptors = [[1., 0., 0.], [.9, .1, 0.],
                   [0., 1., 0.], [0., .9, .1], [0., 0., 1.]]
    scores = np.array([
        [3., 2., 0., 0.], [2., 3., 0., 0.],
        [0., 0., 3., 2.], [0., 0., 2., 3.],
        [3., 2., 0., 0.],
    ])
    adjustment, diagnostic = self_seeded_team_color_adjustment(
        descriptors, scores, identities, teams, minimum_similarity=.6)
    assert np.any(adjustment[:4])
    assert np.array_equal(adjustment[4], np.zeros(4))
    assert diagnostic["gated_tracklets"] == 1


@pytest.mark.parametrize("iterations", (0, -1, 1.5, True))
def test_iterative_team_color_rejects_invalid_iteration_count(iterations):
    with pytest.raises(ValueError, match="positive integer"):
        refine_self_seeded_team_colors([], np.ones((1, 1)), ["A"], {"A": "A"},
                                       .1, max_iterations=iterations)


@pytest.mark.parametrize("minimum_similarity", (-.1, 1.1, np.nan))
def test_iterative_team_color_rejects_invalid_minimum_similarity(minimum_similarity):
    with pytest.raises(ValueError, match="minimum similarity"):
        refine_self_seeded_team_colors(
            [], np.ones((1, 1)), ["A"], {"A": "A"}, .1,
            minimum_similarity=minimum_similarity)


def test_soft_number_maps_roster_probabilities_to_duplicate_numbers():
    adjustment, diagnostic = soft_number_adjustment([
        {"soft_number_evidence": {"7": .2, "8": -.1}},
        {"soft_number_evidence": {"7": -.2, "8": .3}},
    ], {"Alex": 7, "Blair": 8, "Casey": 7})
    assert adjustment.tolist() == [[.2, -.1, .2], [-.2, .3, -.2]]
    assert diagnostic == {"described_tracklets": 2}


def test_complete_assignment_uses_soft_team_color_as_tie_breaker(tmp_path):
    identities = ("A_seed", "A_player", "B_seed", "B_player")
    numbers = (7, 16, 8, 16)
    teams = ("A", "A", "B", "B")
    scores = (
        (0.95, 0.10, 0.05, 0.04),
        (0.05, 0.04, 0.95, 0.10),
        (0.03, 0.79, 0.02, 0.80),
        (0.02, 0.80, 0.03, 0.79),
    )
    descriptors = ([1.0, 0.0], [0.0, 1.0], [.99, .01], [.01, .99])
    confirmed = (7, 8, None, None)
    paths = []
    for index in range(4):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "same-config",
            "identities": 4,
            "team_color_descriptor": descriptors[index],
            "jersey_number_evidence": {"confirmed_number": confirmed[index]},
            "ranked_identities": [
                {"identity": identity, "similarity": score,
                 "number": number, "team": team}
                for identity, score, number, team in zip(
                    identities, scores[index], numbers, teams)
            ],
        }), encoding="utf-8")
        paths.append(path)
    baseline = assign_complete_tracklets(paths, "none")
    adjusted = assign_complete_tracklets(paths, "none", team_color_weight=.05)
    assert [row["identity"] for row in baseline["assignments"]][-2:] == [
        "B_player", "A_player"]
    assert [row["identity"] for row in adjusted["assignments"]][-2:] == [
        "A_player", "B_player"]
    assert adjusted["team_color"] == {
        "seeded_teams": 2, "seeded_tracklets": 2, "described_tracklets": 4}


def test_complete_assignment_uses_soft_number_probabilities(tmp_path):
    paths = []
    for index, (scores, evidence) in enumerate((
            ((.79, .80), {"1": .3, "2": -.1}),
            ((.80, .79), {"1": -.1, "2": .3}))):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "same-config",
            "identities": 2,
            "jersey_number_evidence": {
                "confirmed_number": None, "soft_number_evidence": evidence},
            "ranked_identities": [
                {"identity": identity, "similarity": score, "number": number}
                for identity, score, number in zip(
                    ("Alex", "Blair"), scores, (1, 2))
            ],
        }), encoding="utf-8")
        paths.append(path)
    baseline = assign_complete_tracklets(paths, "none")
    adjusted = assign_complete_tracklets(paths, "none", soft_number_weight=.05)
    assert [row["identity"] for row in baseline["assignments"]] == ["Blair", "Alex"]
    assert [row["identity"] for row in adjusted["assignments"]] == ["Alex", "Blair"]
    assert adjusted["soft_number"] == {"described_tracklets": 2}


def test_complete_tracklets_are_assigned_one_to_one(tmp_path):
    rows = [
        [("Alex", 0.90), ("Blair", 0.80)],
        [("Alex", 0.85), ("Blair", 0.10)],
    ]
    paths = []
    for index, ranked in enumerate(rows):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "same-config",
            "scoring_config": {"photo_weight": 0.4},
            "identities": 2,
            "ranked_identities": [
                {"identity": identity, "similarity": similarity}
                for identity, similarity in ranked
            ],
        }), encoding="utf-8")
        paths.append(path)
    result = assign_complete_tracklets(paths)
    assert result["score_normalization_requested"] == "auto"
    assert result["score_normalization"] == "csls2"
    assert [row["identity"] for row in result["assignments"]] == ["Blair", "Alex"]
    assert [row["normalized_independent_identity"] for row in result["assignments"]] == ["Blair", "Alex"]
    assert [row["changed_by_assignment"] for row in result["assignments"]] == [False, False]
    assert "team_color" not in result


def test_complete_tracklets_can_use_factorized_scores_only_for_assignment(tmp_path):
    rows = [
        [("Alex", 0.90, 0.90), ("Blair", 0.80, 0.10)],
        [("Alex", 0.85, 0.20), ("Blair", 0.10, 0.80)],
    ]
    paths = []
    for index, ranked in enumerate(rows):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "factorized-config",
            "identities": 2,
            "ranked_identities": [
                {"identity": identity, "similarity": similarity,
                 "factorized_assignment_similarity": factorized}
                for identity, similarity, factorized in ranked
            ],
        }), encoding="utf-8")
        paths.append(path)
    baseline = assign_complete_tracklets(paths, "none")
    factorized = assign_complete_tracklets(paths, "none", factorized_scores=True)
    assert [row["identity"] for row in baseline["assignments"]] == ["Blair", "Alex"]
    assert [row["identity"] for row in factorized["assignments"]] == ["Alex", "Blair"]
    assert [row["independent_identity"] for row in factorized["assignments"]] == [
        "Alex", "Alex"]
    assert factorized["assignments"][0]["similarity"] == pytest.approx(0.9)
    assert factorized["assignments"][0]["independent_ranking_similarity"] == pytest.approx(0.9)
    assert type(factorized["assignments"][0]["changed_by_number_constraint"]) is bool
    assert factorized["factorized_assignment_scores"]


def test_complete_factorized_assignment_can_self_seed_team_colors(tmp_path):
    paths = []
    for index, (scores, descriptor) in enumerate((
            ((.9, .1), [1.0, 0.0]), ((.1, .9), [0.0, 1.0]))):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "factorized-team-config",
            "scoring_config": {"score_pool_temperature": 10},
            "identities": 2,
            "team_color_descriptor": descriptor,
            "ranked_identities": [
                {"identity": identity, "similarity": score,
                 "factorized_assignment_similarity": score, "team": team}
                for identity, score, team in zip(
                    ("Alex", "Blair"), scores, ("A", "B"))
            ],
        }), encoding="utf-8")
        paths.append(path)
    result = assign_complete_tracklets(
        paths, factorized_scores=True, self_seeded_team_color_weight=.1,
        self_seeded_team_color_min_similarity=.6)
    assert [row["identity"] for row in result["assignments"]] == ["Alex", "Blair"]
    assert result["self_seeded_team_color_min_similarity"] == .6
    assert result["self_seeded_team_color"] == {
        "seeded_teams": 2, "seeded_tracklets": 2, "described_tracklets": 2,
        "gated_tracklets": 0}
    assert "cue_adjusted_similarity" in result["assignments"][0]
    iterative = assign_complete_tracklets(
        paths, factorized_scores=True, self_seeded_team_color_weight=.1,
        self_seeded_team_color_iterations=5)
    assert iterative["self_seeded_team_color_iterations"] == 5
    assert iterative["self_seeded_team_color"]["converged"]
    assert iterative["self_seeded_team_color"]["iterations_run"] == 1
    with pytest.raises(ValueError, match="requires factorized"):
        assign_complete_tracklets(paths, self_seeded_team_color_weight=.1)
    with pytest.raises(ValueError, match="requires sinkhorn40x20"):
        assign_complete_tracklets(
            paths, "none", factorized_scores=True,
            self_seeded_team_color_weight=.1)
    with pytest.raises(ValueError, match="without external JNR"):
        assign_complete_tracklets(
            paths, factorized_scores=True, team_color_weight=.05,
            self_seeded_team_color_weight=.1)


def test_complete_tracklets_require_emitted_factorized_scores(tmp_path):
    path = tmp_path / "track.json"
    path.write_text(json.dumps({
        "checkpoint": "/checkpoint.pt",
        "scoring_fingerprint": "plain-config",
        "identities": 1,
        "ranked_identities": [{"identity": "Alex", "similarity": 0.9}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="regenerate rankings"):
        assign_complete_tracklets([path], "none", factorized_scores=True)


def test_complete_tracklets_reject_nonfinite_team_color_weight():
    with pytest.raises(ValueError, match="nonnegative"):
        assign_complete_tracklets([], team_color_weight=float("nan"))


def test_complete_tracklets_accept_inverted_softmax(tmp_path):
    paths = []
    for index, scores in enumerate(([0.90, 0.80], [0.85, 0.10])):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "same-config",
            "identities": 2,
            "ranked_identities": [
                {"identity": identity, "similarity": similarity}
                for identity, similarity in zip(("Alex", "Blair"), scores)
            ],
        }), encoding="utf-8")
        paths.append(path)
    result = assign_complete_tracklets(paths, "inverted20")
    assert result["score_normalization"] == "inverted20"
    assert [row["normalized_independent_identity"] for row in result["assignments"]] == [
        "Blair", "Alex"]


def test_complete_tracklets_auto_select_sinkhorn_for_identity_pooling(tmp_path):
    paths = []
    for index, scores in enumerate(([0.90, 0.80], [0.85, 0.10])):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "same-config",
            "scoring_config": {"score_pool_temperature": 10},
            "identities": 2,
            "ranked_identities": [
                {"identity": identity, "similarity": similarity}
                for identity, similarity in zip(("Alex", "Blair"), scores)
            ],
        }), encoding="utf-8")
        paths.append(path)
    result = assign_complete_tracklets(paths)
    assert result["score_normalization_requested"] == "auto"
    assert result["score_normalization"] == "sinkhorn40x20"
    assert result["tracklet_coverage"] == 1


def test_confirmed_jersey_numbers_constrain_complete_assignment(tmp_path):
    paths = []
    for index, (scores, confirmed) in enumerate((([0.90, 0.80], 2), ([0.70, 0.60], 1))):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "same-config",
            "identities": 2,
            "jersey_number_evidence": {"confirmed_number": confirmed},
            "ranked_identities": [
                {"identity": identity, "similarity": similarity, "number": number}
                for identity, similarity, number in zip(("Alex", "Blair"), scores, (1, 2))
            ],
        }), encoding="utf-8")
        paths.append(path)
    result = assign_complete_tracklets(paths, "none")
    assert [row["identity"] for row in result["assignments"]] == ["Blair", "Alex"]
    assert result["number_constraints_applied"] == 2
    assert all(row["number_constraint_satisfied"] for row in result["assignments"])


def test_conflicting_confirmed_jersey_numbers_are_rejected(tmp_path):
    paths = []
    for index in range(2):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "same-config",
            "identities": 2,
            "jersey_number_evidence": {"confirmed_number": 1},
            "ranked_identities": [
                {"identity": "Alex", "similarity": 0.9, "number": 1},
                {"identity": "Blair", "similarity": 0.8, "number": 2},
            ],
        }), encoding="utf-8")
        paths.append(path)
    with pytest.raises(ValueError, match="conflict"):
        assign_complete_tracklets(paths, "none")


@pytest.mark.parametrize("method", ["sinkhorn40x10", "sinkhorn40x20"])
def test_complete_tracklets_accept_sinkhorn(tmp_path, method):
    paths = []
    for index, scores in enumerate(([0.90, 0.80], [0.85, 0.10])):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "same-config",
            "identities": 2,
            "ranked_identities": [
                {"identity": identity, "similarity": similarity}
                for identity, similarity in zip(("Alex", "Blair"), scores)
            ],
        }), encoding="utf-8")
        paths.append(path)
    result = assign_complete_tracklets(paths, method)
    assert result["score_normalization"] == method
    assert [row["normalized_independent_identity"] for row in result["assignments"]] == [
        "Blair", "Alex"]


def test_complete_tracklets_require_full_common_roster(tmp_path):
    path = tmp_path / "partial.json"
    path.write_text(json.dumps({
        "checkpoint": "/checkpoint.pt",
        "scoring_fingerprint": "same-config",
        "identities": 2,
        "ranked_identities": [{"identity": "Alex", "similarity": 0.9}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="every roster identity"):
        assign_complete_tracklets([path])


def test_complete_tracklets_reject_mixed_scoring_configs(tmp_path):
    paths = []
    for index, fingerprint in enumerate(("config-a", "config-b")):
        path = tmp_path / f"track_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": fingerprint,
            "identities": 2,
            "ranked_identities": [
                {"identity": "Alex", "similarity": 0.9},
                {"identity": "Blair", "similarity": 0.8},
            ],
        }), encoding="utf-8")
        paths.append(path)
    with pytest.raises(ValueError, match="same roster and scoring"):
        assign_complete_tracklets(paths)


def test_batch_normalization_allows_repeated_observations(tmp_path):
    paths = []
    rows = [[0.90, 0.80], [0.85, 0.10], [0.88, 0.70]]
    for index, scores in enumerate(rows):
        path = tmp_path / f"crop_{index}.json"
        path.write_text(json.dumps({
            "checkpoint": "/checkpoint.pt",
            "scoring_fingerprint": "same-config",
            "identities": 2,
            "ranked_identities": [
                {"identity": identity, "similarity": similarity}
                for identity, similarity in zip(("Alex", "Blair"), scores)
            ],
        }), encoding="utf-8")
        paths.append(path)
    result = normalize_ranking_batch(paths, 2)
    assert len(result["observations"]) == 3
    assert all(len(row["normalized_ranking"]) == 2 for row in result["observations"])
