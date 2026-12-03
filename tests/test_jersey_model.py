from types import MethodType

import numpy as np
import pytest

from experiments.soccernet_full_v2.jersey_model import (
    JerseyModelReader, accept_prediction, checkpoint_architecture,
    confirm_predictions, preprocess_crop, select_prediction_view,
)


class ShapeOnly:
    def __init__(self, shape):
        self.shape = shape


def test_jersey_model_detects_public_small_and_base_checkpoints():
    def state(patch, head):
        return {"backbone.patch_embed.proj.weight": ShapeOnly(patch),
                "backbone.head.weight": ShapeOnly(head)}

    assert checkpoint_architecture(state((384, 3, 16, 16), (21843, 384))) == (
        "vit_small_patch16_224", 21843)
    assert checkpoint_architecture(state((768, 3, 8, 8), (1000, 768))) == (
        "vit_base_patch8_224.augreg2_in21k_ft_in1k", 1000)
    with pytest.raises(ValueError, match="backbone signature"):
        checkpoint_architecture(state((192, 3, 16, 16), (1000, 192)))
    with pytest.raises(ValueError, match="checkpoint structure"):
        checkpoint_architecture({})


def test_jersey_model_preprocesses_upper_body():
    image = np.zeros((120, 60, 3), dtype=np.uint8)
    image[:20] = (255, 255, 255)
    image[20:80] = (0, 0, 255)
    tensor = preprocess_crop(image)
    assert tensor.shape == (3, 224, 224)
    assert np.isclose(float(tensor[0].mean()), 1.0)
    assert np.isclose(float(tensor[1].mean()), -1.0)


def test_jersey_model_preprocesses_custom_view_and_rejects_invalid_fraction():
    image = np.zeros((60, 20, 3), dtype=np.uint8)
    assert preprocess_crop(image, 0.1, 0.55).shape == (3, 224, 224)
    assert preprocess_crop(image[:1], 0.9, 1.0).shape == (3, 224, 224)
    with pytest.raises(ValueError, match="fractions"):
        preprocess_crop(image, 0.6, 0.5)
    with pytest.raises(ValueError, match="positive height"):
        preprocess_crop(image[:0])


def test_jersey_model_selects_one_confident_view_per_source_frame():
    selected = select_prediction_view([
        {"number": 21, "score": 0.53, "uncertainty": 0.30},
        {"number": 9, "score": 0.77, "uncertainty": 0.22},
        {"number": 29, "score": 0.77, "uncertainty": 0.40},
    ])
    assert selected["number"] == 9
    with pytest.raises(ValueError, match="at least one"):
        select_prediction_view([])


def test_jersey_model_adaptive_views_only_expand_uncertain_crops():
    reader = object.__new__(JerseyModelReader)
    reader.crop_views = ((0, .5), (.1, .6), (.2, .7))
    reader.adaptive_view_min_score = .6
    reader.adaptive_view_max_uncertainty = .4
    calls = []

    def fake_predict(self, crops, views):
        calls.append((list(crops), views))
        if len(views) == 1:
            return [
                {"number": 7, "score": .9, "uncertainty": .1},
                {"number": 8, "score": .5, "uncertainty": .2},
                {"number": 9, "score": .8, "uncertainty": .5},
            ]
        return [
            {"number": 18, "score": .8, "uncertainty": .1},
            {"number": 19, "score": .7, "uncertainty": .1},
        ]

    reader._predict_views = MethodType(fake_predict, reader)
    predictions = reader.predict_crops(["clear", "low-score", "uncertain"])
    assert [row["number"] for row in predictions] == [7, 18, 9]
    assert calls[1][0] == ["low-score", "uncertain"]
    assert reader.last_view_evaluations == 7
    assert reader.last_view_evaluations_by_crop == [1, 3, 3]


def test_jersey_model_tracklet_stops_after_repeated_number():
    reader = object.__new__(JerseyModelReader)
    reader.allowed = {7, 8}
    reader.min_score = .5
    reader.max_uncertainty = .5
    batches = []

    def fake_predict(crops):
        batches.append(list(crops))
        reader.last_view_evaluations = 3 * len(crops)
        reader.last_view_evaluations_by_crop = [3] * len(crops)
        return [{"number": 7, "score": .8, "uncertainty": .1}
                for _ in crops]

    reader.predict_crops = fake_predict
    predictions = reader.predict_tracklet(list(range(10)), stop_votes=2, check_every=2)
    assert len(predictions) == 2
    assert batches == [[0, 1]]
    assert reader.last_view_evaluations == 6
    assert reader.last_crops_processed == 2
    with pytest.raises(ValueError, match="positive"):
        reader.predict_tracklet([], stop_votes=0)


def test_jersey_model_abstains_on_uncertain_or_off_roster_prediction():
    prediction = {"number": 20, "score": 0.99, "uncertainty": 0.01}
    assert accept_prediction(prediction, {20}, 0.5, 0.5) == 20
    assert accept_prediction(prediction, {15}, 0.5, 0.5) is None
    assert accept_prediction({**prediction, "uncertainty": 0.8}, {20}, 0.5, 0.5) is None
    assert accept_prediction({**prediction, "score": 0.2}, {20}, 0.5, 0.5) is None


def test_jersey_model_requires_repeated_confident_tracklet_reads():
    predictions = [
        {"number": 20, "score": 0.9, "uncertainty": 0.1},
        {"number": 20, "score": 0.8, "uncertainty": 0.2},
        {"number": 15, "score": 0.2, "uncertainty": 0.1},
    ]
    result = confirm_predictions(predictions, {15, 20})
    assert result["confirmed_number"] == 20
    assert result["accepted_frames"] == 2
    assert result["accepted_votes"] == {"20": 2}
    assert confirm_predictions(predictions[:1], {20})["confirmed_number"] is None


def test_jersey_model_allows_only_an_ultra_confident_single_vote_when_enabled():
    ultra = [{"number": 20, "score": 0.999, "uncertainty": 0.001}]
    result = confirm_predictions(
        ultra, {20}, single_vote_min_score=0.995,
        single_vote_max_uncertainty=0.05)
    assert result["confirmed_number"] == 20
    assert result["used_single_vote"]
    ordinary = [{"number": 20, "score": 0.99, "uncertainty": 0.001}]
    result = confirm_predictions(
        ordinary, {20}, single_vote_min_score=0.995,
        single_vote_max_uncertainty=0.05)
    assert result["confirmed_number"] is None
    assert not result["used_single_vote"]


def test_jersey_model_preserves_uncertainty_weighted_soft_number_evidence():
    predictions = [
        {"number": 2, "score": .6, "uncertainty": .2,
         "number_probabilities": [.1, .2, .6, .1]},
        {"number": 1, "score": .3, "uncertainty": 1.,
         "number_probabilities": [.2, .3, .3, .2]},
    ]
    result = confirm_predictions(predictions, {1, 2})
    assert result["soft_number_evidence"]["1"] == pytest.approx(.8 * (.2 - .25))
    assert result["soft_number_evidence"]["2"] == pytest.approx(.8 * (.6 - .25))
