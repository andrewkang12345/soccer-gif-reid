import numpy as np

from experiments.soccernet_full_v2.jersey_model import accept_prediction, preprocess_crop


def test_jersey_model_preprocesses_upper_body():
    image = np.zeros((120, 60, 3), dtype=np.uint8)
    image[:20] = (255, 255, 255)
    image[20:80] = (0, 0, 255)
    tensor = preprocess_crop(image)
    assert tensor.shape == (3, 224, 224)
    assert np.isclose(float(tensor[0].mean()), 1.0)
    assert np.isclose(float(tensor[1].mean()), -1.0)


def test_jersey_model_abstains_on_uncertain_or_off_roster_prediction():
    prediction = {"number": 20, "score": 0.99, "uncertainty": 0.01}
    assert accept_prediction(prediction, {20}, 0.5, 0.5) == 20
    assert accept_prediction(prediction, {15}, 0.5, 0.5) is None
    assert accept_prediction({**prediction, "uncertainty": 0.8}, {20}, 0.5, 0.5) is None
    assert accept_prediction({**prediction, "score": 0.2}, {20}, 0.5, 0.5) is None
