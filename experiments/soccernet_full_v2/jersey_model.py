"""Adapter for the external uncertainty-aware SoccerNet jersey model."""

import sys
from pathlib import Path

import cv2
import torch


def preprocess_crop(crop):
    height = crop.shape[0]
    torso = crop[height // 6:height - height // 3]
    resized = cv2.resize(cv2.cvtColor(torso, cv2.COLOR_BGR2RGB), (224, 224),
                         interpolation=cv2.INTER_CUBIC)
    return torch.from_numpy(resized.transpose(2, 0, 1).copy()).float() / 127.5 - 1.0


def accept_prediction(prediction, allowed, min_score, max_uncertainty):
    if (prediction["number"] in allowed and prediction["score"] >= min_score and
            prediction["uncertainty"] <= max_uncertainty):
        return prediction["number"]
    return None


class JerseyModelReader:
    def __init__(self, checkpoint, source, allowed, device="cpu", min_score=0.5,
                 max_uncertainty=0.5, batch_size=16):
        source_path = Path(source).resolve() / "src"
        if not (source_path / "uncertainty_jnr/model.py").is_file():
            raise FileNotFoundError("Clone the official uncertainty-jnr source into --jnr-source")
        sys.path.insert(0, str(source_path))
        try:
            from uncertainty_jnr.model import TimmOCRModel
        finally:
            sys.path.remove(str(source_path))
        self.model = TimmOCRModel(
            model_name="vit_small_patch16_224", pretrained=False,
            classifier_type="tied_digit_aware", embedding_type="multiplicative",
            per_digit_bias=False, uncertainty_head="dirichlet", num_classes=21843)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.to(device).eval()
        self.device = device
        self.allowed = set(allowed)
        self.min_score = min_score
        self.max_uncertainty = max_uncertainty
        self.batch_size = batch_size

    @torch.inference_mode()
    def predict_crops(self, crops):
        predictions = []
        for start in range(0, len(crops), self.batch_size):
            batch = torch.stack([preprocess_crop(crop) for crop in crops[start:start + self.batch_size]])
            output = self.model(batch.to(self.device))
            scores, numbers = output.number_probs.max(dim=1)
            uncertainty = output.uncertainty.reshape(-1)
            predictions.extend({"number": int(number), "score": float(score),
                                "uncertainty": float(unsure)}
                               for number, score, unsure in zip(numbers, scores, uncertainty))
        return predictions

    def read_crops(self, crops):
        return [accept_prediction(prediction, self.allowed, self.min_score,
                                  self.max_uncertainty)
                for prediction in self.predict_crops(crops)]

    def __call__(self, crop):
        return self.read_crops([crop])[0]
