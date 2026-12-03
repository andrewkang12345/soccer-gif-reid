"""Adapter for the external uncertainty-aware SoccerNet jersey model."""

import sys
from collections import Counter
from pathlib import Path

import cv2
import torch


MULTIVIEW_CROPS = ((1 / 6, 2 / 3), (0.0, 0.5), (0.1, 0.55))


def checkpoint_architecture(state):
    """Identify the two public uncertainty-JNR checkpoints from tensor shapes."""
    patch_weight = state.get("backbone.patch_embed.proj.weight")
    head_weight = state.get("backbone.head.weight")
    if patch_weight is None or head_weight is None:
        raise ValueError("Unsupported uncertainty-JNR checkpoint structure")
    signature = (tuple(patch_weight.shape), tuple(head_weight.shape))
    architectures = {
        ((384, 3, 16, 16), (21843, 384)):
            ("vit_small_patch16_224", 21843),
        ((768, 3, 8, 8), (1000, 768)):
            ("vit_base_patch8_224.augreg2_in21k_ft_in1k", 1000),
    }
    if signature not in architectures:
        raise ValueError(
            "Unsupported uncertainty-JNR backbone signature: "
            f"patch={signature[0]}, head={signature[1]}")
    return architectures[signature]


def preprocess_crop(crop, start_fraction=1 / 6, end_fraction=2 / 3):
    if not 0 <= start_fraction < end_fraction <= 1:
        raise ValueError("JNR crop fractions must satisfy 0 <= start < end <= 1")
    height = crop.shape[0]
    if height < 1:
        raise ValueError("JNR crop must have positive height")
    start = min(height - 1, round(start_fraction * height))
    end = min(height, max(start + 1, round(end_fraction * height)))
    torso = crop[start:end]
    resized = cv2.resize(cv2.cvtColor(torso, cv2.COLOR_BGR2RGB), (224, 224),
                         interpolation=cv2.INTER_CUBIC)
    return torch.from_numpy(resized.transpose(2, 0, 1).copy()).float() / 127.5 - 1.0


def accept_prediction(prediction, allowed, min_score, max_uncertainty):
    if (prediction["number"] in allowed and prediction["score"] >= min_score and
            prediction["uncertainty"] <= max_uncertainty):
        return prediction["number"]
    return None


def select_prediction_view(predictions):
    """Keep one crop view per source frame so correlated views do not add votes."""
    if not predictions:
        raise ValueError("Need at least one JNR crop-view prediction")
    return max(predictions, key=lambda row: (row["score"], -row["uncertainty"]))


def confirm_predictions(predictions, allowed, min_score=0.5, max_uncertainty=0.5,
                        min_votes=2, single_vote_min_score=None,
                        single_vote_max_uncertainty=None):
    """Confirm a tracklet number only after repeated accepted JNR reads."""
    if min_votes < 1:
        raise ValueError("JNR minimum votes must be positive")
    accepted = [value for prediction in predictions
                if (value := accept_prediction(
                    prediction, allowed, min_score, max_uncertainty)) is not None]
    votes = Counter(accepted)
    if not votes:
        confirmed = None
    else:
        number, count = votes.most_common(1)[0]
        runner_up = max((value for key, value in votes.items() if key != number), default=0)
        confirmed = number if count >= min_votes and count > runner_up else None
    used_single_vote = False
    single_vote_candidate = None
    if (confirmed is None and single_vote_min_score is not None and
            single_vote_max_uncertainty is not None):
        strict = [value for prediction in predictions
                  if (value := accept_prediction(
                      prediction, allowed, single_vote_min_score,
                      single_vote_max_uncertainty)) is not None]
        strict_votes = Counter(strict)
        if strict_votes:
            number, count = strict_votes.most_common(1)[0]
            runner_up = max((value for key, value in strict_votes.items()
                             if key != number), default=0)
            if count > runner_up:
                confirmed = number
                used_single_vote = True
                winning = [prediction for prediction in predictions
                           if prediction["number"] == number and
                           prediction["score"] >= single_vote_min_score and
                           prediction["uncertainty"] <= single_vote_max_uncertainty]
                best = max(winning, key=lambda prediction: (
                    prediction["score"], -prediction["uncertainty"]))
                single_vote_candidate = {
                    "number": number, "score": best["score"],
                    "uncertainty": best["uncertainty"],
                }
    result = {
        "confirmed_number": confirmed,
        "used_single_vote": used_single_vote,
        "single_vote_candidate": single_vote_candidate,
        "accepted_frames": len(accepted),
        "accepted_votes": {str(number): count for number, count in sorted(votes.items())},
        "frames": len(predictions),
    }
    distributions = [prediction.get("number_probabilities") for prediction in predictions]
    if any(distribution is not None for distribution in distributions):
        if not all(distribution is not None for distribution in distributions):
            raise ValueError("JNR predictions must consistently include number probabilities")
        sizes = {len(distribution) for distribution in distributions}
        if len(sizes) != 1 or not sizes or next(iter(sizes)) < 1:
            raise ValueError("JNR number-probability vectors must share one positive size")
        classes = next(iter(sizes))
        if any(number < 0 or number >= classes for number in allowed):
            raise ValueError("Allowed jersey number is outside the JNR probability vector")
        baseline = 1 / classes
        result["soft_number_evidence"] = {
            str(number): float(sum(
                (1 - prediction["uncertainty"]) *
                (prediction["number_probabilities"][number] - baseline)
                for prediction in predictions))
            for number in sorted(allowed)
        }
    return result


class JerseyModelReader:
    def __init__(self, checkpoint, source, allowed, device="cpu", min_score=0.5,
                 max_uncertainty=0.5, batch_size=16,
                 crop_start=1 / 6, crop_end=2 / 3, crop_views=None,
                 adaptive_view_min_score=None, adaptive_view_max_uncertainty=None):
        if not 0 <= crop_start < crop_end <= 1:
            raise ValueError("JNR crop fractions must satisfy 0 <= start < end <= 1")
        crop_views = tuple(crop_views or ((crop_start, crop_end),))
        if any(not 0 <= start < end <= 1 for start, end in crop_views):
            raise ValueError("JNR crop fractions must satisfy 0 <= start < end <= 1")
        if ((adaptive_view_min_score is None) !=
                (adaptive_view_max_uncertainty is None)):
            raise ValueError("Set both adaptive-view gates or neither")
        if adaptive_view_min_score is not None:
            if len(crop_views) < 2:
                raise ValueError("Adaptive JNR needs at least two crop views")
            if (not 0 <= adaptive_view_min_score <= 1 or
                    not 0 <= adaptive_view_max_uncertainty <= 1):
                raise ValueError("Adaptive-view gates must be in [0, 1]")
        source_path = Path(source).resolve() / "src"
        if not (source_path / "uncertainty_jnr/model.py").is_file():
            raise FileNotFoundError("Clone the official uncertainty-jnr source into --jnr-source")
        sys.path.insert(0, str(source_path))
        try:
            from uncertainty_jnr.model import TimmOCRModel
        finally:
            sys.path.remove(str(source_path))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = payload["model_state_dict"]
        model_name, num_classes = checkpoint_architecture(state)
        self.model = TimmOCRModel(
            model_name=model_name, pretrained=False,
            classifier_type="tied_digit_aware", embedding_type="multiplicative",
            per_digit_bias=False, uncertainty_head="dirichlet", num_classes=num_classes)
        self.model.load_state_dict(state, strict=True)
        self.model.to(device).eval()
        self.model_name = model_name
        self.device = device
        self.allowed = set(allowed)
        self.min_score = min_score
        self.max_uncertainty = max_uncertainty
        self.batch_size = batch_size
        self.crop_start = crop_start
        self.crop_end = crop_end
        self.crop_views = crop_views
        self.adaptive_view_min_score = adaptive_view_min_score
        self.adaptive_view_max_uncertainty = adaptive_view_max_uncertainty
        self.last_view_evaluations = 0
        self.last_view_evaluations_by_crop = []
        self.last_crops_processed = 0

    @torch.inference_mode()
    def _predict_views(self, crops, views):
        predictions = []
        source_batch_size = max(1, self.batch_size // len(views))
        for start in range(0, len(crops), source_batch_size):
            source_crops = crops[start:start + source_batch_size]
            batch = torch.stack([
                preprocess_crop(crop, crop_start, crop_end)
                for crop in source_crops for crop_start, crop_end in views])
            output = self.model(batch.to(self.device))
            scores, numbers = output.number_probs.max(dim=1)
            scores = scores.float().cpu()
            numbers = numbers.cpu()
            uncertainty = output.uncertainty.reshape(-1).float().cpu()
            probabilities = output.number_probs.float().cpu()
            view_predictions = [{"number": int(number), "score": float(score),
                                 "uncertainty": float(unsure),
                                 "number_probabilities": probability.tolist()}
                                for number, score, unsure, probability in zip(
                                    numbers, scores, uncertainty, probabilities)]
            predictions.extend(select_prediction_view(
                view_predictions[index:index + len(views)])
                for index in range(0, len(view_predictions), len(views)))
        return predictions

    def predict_crops(self, crops):
        if self.adaptive_view_min_score is None:
            self.last_view_evaluations = len(crops) * len(self.crop_views)
            self.last_view_evaluations_by_crop = [len(self.crop_views)] * len(crops)
            self.last_crops_processed = len(crops)
            return self._predict_views(crops, self.crop_views)
        predictions = self._predict_views(crops, self.crop_views[:1])
        uncertain = [index for index, prediction in enumerate(predictions)
                     if (prediction["score"] < self.adaptive_view_min_score or
                         prediction["uncertainty"] > self.adaptive_view_max_uncertainty)]
        if uncertain:
            alternatives = self._predict_views(
                [crops[index] for index in uncertain], self.crop_views[1:])
            for index, alternative in zip(uncertain, alternatives):
                predictions[index] = select_prediction_view(
                    (predictions[index], alternative))
        self.last_view_evaluations = (
            len(crops) + len(uncertain) * (len(self.crop_views) - 1))
        uncertain_set = set(uncertain)
        self.last_view_evaluations_by_crop = [
            1 + (len(self.crop_views) - 1) * (index in uncertain_set)
            for index in range(len(crops))]
        self.last_crops_processed = len(crops)
        return predictions

    def predict_tracklet(self, crops, stop_votes=2, check_every=4):
        """Read small frame batches and stop after a repeated unambiguous number."""
        if stop_votes < 1 or check_every < 1:
            raise ValueError("JNR early-stop votes and check batch must be positive")
        predictions = []
        view_evaluations = 0
        view_evaluations_by_crop = []
        for start in range(0, len(crops), check_every):
            values = self.predict_crops(crops[start:start + check_every])
            predictions.extend(values)
            view_evaluations += self.last_view_evaluations
            view_evaluations_by_crop.extend(self.last_view_evaluations_by_crop)
            evidence = confirm_predictions(
                predictions, self.allowed, self.min_score, self.max_uncertainty,
                min_votes=stop_votes)
            if evidence["confirmed_number"] is not None:
                break
        self.last_view_evaluations = view_evaluations
        self.last_view_evaluations_by_crop = view_evaluations_by_crop
        self.last_crops_processed = len(predictions)
        return predictions

    def read_crops(self, crops):
        return [accept_prediction(prediction, self.allowed, self.min_score,
                                  self.max_uncertainty)
                for prediction in self.predict_crops(crops)]

    def __call__(self, crop):
        return self.read_crops([crop])[0]
