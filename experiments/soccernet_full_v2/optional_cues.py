"""Optional roster-number and team cues for the video demo."""

import argparse
import json
import math
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import digest_file


ROOT = Path(__file__).resolve().parents[2]
STRONG_KIT_SCORE = 0.4


def fuse_number_prototypes(photos, identities, numbers, number_features, photo_weight):
    from .numbers import label

    if not isinstance(numbers, dict):
        raise ValueError("Roster numbers must map player names to shirt numbers")
    missing = sorted(set(identities) - set(numbers))
    if missing:
        raise ValueError(f"Missing roster numbers for: {missing}")
    labels = [label(numbers[name]) for name in identities]
    if any(number < 0 for number in labels):
        raise ValueError("Roster numbers must be integers from 0 through 99")
    return F.normalize(photo_weight * photos +
                       (1 - photo_weight) * number_features[labels], dim=-1)


def number_prototype_parts(matcher, payload, roster_numbers):
    from .numbers import CACHE, load

    if matcher.model.number_adapter is None:
        raise ValueError("Checkpoint has no trained number adapter")
    if not CACHE.is_file():
        raise FileNotFoundError(f"Missing trained number anchors: {CACHE}")
    expected_hash = payload.get("config", {}).get("number_anchors_sha256")
    if expected_hash and digest_file(CACHE) != expected_hash:
        raise ValueError("Number anchors differ from training")
    with torch.inference_mode():
        adapted = matcher.model.number_adapter(load(matcher.device)).float().cpu()
    numbers = json.loads(Path(roster_numbers).read_text(encoding="utf-8"))
    # Validate once here so callers can safely use the labels for both prototype
    # fusion and confidence-weighted track aggregation.
    from .numbers import label

    if not isinstance(numbers, dict):
        raise ValueError("Roster numbers must map player names to shirt numbers")
    missing = sorted(set(matcher.identities) - set(numbers))
    if missing:
        raise ValueError(f"Missing roster numbers for: {missing}")
    labels = [label(numbers[name]) for name in matcher.identities]
    if any(number < 0 for number in labels):
        raise ValueError("Roster numbers must be integers from 0 through 99")
    return numbers, adapted, labels


def number_prototypes(matcher, payload, roster_numbers, photo_weight):
    numbers, adapted, labels = number_prototype_parts(matcher, payload, roster_numbers)
    # The margin is measured over unique shirt numbers. Duplicate numbers across
    # teams must not manufacture a zero top-two margin.
    matcher.roster_number_anchors = adapted[sorted(set(labels))]
    return fuse_number_prototypes(matcher.photo_prototypes, matcher.identities,
                                  numbers, adapted, photo_weight)


def load_lineup(path, identities, use_colors=True):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    kits = {}
    teams = {}
    for team, entry in data.items():
        if not isinstance(entry, dict):
            continue
        if use_colors:
            color = entry.get("kit_color")
            if color not in {"red", "sky_blue"}:
                raise ValueError(f"Unsupported or missing kit color for {team}")
            kits[team] = color
        for role in ("starters", "used_substitutes", "unused_substitutes"):
            for name in entry.get(role, []):
                if name in teams:
                    raise ValueError(f"Player listed on multiple teams: {name}")
                teams[name] = team
    missing = sorted(set(identities) - set(teams))
    if missing:
        raise ValueError(f"Players missing from lineup: {missing}")
    if len(set(kits.values())) != len(kits):
        raise ValueError("Team kit colors must differ")
    return kits, teams


def shirt_color_scores(crop, kits):
    height, width = crop.shape[:2]
    shirt = crop[int(height * 0.2):int(height * 0.65),
                 int(width * 0.2):int(width * 0.8)]
    if shirt.size == 0:
        return {team: 0.0 for team in kits}
    hsv = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    colored = (saturation > 55) & (value > 55)
    masks = {
        "red": ((hue < 12) | (hue > 170)) & colored,
        "sky_blue": (hue >= 85) & (hue <= 115) & (saturation > 45) & (value > 65),
    }
    return {team: float(masks[color].mean()) for team, color in kits.items()}


def revoke_conflicting_name(state, roster_numbers, teams):
    if state.name is None:
        return False
    if ((state.number is not None and roster_numbers and
         roster_numbers[state.name] != state.number) or
            (state.team is not None and teams and teams[state.name] != state.team)):
        state.revoke_name()
        return True
    return False


def observe_team(state, team):
    if team is None:
        return
    state.team_scores[team] = state.team_scores.get(team, 0.0) + 1.0
    state.team_observations += 1
    if state.team_observations >= 2:
        ranked = sorted(state.team_scores.items(), key=lambda item: item[1], reverse=True)
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        state.team = ranked[0][0] if ranked[0][1] >= 2 * runner_up else None


def observe_number(state, reading, min_votes):
    if reading is None:
        return
    from .jersey_ocr import confirmed_number

    state.number_votes[reading] += 1
    state.number = confirmed_number(state.number_votes, min_votes)


def observe_soft_number(state, prediction, allowed, min_margin, min_observations=2):
    """Confirm a number from repeated uncertainty-weighted JNR distributions."""
    probabilities = prediction.get("number_probabilities")
    if probabilities is None or not probabilities:
        raise ValueError("Soft JNR confirmation needs number probabilities")
    if any(number < 0 or number >= len(probabilities) for number in allowed):
        raise ValueError("Roster number is outside the JNR probability vector")
    baseline = 1 / len(probabilities)
    weight = 1 - float(prediction["uncertainty"])
    for number in allowed:
        state.number_soft_evidence[number] += weight * (probabilities[number] - baseline)
    state.number_soft_observations += 1
    if state.number is not None or state.number_soft_observations < min_observations:
        return
    ranked = state.number_soft_evidence.most_common(2)
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    if ranked and ranked[0][1] - runner_up >= min_margin:
        state.number = ranked[0][0]


def observe_kit(state, crop, kits):
    scores = shirt_color_scores(crop, kits)
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if len(ranked) < 2 or ranked[0][1] < 0.15 or ranked[0][1] < 1.5 * ranked[1][1]:
        return
    team, evidence = ranked[0]
    state.team_scores[team] = state.team_scores.get(team, 0.0) + evidence
    state.team_observations += 1
    if state.team_observations == 1 and evidence >= STRONG_KIT_SCORE:
        state.team = team
    elif state.team_observations >= 2:
        totals = sorted(state.team_scores.items(), key=lambda item: item[1], reverse=True)
        runner_up = totals[1][1] if len(totals) > 1 else 0.0
        if totals[0][1] >= 1.5 * runner_up:
            state.team = totals[0][0]


def detect_team_switch(state, crop, kits, min_score=0.15, min_ratio=1.5,
                       min_observations=2):
    """Return a switch event after repeated strong evidence for an opposing kit."""
    if state.team is None:
        return None
    scores = shirt_color_scores(crop, kits)
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if len(ranked) < 2:
        return None
    team, score = ranked[0]
    runner_up = ranked[1][1]
    ratio = score / max(runner_up, 1e-9)
    if score < min_score or ratio < min_ratio:
        return None
    if team == state.team:
        state.team_switch_candidate = None
        state.team_switch_observations = 0
        return None
    if state.team_switch_candidate == team:
        state.team_switch_observations += 1
    else:
        state.team_switch_candidate = team
        state.team_switch_observations = 1
    if state.team_switch_observations < min_observations:
        return None
    return {
        "previous_team": state.team,
        "new_team": team,
        "score": float(score),
        "runner_up_score": float(runner_up),
        "score_ratio": float(ratio),
        "observations": state.team_switch_observations,
    }


class OptionalCues:
    def __init__(self, args, identities, number_reader=None):
        self.identities = identities
        self.auto_team = getattr(args, "auto_team", False)
        self.read_numbers = getattr(args, "ocr_numbers", False)
        self.min_ocr_votes = getattr(args, "min_ocr_votes", 2)
        self.require_ocr_number = getattr(args, "require_ocr_number", False)
        self.stop_number_reader_after_confirmation = getattr(
            args, "stop_number_reader_after_confirmation", False)
        self.soft_confirm_margin = getattr(args, "jnr_soft_confirm_margin", None)
        self.kits, self.teams = (load_lineup(args.lineup, identities, use_colors=not self.auto_team)
                                  if getattr(args, "lineup", None) else ({}, {}))
        self.team_indices = {
            team: [index for index, name in enumerate(identities) if self.teams.get(name) == team]
            for team in set(self.teams.values())
        }
        self.roster_numbers = {}
        if self.read_numbers:
            from .numbers import label

            numbers = json.loads(Path(args.roster_numbers).read_text(encoding="utf-8"))
            missing = sorted(set(identities) - set(numbers))
            if missing:
                raise ValueError(f"Missing roster numbers for: {missing}")
            self.roster_numbers = {name: label(numbers[name]) for name in identities}
            if any(number < 0 for number in self.roster_numbers.values()):
                raise ValueError("OCR roster numbers must be integers from 0 through 99")
            if number_reader is None:
                if getattr(args, "number_reader", "rapidocr") == "jnr":
                    from .jersey_model import MULTIVIEW_CROPS, JerseyModelReader

                    number_reader = JerseyModelReader(
                        args.jnr_checkpoint, args.jnr_source, self.roster_numbers.values(), args.device,
                        args.jnr_min_score, args.jnr_max_uncertainty,
                        crop_views=(MULTIVIEW_CROPS
                                    if getattr(args, "jnr_multiview", False) else None))
                else:
                    from .jersey_ocr import JerseyNumberReader

                    number_reader = JerseyNumberReader(self.roster_numbers.values())
        self.number_reader = number_reader
        self.ocr_reads = 0
        self.ocr_confirmed = set()
        self.number_reader_crops = 0
        self.number_reader_skipped_crops = 0
        self.evidence_revocations = 0
        self.reset()

    def reset(self):
        self.team_colors = None
        if self.auto_team:
            from .team_color import AutoTeamColors

            self.team_colors = AutoTeamColors(self.teams, self.roster_numbers)

    def forget(self, track_id):
        if self.team_colors is not None:
            self.team_colors.forget(track_id)

    def observe_kit(self, state, crop):
        if self.kits and not self.auto_team:
            observe_kit(state, crop, self.kits)

    def detect_team_switch(self, state, crop, min_score=0.15, min_ratio=1.5,
                           min_observations=2):
        if not self.kits or self.auto_team:
            return None
        return detect_team_switch(
            state, crop, self.kits, min_score, min_ratio, min_observations)

    def observe_crops(self, states, sampled_ids, crops, shot_index):
        if self.read_numbers:
            active = [(track_id, crop) for track_id, crop in zip(sampled_ids, crops)
                      if not (self.stop_number_reader_after_confirmation and
                              states[track_id].number is not None)]
            self.number_reader_skipped_crops += len(crops) - len(active)
            self.number_reader_crops += len(active)
            active_ids = [row[0] for row in active]
            active_crops = [row[1] for row in active]
            predictions = (self.number_reader.predict_crops(active_crops)
                           if self.soft_confirm_margin is not None and active_crops else
                           [] if self.soft_confirm_margin is not None else None)
            if predictions is not None:
                from .jersey_model import accept_prediction

                readings = [accept_prediction(
                    prediction, self.number_reader.allowed,
                    self.number_reader.min_score, self.number_reader.max_uncertainty)
                    for prediction in predictions]
            else:
                readings = (self.number_reader.read_crops(active_crops)
                            if active_crops and hasattr(self.number_reader, "read_crops") else
                            [self.number_reader(crop) for crop in active_crops])
            for index, (track_id, reading) in enumerate(zip(active_ids, readings)):
                state = states[track_id]
                self.ocr_reads += int(reading is not None)
                observe_number(state, reading, self.min_ocr_votes)
                if predictions is not None:
                    observe_soft_number(
                        state, predictions[index], self.number_reader.allowed,
                        self.soft_confirm_margin)
                if state.number is not None:
                    self.ocr_confirmed.add((shot_index, track_id))
        if self.team_colors is not None:
            from .team_color import shirt_descriptor

            for track_id, crop in zip(sampled_ids, crops):
                descriptor = shirt_descriptor(crop)
                self.team_colors.observe(track_id, states[track_id].number, descriptor)
                observe_team(states[track_id], self.team_colors.predict(descriptor))

    def candidates(self, state, matcher):
        if revoke_conflicting_name(state, self.roster_numbers, self.teams):
            self.evidence_revocations += 1
        candidates = self.team_indices.get(state.team, []) if (self.kits or self.auto_team) else None
        if self.read_numbers and state.number is not None:
            matching = [index for index, name in enumerate(self.identities)
                        if self.roster_numbers[name] == state.number]
            candidates = [index for index in matching if index in candidates] if candidates is not None else matching
        elif self.require_ocr_number:
            candidates = []
        prototypes = (getattr(matcher, "photo_prototypes", matcher.prototypes)
                      if self.auto_team and state.number is None else matcher.prototypes)
        return candidates, prototypes


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--roster-numbers", type=Path)
    parser.add_argument("--ocr-numbers", action="store_true",
                        help="Read visible shirt digits before ranking names")
    parser.add_argument("--number-reader", choices=("rapidocr", "jnr"), default="rapidocr")
    parser.add_argument("--jnr-source", type=Path, default=ROOT / "weights/uncertainty_jnr_source")
    parser.add_argument("--jnr-checkpoint", type=Path, default=ROOT / "weights/uncertainty_jnr_small.pt")
    parser.add_argument("--jnr-min-score", type=float, default=0.5)
    parser.add_argument("--jnr-max-uncertainty", type=float, default=0.5)
    parser.add_argument("--jnr-multiview", action="store_true",
                        help="Read one best prediction from three validation-selected jersey crops")
    parser.add_argument("--jnr-soft-confirm-margin", type=float,
                        help="Confirm accumulated JNR distributions after two frames at this margin")
    parser.add_argument("--require-ocr-number", action="store_true",
                        help="Leave a track Unknown until its shirt number is confirmed")
    parser.add_argument("--min-ocr-votes", type=int, default=2)
    parser.add_argument("--stop-number-reader-after-confirmation", action="store_true",
                        help="Skip later OCR/JNR crops after a track number is confirmed")
    parser.add_argument("--photo-weight", type=float, default=1.0)
    parser.add_argument("--number-margin-weight-beta", type=float, default=0.0,
                        help="Weight track crops by shirt-number confidence; validation selected 10")
    parser.add_argument("--lineup", type=Path, help="Match lineup JSON with red and sky_blue kit colors")
    parser.add_argument("--auto-team", action="store_true",
                        help="Infer team colors from repeated shirt-number reads; ignore lineup kit_color")


def validate_args(parser: argparse.ArgumentParser, args):
    if args.lineup is not None and not args.lineup.is_file():
        parser.error(f"Missing lineup file: {args.lineup}")
    if args.auto_team and (args.lineup is None or not args.ocr_numbers):
        parser.error("--auto-team requires --lineup and --ocr-numbers")
    if not 0 <= args.photo_weight <= 1:
        parser.error("Photo-weight must be in [0, 1]")
    if args.photo_weight < 1 and (args.roster_numbers is None or not args.roster_numbers.is_file()):
        parser.error("Number fusion requires an existing --roster-numbers JSON file")
    if args.number_margin_weight_beta < 0:
        parser.error("--number-margin-weight-beta must be nonnegative")
    if args.number_margin_weight_beta > 0 and args.photo_weight >= 1:
        parser.error("Number-margin weighting requires number fusion (--photo-weight below 1)")
    if args.ocr_numbers and (args.roster_numbers is None or not args.roster_numbers.is_file()):
        parser.error("OCR requires an existing --roster-numbers JSON file")
    if args.require_ocr_number and not args.ocr_numbers:
        parser.error("--require-ocr-number requires --ocr-numbers")
    if args.ocr_numbers and args.number_reader == "jnr" and not args.jnr_checkpoint.is_file():
        parser.error(f"Missing JNR checkpoint: {args.jnr_checkpoint}")
    if args.ocr_numbers and args.number_reader == "jnr" and not args.jnr_source.is_dir():
        parser.error(f"Missing JNR source: {args.jnr_source}")
    if (args.jnr_soft_confirm_margin is not None and
            (not args.ocr_numbers or args.number_reader != "jnr")):
        parser.error("--jnr-soft-confirm-margin requires --ocr-numbers --number-reader jnr")
    if (args.jnr_multiview and
            (not args.ocr_numbers or args.number_reader != "jnr")):
        parser.error("--jnr-multiview requires --ocr-numbers --number-reader jnr")
    if (args.jnr_soft_confirm_margin is not None and
            (not math.isfinite(args.jnr_soft_confirm_margin) or
             args.jnr_soft_confirm_margin < 0)):
        parser.error("JNR soft-confirm margin must be finite and nonnegative")
    if not 0 <= args.jnr_min_score <= 1 or not 0 <= args.jnr_max_uncertainty <= 1:
        parser.error("JNR score and uncertainty gates must be in [0, 1]")
    if args.min_ocr_votes < 1:
        parser.error("--min-ocr-votes must be positive")
