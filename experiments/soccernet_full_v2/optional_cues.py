"""Optional roster-number and team cues for the video demo."""

import argparse
import json
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import digest_file


ROOT = Path(__file__).resolve().parents[2]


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


def number_prototypes(matcher, payload, roster_numbers, photo_weight):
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


def observe_kit(state, crop, kits):
    scores = shirt_color_scores(crop, kits)
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if len(ranked) < 2 or ranked[0][1] < 0.15 or ranked[0][1] < 1.5 * ranked[1][1]:
        return
    team, evidence = ranked[0]
    state.team_scores[team] = state.team_scores.get(team, 0.0) + evidence
    state.team_observations += 1
    if state.team_observations >= 2:
        totals = sorted(state.team_scores.items(), key=lambda item: item[1], reverse=True)
        runner_up = totals[1][1] if len(totals) > 1 else 0.0
        if totals[0][1] >= 1.5 * runner_up:
            state.team = totals[0][0]


class OptionalCues:
    def __init__(self, args, identities, number_reader=None):
        self.identities = identities
        self.auto_team = getattr(args, "auto_team", False)
        self.read_numbers = getattr(args, "ocr_numbers", False)
        self.read_surnames = getattr(args, "ocr_surnames", False)
        self.min_ocr_votes = getattr(args, "min_ocr_votes", 2)
        self.require_ocr_number = getattr(args, "require_ocr_number", False)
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
                    from .jersey_model import JerseyModelReader

                    number_reader = JerseyModelReader(
                        args.jnr_checkpoint, args.jnr_source, self.roster_numbers.values(), args.device,
                        args.jnr_min_score, args.jnr_max_uncertainty)
                else:
                    from .jersey_ocr import JerseyNumberReader

                    number_reader = JerseyNumberReader(self.roster_numbers.values())
        self.number_reader = number_reader
        self.surname_reader = None
        if self.read_surnames:
            from .surname_ocr import JerseySurnameReader

            self.surname_reader = JerseySurnameReader(identities)
        self.ocr_reads = 0
        self.ocr_confirmed = set()
        self.surname_confirmed = set()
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

    def observe_crops(self, states, sampled_ids, crops, shot_index):
        if self.read_numbers:
            readings = (self.number_reader.read_crops(crops)
                        if hasattr(self.number_reader, "read_crops") else
                        [self.number_reader(crop) for crop in crops])
            for track_id, reading in zip(sampled_ids, readings):
                state = states[track_id]
                self.ocr_reads += int(reading is not None)
                observe_number(state, reading, self.min_ocr_votes)
                if state.number is not None:
                    self.ocr_confirmed.add((shot_index, track_id))
        if self.team_colors is not None:
            from .team_color import shirt_descriptor

            for track_id, crop in zip(sampled_ids, crops):
                descriptor = shirt_descriptor(crop)
                self.team_colors.observe(track_id, states[track_id].number, descriptor)
                observe_team(states[track_id], self.team_colors.predict(descriptor))

    def observe_surnames(self, states, sampled_ids, crops, shot_index):
        for track_id, crop in zip(sampled_ids, crops):
            reading = self.surname_reader(crop)
            if reading is None:
                continue
            state = states[track_id]
            if (state.number is not None and self.roster_numbers and
                    self.roster_numbers[reading] != state.number):
                continue
            if state.team is not None and self.teams and self.teams[reading] != state.team:
                continue
            if state.surname_name is not None and state.surname_name != reading:
                state.surname_votes[reading] += 1
                if state.surname_votes[reading] < 2:
                    continue
                state.revoke_name()
                state.surname_votes[reading] = 2
            else:
                state.surname_votes[reading] += 1
            votes = state.surname_votes
            runner_up = max((count for name, count in votes.items() if name != reading), default=0)
            if votes[reading] >= 2 and votes[reading] > runner_up:
                if state.name != reading:
                    state.revoke_name()
                    state.name = reading
                state.surname_votes.clear()
                state.surname_votes[reading] = 2
                state.surname_name = reading
                self.surname_confirmed.add((shot_index, track_id))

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
    parser.add_argument("--ocr-surnames", action="store_true",
                        help="Read repeated, unique roster surnames on large wide player crops")
    parser.add_argument("--number-reader", choices=("rapidocr", "jnr"), default="rapidocr")
    parser.add_argument("--jnr-source", type=Path, default=ROOT / "weights/uncertainty_jnr_source")
    parser.add_argument("--jnr-checkpoint", type=Path, default=ROOT / "weights/uncertainty_jnr_small.pt")
    parser.add_argument("--jnr-min-score", type=float, default=0.5)
    parser.add_argument("--jnr-max-uncertainty", type=float, default=0.5)
    parser.add_argument("--require-ocr-number", action="store_true",
                        help="Leave a track Unknown until its shirt number is confirmed")
    parser.add_argument("--min-ocr-votes", type=int, default=2)
    parser.add_argument("--photo-weight", type=float, default=1.0)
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
    if args.ocr_numbers and (args.roster_numbers is None or not args.roster_numbers.is_file()):
        parser.error("OCR requires an existing --roster-numbers JSON file")
    if args.require_ocr_number and not args.ocr_numbers:
        parser.error("--require-ocr-number requires --ocr-numbers")
    if args.ocr_numbers and args.number_reader == "jnr" and not args.jnr_checkpoint.is_file():
        parser.error(f"Missing JNR checkpoint: {args.jnr_checkpoint}")
    if args.ocr_numbers and args.number_reader == "jnr" and not args.jnr_source.is_dir():
        parser.error(f"Missing JNR source: {args.jnr_source}")
    if not 0 <= args.jnr_min_score <= 1 or not 0 <= args.jnr_max_uncertainty <= 1:
        parser.error("JNR score and uncertainty gates must be in [0, 1]")
    if args.min_ocr_votes < 1:
        parser.error("--min-ocr-votes must be positive")
