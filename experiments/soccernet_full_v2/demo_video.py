"""Detect and track people in a video, then name tracks from a prepared roster."""

import argparse
from collections import defaultdict
import json
import time
from collections import Counter
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from soccer_gif_reid.augment import preprocess
from soccer_gif_reid.common import digest_file, image_paths, read_rgb
from experiments.ap3d_no_quality_v2.evaluate import load_model

ROOT = Path(__file__).resolve().parents[2]


class RosterMatcher:
    def __init__(self, checkpoint, roster, device, roster_numbers=None, photo_weight=1.0):
        self.device = device
        self.model, payload = load_model(checkpoint, device)
        if payload["kind"] != "clip":
            raise ValueError("The video demo needs a CLIP projection checkpoint")

        roster = Path(roster).resolve()
        paths = image_paths(roster)
        names = []
        for path in paths:
            relative = path.relative_to(roster)
            if len(relative.parts) != 2:
                raise ValueError("Use roster/<player name>/<cropped photo> for every reference")
            names.append(relative.parts[0])
        self.identities = sorted(set(names))
        if len(self.identities) < 2:
            raise ValueError("Provide reference photos for at least two players")

        features = torch.cat([self._encode([read_rgb(path) for path in paths[start:start + 8]])
                              for start in range(0, len(paths), 8)])
        self.photo_prototypes = torch.stack([
            F.normalize(features[[index for index, name in enumerate(names) if name == identity]].mean(0), dim=0)
            for identity in self.identities
        ])
        self.prototypes = self.photo_prototypes
        self.number_anchor_hash = payload.get("config", {}).get("number_anchors_sha256")
        if photo_weight < 1:
            self.prototypes = self.number_prototypes(roster_numbers, photo_weight)

    def number_prototypes(self, roster_numbers, photo_weight):
        from .numbers import CACHE, load

        if self.model.number_adapter is None:
            raise ValueError("Checkpoint has no trained number adapter")
        if not CACHE.is_file():
            raise FileNotFoundError(f"Missing trained number anchors: {CACHE}")
        if self.number_anchor_hash and digest_file(CACHE) != self.number_anchor_hash:
            raise ValueError("Number anchors differ from training")
        with torch.inference_mode():
            adapted = self.model.number_adapter(load(self.device)).float().cpu()
        numbers = json.loads(Path(roster_numbers).read_text(encoding="utf-8"))
        return fuse_number_prototypes(
            self.photo_prototypes, self.identities, numbers, adapted, photo_weight)

    @torch.inference_mode()
    def _encode(self, images):
        features = []
        for start in range(0, len(images), 8):
            batch = torch.stack([preprocess(image) for image in images[start:start + 8]]).to(self.device)
            with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16,
                                enabled=str(self.device).startswith("cuda")):
                features.append(self.model(batch).float().cpu())
        return F.normalize(torch.cat(features), dim=-1)

    def encode_crops(self, crops):
        images = [Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)) for crop in crops]
        return self._encode(images)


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


@dataclass
class TrackState:
    feature_sum: torch.Tensor | None = None
    observations: int = 0
    last_seen: int = 0
    name: str | None = None
    team: str | None = None
    team_scores: dict[str, float] = field(default_factory=dict)
    team_observations: int = 0
    recent_votes: deque[str] = field(default_factory=lambda: deque(maxlen=5))
    number_votes: Counter = field(default_factory=Counter)
    number: int | None = None
    last_feature: torch.Tensor | None = None
    appearance_changes: int = 0

    def revoke_name(self):
        self.name = None
        self.feature_sum = None
        self.observations = 0
        self.recent_votes.clear()

    def check_appearance(self, feature, threshold=0.35):
        if self.last_feature is not None:
            similarity = float(F.cosine_similarity(feature, self.last_feature, dim=0))
            self.appearance_changes = self.appearance_changes + 1 if similarity < threshold else 0
        changed = self.appearance_changes >= 2
        if changed:
            self.feature_sum = None
            self.observations = 0
            self.name = None
            self.team = None
            self.team_scores.clear()
            self.team_observations = 0
            self.recent_votes.clear()
            self.number_votes.clear()
            self.number = None
            self.appearance_changes = 0
        if changed or self.appearance_changes == 0:
            self.last_feature = feature.clone()
        return changed

    def observe_team(self, team):
        if team is None:
            return
        self.team_scores[team] = self.team_scores.get(team, 0.0) + 1.0
        self.team_observations += 1
        if self.team_observations >= 2:
            ranked = sorted(self.team_scores.items(), key=lambda item: item[1], reverse=True)
            runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
            self.team = ranked[0][0] if ranked[0][1] >= 2 * runner_up else None

    def observe_number(self, reading, min_votes):
        if reading is None:
            return
        from .jersey_ocr import confirmed_number

        self.number_votes[reading] += 1
        self.number = confirmed_number(self.number_votes, min_votes)

    def observe_kit(self, crop, kits):
        scores = shirt_color_scores(crop, kits)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if len(ranked) < 2 or ranked[0][1] < 0.15 or ranked[0][1] < 1.5 * ranked[1][1]:
            return
        team, evidence = ranked[0]
        self.team_scores[team] = self.team_scores.get(team, 0.0) + evidence
        self.team_observations += 1
        if self.team_observations >= 2:
            totals = sorted(self.team_scores.items(), key=lambda item: item[1], reverse=True)
            runner_up = totals[1][1] if len(totals) > 1 else 0.0
            if totals[0][1] >= 1.5 * runner_up:
                self.team = totals[0][0]

    def observe(self, feature, identities, prototypes, min_observations, min_margin,
                min_similarity=None, candidate_indices=None, min_agree=1):
        if self.name is not None:
            return
        self.feature_sum = feature.clone() if self.feature_sum is None else self.feature_sum + feature
        self.observations += 1
        if candidate_indices is not None and not candidate_indices:
            return
        indices = list(range(len(identities))) if candidate_indices is None else candidate_indices
        frame_scores = prototypes[indices] @ F.normalize(feature, dim=0)
        frame_winner = indices[int(frame_scores.argmax())]
        self.recent_votes.append(identities[frame_winner])
        if self.observations < min_observations:
            return
        scores = prototypes[indices] @ F.normalize(self.feature_sum, dim=0)
        top = torch.topk(scores, min(2, len(indices)))
        margin = float(top.values[0] - top.values[1]) if len(top.values) > 1 else float("inf")
        candidate = identities[indices[int(top.indices[0])]]
        if (margin >= min_margin and
                (min_similarity is None or float(top.values[0]) >= min_similarity) and
                self.recent_votes.count(candidate) >= min_agree):
            self.name = candidate


class ShotCutDetector:
    def __init__(self, threshold=0.18, min_gap=8):
        self.threshold = threshold
        self.min_gap = min_gap
        self.previous = None
        self.last_cut = -min_gap

    def update(self, frame, frame_index):
        small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
        current = small
        cut = False
        if self.previous is not None and frame_index - self.last_cut >= self.min_gap:
            change = float(cv2.absdiff(current, self.previous).mean()) / 255.0
            cut = change >= self.threshold
        self.previous = current
        if cut:
            self.last_cut = frame_index
        return cut


def reset_tracker(detector):
    trackers = getattr(getattr(detector, "predictor", None), "trackers", None)
    if not trackers:
        raise RuntimeError("Detector has no active tracker to reset after a shot cut")
    for tracker in trackers:
        tracker.reset()


def draw_player(frame, box, label):
    x1, y1, x2, y2 = box
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    text_width, text_height = cv2.getTextSize(label, font, scale, 1)[0]
    text_x = max(0, min(x1, width - text_width - 6))
    baseline_y = y2 + text_height + 6 if y2 + text_height + 8 < height else max(text_height + 4, y1 - 5)
    cv2.rectangle(frame, (text_x, baseline_y - text_height - 4),
                  (text_x + text_width + 5, baseline_y + 3), (0, 0, 0), -1)
    cv2.putText(frame, label, (text_x + 2, baseline_y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def run_video(args, detector=None, matcher=None, number_reader=None):
    if detector is None:
        from ultralytics import YOLO
        detector = YOLO(str(args.detector))
    if matcher is None:
        matcher = RosterMatcher(args.checkpoint, args.roster, args.device,
                                args.roster_numbers, args.photo_weight)
    auto_team = getattr(args, "auto_team", False)
    kits, teams = (load_lineup(args.lineup, matcher.identities, use_colors=not auto_team)
                   if getattr(args, "lineup", None) else ({}, {}))
    team_indices = {team: [index for index, name in enumerate(matcher.identities)
                           if teams.get(name) == team] for team in set(teams.values())}
    read_numbers = getattr(args, "ocr_numbers", False)
    roster_numbers = {}
    if read_numbers:
        from .numbers import label

        roster_numbers = json.loads(Path(args.roster_numbers).read_text(encoding="utf-8"))
        missing = sorted(set(matcher.identities) - set(roster_numbers))
        if missing:
            raise ValueError(f"Missing roster numbers for: {missing}")
        roster_numbers = {name: label(roster_numbers[name]) for name in matcher.identities}
        if any(number < 0 for number in roster_numbers.values()):
            raise ValueError("OCR roster numbers must be integers from 0 through 99")
        if number_reader is None:
            if getattr(args, "number_reader", "rapidocr") == "jnr":
                from .jersey_model import JerseyModelReader

                number_reader = JerseyModelReader(
                    args.jnr_checkpoint, args.jnr_source, roster_numbers.values(), args.device,
                    args.jnr_min_score, args.jnr_max_uncertainty)
            else:
                from .jersey_ocr import JerseyNumberReader

                number_reader = JerseyNumberReader(roster_numbers.values())

    if auto_team:
        from .team_color import AutoTeamColors

        team_colors = AutoTeamColors(teams, roster_numbers)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    preview = None
    if getattr(args, "preview", False):
        try:
            from .preview import VideoPreview
        except ImportError as exc:
            capture.release()
            raise RuntimeError("Preview needs Tkinter and Pillow; omit --preview for headless use") from exc

        preview = VideoPreview(getattr(args, "preview_max_width", 1280))
        try:
            preview.open()
        except Exception:
            capture.release()
            preview.close()
            raise
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        if preview is not None:
            preview.close()
        raise ValueError(f"Could not create output video: {args.output}")

    states = {}
    cut_detector = ShotCutDetector(args.cut_threshold, args.cut_min_gap)
    cut_frames = []
    shot_index = 0
    shot_start = 0
    tracked_ids = set()
    named_ids = set()
    displayed = defaultdict(Counter)
    track_bounds = {}
    last_named = {}
    name_switches = Counter()
    ocr_reads = 0
    ocr_confirmed = set()
    appearance_resets = 0
    evidence_revocations = 0
    preview_stopped = False
    preview_start = None
    frames = 0
    start_time = time.perf_counter()
    try:
        while args.max_frames == 0 or frames < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if not args.no_cut_detection and cut_detector.update(frame, frames):
                reset_tracker(detector)
                states.clear()
                if auto_team:
                    team_colors = AutoTeamColors(teams, roster_numbers)
                shot_index += 1
                shot_start = frames
                cut_frames.append(frames)
            result = detector.track(frame, persist=True, tracker=args.tracker,
                                    classes=[args.person_class], conf=args.conf,
                                    imgsz=args.imgsz, device=args.device, verbose=False)[0]
            boxes = result.boxes
            visible = []
            crops = []
            sampled_ids = []
            if boxes is not None and boxes.id is not None:
                for coordinates, track_id in zip(boxes.xyxy.int().cpu().tolist(), boxes.id.int().cpu().tolist()):
                    x1, y1, x2, y2 = coordinates
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    state = states.setdefault(track_id, TrackState())
                    tracked_ids.add((shot_index, track_id))
                    state.last_seen = frames
                    visible.append((track_id, (x1, y1, x2, y2)))
                    key = (shot_index, track_id)
                    if key not in track_bounds:
                        track_bounds[key] = [frames, frames]
                    track_bounds[key][1] = frames
                    if (frames - shot_start) % args.sample_every == 0 and min(x2 - x1, y2 - y1) >= args.min_crop_side:
                        crop = frame[y1:y2, x1:x2]
                        if kits and not auto_team:
                            state.observe_kit(crop, kits)
                        crops.append(crop)
                        sampled_ids.append(track_id)
            if crops:
                features = matcher.encode_crops(crops)
                for track_id, feature in zip(sampled_ids, features):
                    if states[track_id].check_appearance(feature, getattr(args, "appearance_threshold", 0.35)):
                        appearance_resets += 1
                        if auto_team:
                            team_colors.forget(track_id)
                if read_numbers:
                    readings = (number_reader.read_crops(crops)
                                if hasattr(number_reader, "read_crops") else
                                [number_reader(crop) for crop in crops])
                    for track_id, reading in zip(sampled_ids, readings):
                        state = states[track_id]
                        ocr_reads += int(reading is not None)
                        state.observe_number(reading, getattr(args, "min_ocr_votes", 2))
                        if state.number is not None:
                            ocr_confirmed.add((shot_index, track_id))
                if auto_team:
                    from .team_color import shirt_descriptor

                    for track_id, crop in zip(sampled_ids, crops):
                        descriptor = shirt_descriptor(crop)
                        team_colors.observe(track_id, states[track_id].number, descriptor)
                        states[track_id].observe_team(team_colors.predict(descriptor))
                for track_id, feature in zip(sampled_ids, features):
                    state = states[track_id]
                    if revoke_conflicting_name(state, roster_numbers, teams):
                        evidence_revocations += 1
                    candidates = team_indices.get(state.team, []) if (kits or auto_team) else None
                    if read_numbers and state.number is not None:
                        matching = [index for index, name in enumerate(matcher.identities)
                                    if roster_numbers[name] == state.number]
                        candidates = [index for index in matching if index in candidates] if candidates is not None else matching
                    elif getattr(args, "require_ocr_number", False):
                        candidates = []
                    prototypes = (getattr(matcher, "photo_prototypes", matcher.prototypes)
                                  if auto_team and state.number is None else matcher.prototypes)
                    state.observe(feature, matcher.identities, prototypes,
                                             args.min_observations, args.min_margin,
                                             args.min_similarity, candidates,
                                             getattr(args, "min_agree", 1))
            for track_id, box in visible:
                key = (shot_index, track_id)
                label = states[track_id].name or "Unknown"
                displayed[key][label] += 1
                if label != "Unknown":
                    if key in last_named and last_named[key] != label:
                        name_switches[key] += 1
                    last_named[key] = label
                draw_player(frame, box, label)
                if states[track_id].name is not None:
                    named_ids.add((shot_index, track_id))
            writer.write(frame)
            frames += 1
            if preview is not None:
                if preview_start is None:
                    preview_start = time.perf_counter()
                remaining = preview_start + (frames - 1) / fps - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                if not preview.show(frame):
                    preview_stopped = True
                    break
            for track_id in list(states):
                if frames - states[track_id].last_seen > args.track_ttl:
                    del states[track_id]
    finally:
        capture.release()
        writer.release()
        if preview is not None:
            preview.close()
    elapsed = time.perf_counter() - start_time
    predictions_path = getattr(args, "predictions", None)
    if predictions_path is not None:
        payload = {
            "video_sha256": digest_file(args.video),
            "frames_processed": frames,
            "preview_stopped": preview_stopped,
            "processing_fps": frames / max(elapsed, 1e-6),
            "tracks": [
                {"shot": shot, "track_id": track_id,
                 "first_frame": track_bounds[(shot, track_id)][0],
                 "last_frame": track_bounds[(shot, track_id)][1],
                 "displayed": dict(displayed[(shot, track_id)]),
                 "name_switches": name_switches[(shot, track_id)]}
                for shot, track_id in sorted(displayed)
            ],
        }
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {frames} frames to {args.output} in {elapsed:.1f}s "
          f"({frames / max(elapsed, 1e-6):.2f} fps); "
          f"tracked IDs: {len(tracked_ids)}, named IDs: {len(named_ids)}, "
          f"shot cuts: {cut_frames}, appearance resets: {appearance_resets}, "
          f"evidence revocations: {evidence_revocations}"
          + (", preview stopped early" if preview_stopped else "")
          + (f", OCR reads: {ocr_reads}, OCR-confirmed IDs: {len(ocr_confirmed)}"
             if read_numbers else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True, help="YOLO detector weights")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/soccernet_full_v8/best.pt")
    parser.add_argument("--roster-numbers", type=Path)
    parser.add_argument("--ocr-numbers", action="store_true",
                        help="Read visible shirt digits before ranking names")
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
    parser.add_argument("--output", type=Path, default=ROOT / "reports/demo_predictions/video.mp4")
    parser.add_argument("--predictions", type=Path,
                        help="Write per-track displayed names for later blind evaluation")
    parser.add_argument("--preview", action="store_true",
                        help="Show annotated frames while processing; Q, Esc or close stops early")
    parser.add_argument("--preview-max-width", type=int, default=1280,
                        help="Maximum display width; saved MP4 retains the source resolution")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--person-class", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--min-observations", type=int, default=3)
    parser.add_argument("--min-agree", type=int, default=1,
                        help="Required agreeing crop predictions among the last five samples")
    parser.add_argument("--min-margin", type=float, default=0.05)
    parser.add_argument("--min-similarity", type=float,
                        help="Optional cosine-similarity gate; calibrate on known and unknown tracks")
    parser.add_argument("--min-crop-side", type=int, default=20)
    parser.add_argument("--appearance-threshold", type=float, default=0.35,
                        help="Reset a tracker ID after two consecutive feature changes below this cosine similarity")
    parser.add_argument("--track-ttl", type=int, default=60)
    parser.add_argument("--cut-threshold", type=float, default=0.18)
    parser.add_argument("--cut-min-gap", type=int, default=8)
    parser.add_argument("--no-cut-detection", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0, help="0 processes the full video")
    args = parser.parse_args()
    for path in (args.video, args.detector, args.checkpoint):
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    if not args.roster.is_dir():
        parser.error(f"Missing roster directory: {args.roster}")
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
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.predictions is not None and args.predictions.exists():
        parser.error(f"Predictions already exist: {args.predictions}")
    if args.preview_max_width < 1:
        parser.error("--preview-max-width must be positive")
    if args.sample_every < 1 or args.min_observations < 1 or args.min_ocr_votes < 1 or not 1 <= args.min_agree <= 5 or args.min_crop_side < 1 or args.track_ttl < 1 or args.max_frames < 0:
        parser.error("Sampling, crop size, and TTL must be positive; max-frames must be nonnegative")
    if not 0 <= args.conf <= 1 or args.min_margin < 0:
        parser.error("Confidence must be in [0, 1] and min-margin must be nonnegative")
    if args.min_similarity is not None and not -1 <= args.min_similarity <= 1:
        parser.error("Min-similarity must be in [-1, 1]")
    if not -1 <= args.appearance_threshold <= 1:
        parser.error("Appearance threshold must be in [-1, 1]")
    if not 0 < args.cut_threshold <= 1 or args.cut_min_gap < 1:
        parser.error("Cut threshold must be in (0, 1] and cut-min-gap must be positive")
    torch.set_num_threads(4)
    run_video(args)


if __name__ == "__main__":
    main()
