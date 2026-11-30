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
        if photo_weight < 1:
            from .optional_cues import number_prototypes

            self.prototypes = number_prototypes(self, payload, roster_numbers, photo_weight)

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
    cues = None
    if getattr(args, "ocr_numbers", False) or getattr(args, "lineup", None):
        from .optional_cues import OptionalCues

        cues = OptionalCues(args, matcher.identities, number_reader)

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
    appearance_resets = 0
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
                if cues is not None:
                    cues.reset()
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
                        if cues is not None:
                            cues.observe_kit(state, crop)
                        crops.append(crop)
                        sampled_ids.append(track_id)
            if crops:
                features = matcher.encode_crops(crops)
                for track_id, feature in zip(sampled_ids, features):
                    if states[track_id].check_appearance(feature, getattr(args, "appearance_threshold", 0.35)):
                        appearance_resets += 1
                        if cues is not None:
                            cues.forget(track_id)
                if cues is not None:
                    cues.observe_crops(states, sampled_ids, crops, shot_index)
                for track_id, feature in zip(sampled_ids, features):
                    state = states[track_id]
                    candidates, prototypes = (cues.candidates(state, matcher) if cues is not None
                                              else (None, matcher.prototypes))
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
          f"evidence revocations: {cues.evidence_revocations if cues is not None else 0}"
          + (", preview stopped early" if preview_stopped else "")
          + (f", OCR reads: {cues.ocr_reads}, OCR-confirmed IDs: {len(cues.ocr_confirmed)}"
             if cues is not None and cues.read_numbers else ""))


def main():
    from .optional_cues import add_arguments, validate_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True, help="YOLO detector weights")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/soccernet_full_v8/best.pt")
    add_arguments(parser)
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
    validate_args(parser, args)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.predictions is not None and args.predictions.exists():
        parser.error(f"Predictions already exist: {args.predictions}")
    if args.preview_max_width < 1:
        parser.error("--preview-max-width must be positive")
    if args.sample_every < 1 or args.min_observations < 1 or not 1 <= args.min_agree <= 5 or args.min_crop_side < 1 or args.track_ttl < 1 or args.max_frames < 0:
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
