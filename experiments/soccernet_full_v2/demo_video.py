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
from .video_overlay import DisplayBoxSmoother, draw_player, track_display_label, unique_visible_labels

ROOT = Path(__file__).resolve().parents[2]


class RosterMatcher:
    def __init__(self, checkpoint, roster, device, roster_numbers=None, photo_weight=1.0,
                 reference_aggregation="mean"):
        if reference_aggregation not in {"mean", "top2"}:
            raise ValueError("Reference aggregation must be mean or top2")
        if reference_aggregation == "top2" and photo_weight != 1.0:
            raise ValueError("Top-two photo matching cannot be combined with number fusion")
        self.device = device
        self.reference_aggregation = reference_aggregation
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
        self.reference_features = ([features[[index for index, name in enumerate(names) if name == identity]]
                                    for identity in self.identities]
                                   if reference_aggregation == "top2" else None)
        self.prototypes = self.photo_prototypes
        if photo_weight < 1:
            if roster_numbers is None:
                raise ValueError("Number fusion requires roster numbers")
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

    def score(self, feature, prototypes):
        normalized = F.normalize(feature, dim=0)
        if self.reference_aggregation == "top2" and prototypes is self.photo_prototypes:
            return torch.stack([
                (references @ normalized).topk(min(2, len(references))).values.mean()
                for references in self.reference_features
            ])
        return prototypes @ normalized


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
    recent_features: deque[torch.Tensor] = field(default_factory=lambda: deque(maxlen=5))
    conflicting_votes: deque[str] = field(default_factory=lambda: deque(maxlen=3))
    candidate_indices: list[int] | None = None
    ranking_prototypes: torch.Tensor | None = None
    number_votes: Counter = field(default_factory=Counter)
    number: int | None = None
    surname_votes: Counter = field(default_factory=Counter)
    surname_name: str | None = None
    last_feature: torch.Tensor | None = None
    appearance_changes: int = 0
    last_sampled_frame: int | None = None
    last_surname_frame: int | None = None

    def revoke_name(self):
        self.name = None
        self.feature_sum = None
        self.observations = 0
        self.recent_votes.clear()
        self.recent_features.clear()
        self.conflicting_votes.clear()
        self.surname_votes.clear()
        self.surname_name = None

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
            self.recent_features.clear()
            self.conflicting_votes.clear()
            self.candidate_indices = None
            self.ranking_prototypes = None
            self.number_votes.clear()
            self.number = None
            self.surname_votes.clear()
            self.surname_name = None
            self.appearance_changes = 0
        if changed or self.appearance_changes == 0:
            self.last_feature = feature.clone()
        return changed

    def observe(self, feature, identities, prototypes, min_observations, min_margin,
                min_similarity=None, candidate_indices=None, min_agree=1,
                recheck_names=False, score_fn=None):
        rank_scores = score_fn or (lambda embedding, gallery: gallery @ F.normalize(embedding, dim=0))
        self.candidate_indices = None if candidate_indices is None else list(candidate_indices)
        self.ranking_prototypes = prototypes
        if recheck_names:
            self.recent_features.append(feature.clone())
        if self.name is not None:
            if recheck_names and (candidate_indices is None or candidate_indices):
                indices = list(range(len(identities))) if candidate_indices is None else candidate_indices
                scores = rank_scores(feature, prototypes)[indices]
                top = torch.topk(scores, min(2, len(indices)))
                winner = identities[indices[int(top.indices[0])]]
                margin = float(top.values[0] - top.values[1]) if len(top.values) > 1 else float("inf")
                if (winner != self.name and margin >= min_margin and
                        (min_similarity is None or float(top.values[0]) >= min_similarity)):
                    self.conflicting_votes.append(winner)
                    if len(self.conflicting_votes) == 3 and len(set(self.conflicting_votes)) == 1:
                        self.revoke_name()
                else:
                    self.conflicting_votes.clear()
            return
        self.feature_sum = feature.clone() if self.feature_sum is None else self.feature_sum + feature
        self.observations += 1
        if candidate_indices is not None and not candidate_indices:
            return
        indices = list(range(len(identities))) if candidate_indices is None else candidate_indices
        frame_scores = rank_scores(feature, prototypes)[indices]
        frame_winner = indices[int(frame_scores.argmax())]
        self.recent_votes.append(identities[frame_winner])
        if self.observations < min_observations:
            return
        scores = rank_scores(self.feature_sum, prototypes)[indices]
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
        self.previous_histogram = None
        self.previous_brightness = None
        self.last_cut = -min_gap
        self.lagged_frames = deque(maxlen=10)
        self.lagged_transition = False

    def update(self, frame, frame_index):
        small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        brightness = float(hsv[:, :, 2].mean()) / 255.0
        field_fraction = float(((hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 90) &
                                (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 40)).mean())
        histogram = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(histogram, histogram)
        cut = False
        eligible = frame_index - self.last_cut >= self.min_gap
        if self.previous is not None and eligible:
            change = float(cv2.absdiff(small, self.previous).mean()) / 255.0
            histogram_change = cv2.compareHist(
                histogram, self.previous_histogram, cv2.HISTCMP_BHATTACHARYYA)
            brightness_change = abs(brightness - self.previous_brightness)
            cut = ((change >= self.threshold and
                    (histogram_change >= 0.15 or brightness_change >= self.threshold))
                   or (change >= self.threshold * 0.55 and histogram_change >= 0.35))
        lagged_transition = False
        if len(self.lagged_frames) == self.lagged_frames.maxlen:
            older, older_histogram, older_field_fraction = self.lagged_frames[0]
            lagged_change = float(cv2.absdiff(small, older).mean()) / 255.0
            lagged_histogram_change = cv2.compareHist(
                histogram, older_histogram, cv2.HISTCMP_BHATTACHARYYA)
            lagged_transition = (lagged_change >= self.threshold * 0.55 and
                                 lagged_histogram_change >= 0.30 and
                                 abs(field_fraction - older_field_fraction) >= self.threshold)
        if eligible and lagged_transition and not self.lagged_transition:
            cut = True
        self.lagged_transition = lagged_transition
        self.lagged_frames.append((small, histogram, field_fraction))
        self.previous = small
        self.previous_histogram = histogram
        self.previous_brightness = brightness
        if cut:
            self.last_cut = frame_index
        return cut


def reset_tracker(detector):
    trackers = getattr(getattr(detector, "predictor", None), "trackers", None)
    if not trackers:
        raise RuntimeError("Detector has no active tracker to reset after a shot cut")
    for tracker in trackers:
        tracker.reset()


def is_wide_box(box):
    x1, y1, x2, y2 = box
    return x2 - x1 >= y2 - y1


def run_video(args, detector=None, matcher=None, number_reader=None):
    if detector is None:
        from ultralytics import YOLO
        detector = YOLO(str(args.detector))
    if matcher is None:
        matcher = RosterMatcher(args.checkpoint, args.roster, args.device,
                                args.roster_numbers, args.photo_weight,
                                getattr(args, "reference_aggregation", "mean"))
    cues = None
    if (getattr(args, "ocr_numbers", False) or getattr(args, "lineup", None)
            or getattr(args, "ocr_surnames", False)):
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
    display_smoother = DisplayBoxSmoother() if getattr(args, "smooth_display_boxes", False) else None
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
    sample_counts = Counter()
    small_crop_counts = Counter()
    appearance_resets = 0
    preview_stopped = False
    duplicate_names_suppressed = 0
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
                if display_smoother is not None:
                    display_smoother.reset()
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
            surname_crops = []
            surname_ids = []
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
                    if is_wide_box((x1, y1, x2, y2)):
                        if (cues is not None and cues.read_surnames and
                                (state.last_surname_frame is None or
                                 frames - state.last_surname_frame >= max(args.sample_every, 24))):
                            state.last_surname_frame = frames
                            surname_crops.append(frame[y1:y2, x1:x2])
                            surname_ids.append(track_id)
                        continue
                    if min(x2 - x1, y2 - y1) < args.min_crop_side:
                        small_crop_counts[key] += 1
                    elif (state.last_sampled_frame is None or
                          frames - state.last_sampled_frame >= args.sample_every):
                        crop = frame[y1:y2, x1:x2]
                        state.last_sampled_frame = frames
                        sample_counts[key] += 1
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
                                             getattr(args, "min_agree", 1),
                                             getattr(args, "recheck_names", False),
                                             getattr(matcher, "score", None))
            if surname_crops:
                cues.observe_surnames(states, surname_ids, surname_crops, shot_index)
            eligible_visible = [(track_id, box) for track_id, box in visible
                                if not is_wide_box(box) or states[track_id].surname_name is not None]
            visible_labels, suppressed = unique_visible_labels(
                eligible_visible, states, matcher,
                getattr(args, "fallback_min_similarity", None),
                getattr(args, "fallback_max_gap", 0.1), args.min_margin)
            duplicate_names_suppressed += suppressed
            for track_id, box in visible:
                key = (shot_index, track_id)
                label = visible_labels.get(track_id, "Unknown")
                displayed[key][label] += 1
                if label != "Unknown":
                    if key in last_named and last_named[key] != label:
                        name_switches[key] += 1
                    last_named[key] = label
                display_box = (display_smoother.update(track_id, box, frames)
                               if display_smoother is not None else box)
                draw_player(frame, display_box, track_display_label(
                    label, track_id, getattr(args, "debug_track_ids", False)))
                if label != "Unknown":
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
                    if display_smoother is not None:
                        display_smoother.forget(track_id)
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
            "diagnostics": {
                "detected_tracks": len(track_bounds),
                "never_named_tracks": len(set(track_bounds) - named_ids),
                "tracks_without_eligible_crop": sum(sample_counts[key] == 0 for key in track_bounds),
                "tracks_with_too_few_samples": sum(
                    sample_counts[key] < args.min_observations for key in track_bounds),
                "sampled_crops": sum(sample_counts.values()),
                "small_crop_observations": sum(small_crop_counts.values()),
                "duplicate_name_frames_suppressed": duplicate_names_suppressed,
                "surname_confirmed_tracks": (len(cues.surname_confirmed)
                                             if cues is not None else 0),
                "shot_cuts": cut_frames,
            },
            "tracks": [
                {"shot": shot, "track_id": track_id,
                 "first_frame": track_bounds[(shot, track_id)][0],
                 "last_frame": track_bounds[(shot, track_id)][1],
                 "displayed": dict(displayed[(shot, track_id)]),
                 "name_switches": name_switches[(shot, track_id)],
                 "sampled_crops": sample_counts[(shot, track_id)],
                 "small_crop_observations": small_crop_counts[(shot, track_id)]}
                for shot, track_id in sorted(displayed)
            ],
        }
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {frames} frames to {args.output} in {elapsed:.1f}s "
          f"({frames / max(elapsed, 1e-6):.2f} fps); "
          f"tracked IDs: {len(tracked_ids)}, named IDs: {len(named_ids)}, "
          f"shot cuts: {cut_frames}, appearance resets: {appearance_resets}, "
          f"duplicate names suppressed: {duplicate_names_suppressed}, "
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
    parser.add_argument("--debug-track-ids", action="store_true",
                        help="Show tracker IDs beside names for diagnosis")
    parser.add_argument("--smooth-display-boxes", action="store_true",
                        help="Smooth drawn boxes only; identity crops use the original detections")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--person-class", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--min-observations", type=int, default=3)
    parser.add_argument("--min-agree", type=int, default=1,
                        help="Required agreeing crop predictions among the last five samples")
    parser.add_argument("--reference-aggregation", choices=("mean", "top2"), default="mean",
                        help="Mean roster photos or score each name by its two closest photos")
    parser.add_argument("--min-margin", type=float, default=0.05)
    parser.add_argument("--min-similarity", type=float,
                        help="Optional cosine-similarity gate; calibrate on known and unknown tracks")
    parser.add_argument("--recheck-names", action="store_true",
                        help="Revoke a fixed name after three sampled crops confidently favor another identity")
    parser.add_argument("--fallback-min-similarity", type=float,
                        help="Experimental duplicate-name fallback; require this absolute similarity gate")
    parser.add_argument("--fallback-max-gap", type=float, default=0.1,
                        help="Maximum similarity loss from the blocked first choice")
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
    if args.fallback_min_similarity is not None and not -1 <= args.fallback_min_similarity <= 1:
        parser.error("Fallback-min-similarity must be in [-1, 1]")
    if not 0 <= args.fallback_max_gap <= 2:
        parser.error("Fallback-max-gap must be in [0, 2]")
    if not -1 <= args.appearance_threshold <= 1:
        parser.error("Appearance threshold must be in [-1, 1]")
    if not 0 < args.cut_threshold <= 1 or args.cut_min_gap < 1:
        parser.error("Cut threshold must be in (0, 1] and cut-min-gap must be positive")
    torch.set_num_threads(4)
    run_video(args)


if __name__ == "__main__":
    main()
