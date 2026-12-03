"""Detect and track people in a video, then name tracks from a prepared roster."""

import argparse
import copy
from collections import defaultdict
import hashlib
import json
import queue
import shutil
import subprocess
import threading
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
from soccer_gif_reid.common import atomic_write, digest_file, image_paths, read_rgb
from experiments.ap3d_no_quality_v2.evaluate import load_model
from .views import UPPER_BODY_FRACTION, fuse_global_local, upper_body

ROOT = Path(__file__).resolve().parents[2]


class FFmpegVideoWriter:
    """Small cv2.VideoWriter-compatible wrapper around an ultrafast x264 pipe."""

    def __init__(self, path, fps, width, height, discard_output=False):
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise ValueError("--video-writer ffmpeg-x264 requires ffmpeg on PATH")
        output_args = ["-f", "null", "-"] if discard_output else [
            "-movflags", "+faststart", str(path)]
        self.process = subprocess.Popen([
            executable, "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-pix_fmt", "yuv420p", *output_args,
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.released = False

    def isOpened(self):
        return not self.released and self.process.poll() is None

    def write(self, frame):
        if not self.isOpened() or self.process.stdin is None:
            raise ValueError("FFmpeg video writer stopped before all frames were written")
        try:
            self.process.stdin.write(np.ascontiguousarray(frame).data)
        except BrokenPipeError as exc:
            error = self.process.stderr.read().decode("utf-8", errors="replace").strip()
            raise ValueError(f"FFmpeg video writer failed: {error or 'broken pipe'}") from exc

    def release(self):
        if self.released:
            return
        self.released = True
        if self.process.stdin is not None:
            self.process.stdin.close()
        error = self.process.stderr.read().decode("utf-8", errors="replace").strip()
        return_code = self.process.wait()
        if return_code:
            raise ValueError(f"FFmpeg video writer failed: {error or f'exit {return_code}'}")


class QueuedVideoWriter:
    """Overlap a blocking video writer with inference using a bounded frame queue."""

    _STOP = object()

    def __init__(self, writer, max_pending=2):
        if max_pending < 1:
            raise ValueError("Queued video writer needs at least one pending frame")
        self.writer = writer
        self.frames = queue.Queue(maxsize=max_pending)
        self.worker_error = None
        self.released = False
        self.worker = threading.Thread(target=self._run, name="video-writer", daemon=True)
        self.worker.start()

    def _run(self):
        try:
            while True:
                frame = self.frames.get()
                try:
                    if frame is self._STOP:
                        return
                    self.writer.write(frame)
                finally:
                    self.frames.task_done()
        except BaseException as exc:  # Propagate background failures on write/release.
            self.worker_error = exc

    def _raise_worker_error(self):
        if self.worker_error is not None:
            raise ValueError("Background video writer failed") from self.worker_error

    def isOpened(self):
        return (not self.released and self.worker_error is None and self.worker.is_alive() and
                self.writer.isOpened())

    def write(self, frame):
        if self.released:
            raise ValueError("Video writer is already released")
        contiguous = np.ascontiguousarray(frame)
        while True:
            self._raise_worker_error()
            try:
                self.frames.put(contiguous, timeout=0.05)
                break
            except queue.Full:
                continue
        self._raise_worker_error()

    def release(self):
        if self.released:
            return
        self.released = True
        stop_sent = False
        while self.worker.is_alive() and self.worker_error is None:
            try:
                self.frames.put(self._STOP, timeout=0.05)
                stop_sent = True
                break
            except queue.Full:
                continue
        if stop_sent:
            self.worker.join()
        else:
            self.worker.join(timeout=1)
        error = self.worker_error
        try:
            self.writer.release()
        except BaseException:
            if error is None:
                raise
        if error is not None:
            raise ValueError("Background video writer failed") from error


def create_video_writer(path, fps, width, height, backend="opencv"):
    if backend in {"ffmpeg-x264", "ffmpeg-x264-async", "ffmpeg-x264-null"}:
        writer = FFmpegVideoWriter(
            path, fps, width, height, discard_output=backend == "ffmpeg-x264-null")
        return QueuedVideoWriter(writer) if backend != "ffmpeg-x264" else writer
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))


class RosterMatcher:
    def __init__(self, checkpoint, roster, device, roster_numbers=None, photo_weight=1.0,
                 local_feature_weight=0.0, mps_fp16=False, batch_size=8,
                 roster_cache=None):
        if not 0 <= local_feature_weight <= 1:
            raise ValueError("Local-feature weight must be in [0, 1]")
        if batch_size < 1:
            raise ValueError("ReID batch size must be positive")
        if mps_fp16 and torch.device(device).type != "mps":
            raise ValueError("FP16 ReID is currently supported only on MPS")
        self.device = device
        self.local_feature_weight = local_feature_weight
        self.mps_fp16 = mps_fp16
        self.batch_size = batch_size
        self.model, payload = load_model(checkpoint, device)
        if (payload.get("kind") != "clip" and
                payload.get("architecture") not in {
                    "GIF-CLIP-ViT-L14-Proj", "GIF-CLIP-ViT-B16-Proj",
                    "GIF-CLIP-ViT-B32-Proj",
                }):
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

        fingerprint_recipe = {
            "checkpoint": digest_file(checkpoint),
            "files": [(str(path.relative_to(roster)), digest_file(path)) for path in paths],
            "preprocess": "letterbox_clip_224_v1",
            "aggregation": "normalized mean of individually normalized embeddings",
            "local_feature_weight": local_feature_weight,
            "device_type": torch.device(device).type,
            "mps_fp16": mps_fp16,
            "torch_version": torch.__version__,
        }
        self.roster_cache_fingerprint = hashlib.sha256(
            json.dumps(fingerprint_recipe, sort_keys=True).encode()).hexdigest()
        self.roster_cache_hit = False
        cache_path = Path(roster_cache) if roster_cache is not None else None
        cached = (torch.load(cache_path, map_location="cpu", weights_only=True)
                  if cache_path is not None and cache_path.is_file() else None)
        if (isinstance(cached, dict) and
                cached.get("fingerprint") == self.roster_cache_fingerprint and
                cached.get("identities") == self.identities and
                isinstance(cached.get("photo_prototypes"), torch.Tensor) and
                cached["photo_prototypes"].ndim == 2 and
                cached["photo_prototypes"].shape[0] == len(self.identities)):
            self.photo_prototypes = cached["photo_prototypes"].float()
            self.roster_cache_hit = True
        else:
            features = torch.cat([
                self._encode([read_rgb(path) for path in paths[start:start + 8]])
                for start in range(0, len(paths), 8)
            ])
            self.photo_prototypes = torch.stack([
                F.normalize(features[
                    [index for index, name in enumerate(names) if name == identity]
                ].mean(0), dim=0)
                for identity in self.identities
            ])
            if cache_path is not None:
                payload = {
                    "fingerprint": self.roster_cache_fingerprint,
                    "identities": self.identities,
                    "photo_prototypes": self.photo_prototypes,
                }
                atomic_write(cache_path, lambda temp: torch.save(payload, temp))
        self.prototypes = self.photo_prototypes
        self.roster_number_anchors = None
        if photo_weight < 1:
            from .optional_cues import number_prototypes

            self.prototypes = number_prototypes(self, payload, roster_numbers, photo_weight)

    def number_margin_weight(self, feature, beta):
        """Return the unnormalised softmax weight selected by validation."""
        if not beta:
            return 1.0
        if self.roster_number_anchors is None:
            raise ValueError("Number-margin weighting requires fused roster-number prototypes")
        scores = self.roster_number_anchors @ F.normalize(feature, dim=0)
        top = torch.topk(scores, min(2, len(scores))).values
        margin = top[0] - top[1] if len(top) > 1 else torch.zeros_like(top[0])
        return float(torch.exp(torch.clamp(beta * margin, max=20)))

    @torch.inference_mode()
    def _encode(self, images):
        device_type = torch.device(self.device).type
        amp_enabled = device_type == "cuda" or (device_type == "mps" and self.mps_fp16)
        amp_dtype = torch.bfloat16 if device_type == "cuda" else torch.float16
        features = []
        for start in range(0, len(images), self.batch_size):
            batch = torch.stack([
                preprocess(image) for image in images[start:start + self.batch_size]
            ]).to(self.device)
            with torch.autocast(device_type, dtype=amp_dtype, enabled=amp_enabled):
                features.append(self.model(batch).float().cpu())
        global_features = F.normalize(torch.cat(features), dim=-1)
        if not self.local_feature_weight:
            return global_features
        local_features = []
        for start in range(0, len(images), self.batch_size):
            batch = torch.stack([
                preprocess(upper_body(image, UPPER_BODY_FRACTION))
                for image in images[start:start + self.batch_size]
            ]).to(self.device)
            with torch.autocast(device_type, dtype=amp_dtype, enabled=amp_enabled):
                local_features.append(self.model(batch).float().cpu())
        return fuse_global_local(
            global_features, F.normalize(torch.cat(local_features), dim=-1),
            self.local_feature_weight)

    def encode_crops(self, crops):
        images = [Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)) for crop in crops]
        return self._encode(images)


@dataclass
class TrackState:
    feature_sum: torch.Tensor | None = None
    observations: int = 0
    last_seen: int = 0
    name: str | None = None
    name_score: float | None = None
    name_margin: float | None = None
    name_source: str | None = None
    team: str | None = None
    team_scores: dict[str, float] = field(default_factory=dict)
    team_observations: int = 0
    recent_votes: deque[str] = field(default_factory=lambda: deque(maxlen=5))
    number_votes: Counter = field(default_factory=Counter)
    number_soft_evidence: Counter = field(default_factory=Counter)
    number_soft_observations: int = 0
    number: int | None = None
    last_feature: torch.Tensor | None = None
    appearance_changes: int = 0
    appearance_reset_events: list[dict] = field(default_factory=list)
    video_candidate: str | None = None
    video_candidate_score: float | None = None
    video_candidate_margin: float | None = None
    role_kit_sum: np.ndarray | None = None
    role_kit_observations: int = 0
    face_observations: list = field(default_factory=list)
    face_candidate: str | None = None
    face_candidate_score: float | None = None
    face_candidate_margin: float | None = None
    face_detection_score: float | None = None
    fallback_name: str | None = None
    fallback_score: float | None = None
    fallback_margin: float | None = None
    fallback_source: str | None = None
    number_anchor_observations: list = field(default_factory=list)
    number_anchor_candidate: int | None = None
    number_anchor_votes: int = 0
    number_anchor_score: float | None = None
    number_anchor_margin: float | None = None
    team_switch_candidate: str | None = None
    team_switch_observations: int = 0

    @property
    def appearance_stable(self):
        """Whether the latest observation can safely update identity evidence."""
        return self.appearance_changes == 0

    def revoke_name(self):
        self.name = None
        self.name_score = None
        self.name_margin = None
        self.name_source = None
        self.feature_sum = None
        self.observations = 0
        self.recent_votes.clear()

    def reset_identity_evidence(self):
        """Drop accumulated identity cues while retaining tracker diagnostics."""
        self.feature_sum = None
        self.observations = 0
        self.name = None
        self.name_score = None
        self.name_margin = None
        self.name_source = None
        self.team = None
        self.team_scores.clear()
        self.team_observations = 0
        self.recent_votes.clear()
        self.number_votes.clear()
        self.number_soft_evidence.clear()
        self.number_soft_observations = 0
        self.number = None
        self.role_kit_sum = None
        self.role_kit_observations = 0
        self.face_observations.clear()
        self.face_candidate = None
        self.face_candidate_score = None
        self.face_candidate_margin = None
        self.face_detection_score = None
        self.video_candidate = None
        self.video_candidate_score = None
        self.video_candidate_margin = None
        self.fallback_name = None
        self.fallback_score = None
        self.fallback_margin = None
        self.fallback_source = None
        self.number_anchor_observations.clear()
        self.number_anchor_candidate = None
        self.number_anchor_votes = 0
        self.number_anchor_score = None
        self.number_anchor_margin = None
        self.team_switch_candidate = None
        self.team_switch_observations = 0

    def check_appearance(self, feature, threshold=0.35, frame=None):
        similarity = None
        if self.last_feature is not None:
            similarity = float(F.cosine_similarity(feature, self.last_feature, dim=0))
            self.appearance_changes = self.appearance_changes + 1 if similarity < threshold else 0
        changed = self.appearance_changes >= 2
        if changed:
            self.appearance_reset_events.append({
                "frame": frame,
                "similarity": similarity,
                "threshold": float(threshold),
            })
            self.reset_identity_evidence()
            self.appearance_changes = 0
        if changed or self.appearance_changes == 0:
            self.last_feature = feature.clone()
        return changed

    def observe_role_kit(self, descriptor):
        if descriptor is None:
            return
        self.role_kit_sum = (descriptor.copy() if self.role_kit_sum is None
                             else self.role_kit_sum + descriptor)
        self.role_kit_observations += 1

    @property
    def role_kit_descriptor(self):
        if self.role_kit_sum is None:
            return None
        norm = float(np.linalg.norm(self.role_kit_sum))
        return self.role_kit_sum / max(norm, 1e-8)

    def observe(self, feature, identities, prototypes, min_observations, min_margin,
                min_similarity=None, candidate_indices=None, min_agree=1,
                aggregation_weight=1.0):
        if self.name is not None:
            return
        weighted = aggregation_weight * feature
        self.feature_sum = weighted.clone() if self.feature_sum is None else self.feature_sum + weighted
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
            self.name_score = float(top.values[0])
            self.name_margin = margin
            self.name_source = "roster"


def visible_labels(states, track_ids, unique=False):
    """Return displayed labels, optionally allowing one visible claim per identity."""
    labels = {track_id: states[track_id].name or "Unknown" for track_id in track_ids}
    # A fallback is a display-only alias for a duplicate/fragmented detection.  It
    # can fill a primary track's missing frames, but must never create a second
    # simultaneous claim on that identity, even when ``unique`` is disabled.
    primary_names = {label for label in labels.values() if label != "Unknown"}
    fallback_claims = defaultdict(list)
    for track_id in track_ids:
        state = states[track_id]
        if (labels[track_id] == "Unknown" and state.fallback_name is not None and
                state.fallback_name not in primary_names):
            fallback_claims[state.fallback_name].append(track_id)
    for name, candidates in fallback_claims.items():
        winner = max(candidates, key=lambda track_id: (
            states[track_id].fallback_score
            if states[track_id].fallback_score is not None else float("-inf"),
            states[track_id].fallback_margin
            if states[track_id].fallback_margin is not None else float("-inf"),
            states[track_id].observations,
            str(track_id),
        ))
        labels[winner] = name
    if not unique:
        return labels, 0
    claims = defaultdict(list)
    for track_id, label in labels.items():
        if label != "Unknown":
            claims[label].append(track_id)
    suppressed = 0
    for track_ids_for_name in claims.values():
        if len(track_ids_for_name) < 2:
            continue
        winner = max(track_ids_for_name, key=lambda track_id: (
            states[track_id].name_score if states[track_id].name_score is not None else float("-inf"),
            states[track_id].name_margin if states[track_id].name_margin is not None else float("-inf"),
            states[track_id].observations,
            -track_id,
        ))
        for track_id in track_ids_for_name:
            if track_id != winner:
                labels[track_id] = "Unknown"
                suppressed += 1
    return labels, suppressed


def required_observations(state, candidate_indices, default, manual_team=False):
    """Use two views when independent cues leave exactly one identity candidate."""
    if (manual_team and state.number is not None and state.team is not None and
            candidate_indices is not None and len(candidate_indices) == 1):
        return min(default, 2)
    return default


def adapt_video_prototypes(states, cues, track_bounds=None,
                           min_similarity=0.85, min_margin=0.02):
    """Name stable unknown tracks from verified anchors in other video shots."""
    anchors = defaultdict(list)
    reserved = defaultdict(list)
    for key, state in states.items():
        if (state.name is None or state.number is None or state.team is None or
                state.feature_sum is None):
            continue
        if (cues.roster_numbers.get(state.name) != state.number or
                cues.teams.get(state.name) != state.team):
            continue
        anchors[state.name].append((key, F.normalize(state.feature_sum, dim=0)))
        reserved[state.name].append(key)

    def same_shot(left, right):
        return (isinstance(left, tuple) and isinstance(right, tuple) and
                left[0] == right[0])

    proposals = []
    for key, state in states.items():
        if (state.name is not None or state.number is not None or state.team is None or
                state.feature_sum is None or state.observations < 3 or
                state.team_observations < 2 or len(state.team_scores) != 1):
            continue
        candidates = []
        for name, keyed_features in anchors.items():
            if cues.teams.get(name) != state.team:
                continue
            cross_shot = [feature for anchor_key, feature in keyed_features
                          if not same_shot(key, anchor_key)]
            if cross_shot:
                candidates.append((name, F.normalize(
                    torch.stack(cross_shot).mean(dim=0), dim=0)))
        if len(candidates) < 2:
            continue
        feature = F.normalize(state.feature_sum, dim=0)
        scores = torch.tensor([float(feature @ prototype) for _, prototype in candidates])
        top = torch.topk(scores, 2)
        score = float(top.values[0])
        margin = float(top.values[0] - top.values[1])
        state.video_candidate = candidates[int(top.indices[0])][0]
        state.video_candidate_score = score
        state.video_candidate_margin = margin
        if score < min_similarity or margin < min_margin:
            continue
        proposals.append((score, margin, key, state, state.video_candidate))

    def overlaps(left, right):
        if track_bounds is None or left not in track_bounds or right not in track_bounds:
            return False
        if (isinstance(left, tuple) and isinstance(right, tuple) and
                left[0] != right[0]):
            return False
        left_start, left_end = track_bounds[left]
        right_start, right_end = track_bounds[right]
        return left_start <= right_end and right_start <= left_end

    adapted = 0
    for score, margin, key, state, name in sorted(
            proposals, key=lambda row: (row[0], row[1]), reverse=True):
        if any(overlaps(key, other) for other in reserved[name]):
            continue
        state.name = name
        state.name_score = score
        state.name_margin = margin
        state.name_source = "video_prototype"
        reserved[name].append(key)
        adapted += 1
    return adapted


def adapt_long_photo_tracks(states, cues, identities, photo_prototypes, track_bounds=None,
                            min_observations=20, min_team_observations=10,
                            min_similarity=0.55, min_margin=0.005):
    """Name a long stable track when its global photo winner agrees with its team."""
    reserved = defaultdict(list)
    for key, state in states.items():
        if state.name is not None:
            reserved[state.name].append(key)

    def overlaps(left, right):
        if track_bounds is None or left not in track_bounds or right not in track_bounds:
            return False
        if (isinstance(left, tuple) and isinstance(right, tuple) and
                left[0] != right[0]):
            return False
        left_start, left_end = track_bounds[left]
        right_start, right_end = track_bounds[right]
        return left_start <= right_end and right_start <= left_end

    proposals = []
    for key, state in states.items():
        if (state.name is not None or state.number is not None or state.team is None or
                state.feature_sum is None or state.observations < min_observations or
                state.team_observations < min_team_observations or
                len(state.team_scores) != 1):
            continue
        scores = photo_prototypes @ F.normalize(state.feature_sum, dim=0)
        top = torch.topk(scores, min(2, len(scores)))
        score = float(top.values[0])
        margin = (float(top.values[0] - top.values[1])
                  if len(top.values) > 1 else float("inf"))
        name = identities[int(top.indices[0])]
        if (cues.teams.get(name) == state.team and score >= min_similarity and
                margin >= min_margin):
            proposals.append((score, margin, key, state, name))

    adapted = 0
    for score, margin, key, state, name in sorted(
            proposals, key=lambda row: (row[0], row[1]), reverse=True):
        if any(overlaps(key, other) for other in reserved[name]):
            continue
        state.name = name
        state.name_score = score
        state.name_margin = margin
        state.name_source = "long_photo"
        reserved[name].append(key)
        adapted += 1
    return adapted


def adapt_goalkeeper_kit_tracks(states, cues, identities, photo_prototypes,
                                track_bounds=None, min_observations=3,
                                min_similarity=0.8):
    """Link goalkeeper fragments to cross-shot long-photo anchors by kit hue.

    The photo winner is used only as an independent role check: its roster
    number must be 1. The accepted identity always comes from a finalized,
    team-consistent long-photo anchor rather than the unreliable photo winner.
    """
    anchors = []
    reserved = defaultdict(list)
    for key, state in states.items():
        if state.name is not None:
            reserved[state.name].append(key)
        if (state.name_source == "long_photo" and state.name is not None and
                cues.roster_numbers.get(state.name) == 1 and
                state.role_kit_descriptor is not None):
            anchors.append((key, state.name, state.team, state.role_kit_descriptor))

    def same_shot(left, right):
        return (isinstance(left, tuple) and isinstance(right, tuple) and
                left[0] == right[0])

    def overlaps(left, right):
        if track_bounds is None or left not in track_bounds or right not in track_bounds:
            return False
        if (isinstance(left, tuple) and isinstance(right, tuple) and
                left[0] != right[0]):
            return False
        left_start, left_end = track_bounds[left]
        right_start, right_end = track_bounds[right]
        return left_start <= right_end and right_start <= left_end

    proposals = []
    for key, state in states.items():
        descriptor = state.role_kit_descriptor
        if (state.name is not None or state.number is not None or
                state.feature_sum is None or descriptor is None or
                state.role_kit_observations < min_observations):
            continue
        photo_scores = photo_prototypes @ F.normalize(state.feature_sum, dim=0)
        photo_score, photo_index = torch.max(photo_scores, dim=0)
        photo_winner = identities[int(photo_index)]
        if cues.roster_numbers.get(photo_winner) != 1:
            continue
        for anchor_key, name, team, anchor_descriptor in anchors:
            if same_shot(key, anchor_key) or (state.team is not None and state.team != team):
                continue
            similarity = float(descriptor @ anchor_descriptor)
            if similarity >= min_similarity:
                proposals.append((float(photo_score), similarity, key, state, name))

    adapted = 0
    for photo_score, similarity, key, state, name in sorted(
            proposals, key=lambda row: (row[0], row[1]), reverse=True):
        if state.name is not None or any(overlaps(key, other) for other in reserved[name]):
            continue
        state.name = name
        state.name_score = similarity
        state.name_margin = None
        state.name_source = "goalkeeper_kit"
        reserved[name].append(key)
        adapted += 1
    return adapted


def adapt_number_anchor_tracks(states, cues, track_bounds=None,
                               min_votes=2, min_score=0.15, min_margin=0.06,
                               strong_score=0.18, strong_margin=0.1):
    """Recover a team-unique number from repeated trained text-anchor scores."""
    reserved = defaultdict(list)
    verified = set()
    for key, state in states.items():
        if state.name is not None:
            reserved[state.name].append(key)
        if (state.name is not None and state.number is not None and state.team is not None and
                cues.roster_numbers.get(state.name) == state.number and
                cues.teams.get(state.name) == state.team):
            verified.add((state.team, state.number))

    def overlaps(left, right):
        if track_bounds is None or left not in track_bounds or right not in track_bounds:
            return False
        if (isinstance(left, tuple) and isinstance(right, tuple) and left[0] != right[0]):
            return False
        left_start, left_end = track_bounds[left]
        right_start, right_end = track_bounds[right]
        return left_start <= right_end and right_start <= left_end

    proposals = []
    for key, state in states.items():
        if (state.name is not None or state.number is not None or state.team is None or
                not state.number_anchor_observations):
            continue
        number_names = defaultdict(list)
        for name, team in cues.teams.items():
            if team == state.team and name in cues.roster_numbers:
                number_names[cues.roster_numbers[name]].append(name)
        candidate_numbers = sorted(number for number, names in number_names.items()
                                   if len(names) == 1)
        if len(candidate_numbers) < 2:
            continue
        rows = []
        for scores in state.number_anchor_observations:
            ranked = sorted(((float(scores[number]), number)
                             for number in candidate_numbers), reverse=True)
            rows.append((ranked[0][1], ranked[0][0], ranked[0][0] - ranked[1][0]))
        mean_scores = torch.stack(state.number_anchor_observations).mean(dim=0)
        mean_ranked = sorted(((float(mean_scores[number]), number)
                              for number in candidate_numbers), reverse=True)
        candidate = mean_ranked[0][1]
        supporting = [row for row in rows
                      if row[0] == candidate and row[1] >= min_score and row[2] >= min_margin]
        strong = [row for row in supporting
                  if row[1] >= strong_score and row[2] >= strong_margin]
        strongest = max(strong, key=lambda row: row[1:]) if strong else None
        diagnostic = strongest or (max(supporting, key=lambda row: row[1:])
                                   if supporting else None)
        state.number_anchor_candidate = candidate
        state.number_anchor_votes = len(supporting)
        state.number_anchor_score = diagnostic[1] if diagnostic is not None else None
        state.number_anchor_margin = diagnostic[2] if diagnostic is not None else None
        if ((state.team, candidate) in verified and
                len(supporting) >= min_votes and strong):
            name = number_names[candidate][0]
            proposals.append((len(supporting), strongest[1], strongest[2], key, state, name))

    adapted = 0
    for votes, score, margin, key, state, name in sorted(
            proposals, key=lambda row: row[:3], reverse=True):
        if any(overlaps(key, other) for other in reserved[name]):
            continue
        state.name = name
        state.name_score = score
        state.name_margin = margin
        state.name_source = "number_anchor"
        reserved[name].append(key)
        adapted += 1
    return adapted


class ShotCutDetector:
    def __init__(self, threshold=0.18, min_gap=8, fast=False):
        self.threshold = threshold
        self.min_gap = min_gap
        self.interpolation = cv2.INTER_LINEAR if fast else cv2.INTER_AREA
        self.previous = None
        self.last_cut = -min_gap

    def update(self, frame, frame_index):
        small = cv2.resize(frame, (96, 54), interpolation=self.interpolation)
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


def tracking_settings(args):
    """Fingerprint settings that must match between blind review and inference."""
    from importlib.metadata import PackageNotFoundError, version

    detector = getattr(args, "detector", None)
    detector_path = Path(detector) if detector is not None else None
    try:
        ultralytics_version = version("ultralytics")
    except PackageNotFoundError:
        ultralytics_version = None
    settings = {
        "tracker": str(getattr(args, "tracker", "botsort.yaml")),
        "ultralytics_version": ultralytics_version,
        "detector_sha256": (digest_file(detector_path)
                            if detector_path is not None and detector_path.is_file() else None),
        "person_class": int(getattr(args, "person_class", 0)),
        "confidence": float(getattr(args, "conf", 0.15)),
        "image_size": int(getattr(args, "imgsz", 640)),
        "cut_detection": not bool(getattr(args, "no_cut_detection", False)),
        "cut_threshold": float(getattr(args, "cut_threshold", 0.18)),
        "cut_min_gap": int(getattr(args, "cut_min_gap", 8)),
    }
    detector_batch_size = int(getattr(args, "detector_batch_size", 1))
    if detector_batch_size != 1:
        settings["detector_batch_size"] = detector_batch_size
    if bool(getattr(args, "fast_cut_detection", False)):
        settings["fast_cut_detection"] = True
    return settings


def tracked_frame_results(capture, detector, args, cut_detector):
    """Batch detector inference and transfers while preserving sequential tracker updates."""
    read_count = 0
    pending = None
    batch_size = getattr(args, "detector_batch_size", 1)
    while pending is not None or args.max_frames == 0 or read_count < args.max_frames:
        batch = []
        if pending is not None:
            batch.append(pending)
            pending = None
        while len(batch) < batch_size and (args.max_frames == 0 or read_count < args.max_frames):
            ok, frame = capture.read()
            if not ok:
                break
            frame_index = read_count
            read_count += 1
            cut = not args.no_cut_detection and cut_detector.update(frame, frame_index)
            if cut and batch:
                pending = (frame, True)
                break
            batch.append((frame, cut))
        if not batch:
            break
        if batch[0][1]:
            reset_tracker(detector)
        source = batch[0][0] if len(batch) == 1 else [row[0] for row in batch]
        results = track_detector_results(detector, source, args)
        if not isinstance(results, list):
            results = list(results)
        if len(results) != len(batch):
            raise ValueError("Detector returned a different number of results than input frames")
        rows_by_frame = tracked_box_rows(results)
        for (frame, cut), rows in zip(batch, rows_by_frame):
            yield frame, cut, rows


def track_detector_results(detector, source, args):
    """Run tracking, optionally moving one reduced prediction batch to CPU for NMS."""
    kwargs = {
        "persist": True,
        "tracker": args.tracker,
        "classes": [args.person_class],
        "conf": args.conf,
        "imgsz": args.imgsz,
        "device": args.device,
        "verbose": False,
    }
    if not getattr(args, "detector_cpu_nms", False):
        return detector.track(source, **kwargs)

    # Ultralytics' MPS NMS performs several fine-grained synchronizations. A single
    # box-and-person-score transfer followed by equivalent one-class CPU NMS is faster
    # on the profiled Apple device. Patch only for the duration of this synchronous call.
    from ultralytics.utils import nms

    original = nms.non_max_suppression

    def cpu_non_max_suppression(prediction, *positional, **keywords):
        prediction = prediction[0] if isinstance(prediction, (list, tuple)) else prediction
        positional = list(positional)
        end2end = keywords.get("end2end", False)
        selected_classes = positional[2] if len(positional) > 2 else keywords.get("classes")
        if (not end2end and prediction.shape[-1] != 6 and
                selected_classes == [args.person_class]):
            original_nc = keywords.get("nc", 0)
            original_nc = original_nc or prediction.shape[1] - 4
            extra = prediction[:, 4 + original_nc:]
            prediction = torch.cat((
                prediction[:, :4],
                prediction[:, 4 + args.person_class:5 + args.person_class],
                extra,
            ), dim=1)
            if len(positional) > 2:
                positional[2] = None
            else:
                keywords["classes"] = None
            keywords["nc"] = 1
        output = original(prediction.cpu(), *positional, **keywords)
        if args.person_class and selected_classes == [args.person_class]:
            rows = output[0] if isinstance(output, tuple) else output
            for row in rows:
                row[:, 5] = args.person_class
        return output

    nms.non_max_suppression = cpu_non_max_suppression
    try:
        return detector.track(source, **kwargs)
    finally:
        nms.non_max_suppression = original


def tracked_box_rows(results):
    """Transfer boxes and IDs to CPU once for a complete detector microbatch."""
    tensors = []
    lengths = []
    for result in results:
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            lengths.append(0)
            continue
        rows = torch.cat((boxes.xyxy, boxes.id[:, None]), dim=1)
        lengths.append(len(rows))
        if len(rows):
            tensors.append(rows)
    if not tensors:
        combined = []
    else:
        merged = tensors[0] if len(tensors) == 1 else torch.cat(tensors)
        combined = merged.int().cpu().tolist()
    output = []
    start = 0
    for length in lengths:
        output.append([(row[:4], row[4]) for row in combined[start:start + length]])
        start += length
    return output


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
                                args.roster_numbers, args.photo_weight,
                                getattr(args, "local_feature_weight", 0.0),
                                getattr(args, "reid_mps_fp16", False),
                                getattr(args, "reid_batch_size", 8),
                                getattr(args, "roster_cache", None))
    cues = None
    if getattr(args, "ocr_numbers", False) or getattr(args, "lineup", None):
        from .optional_cues import OptionalCues

        cues = OptionalCues(args, matcher.identities, number_reader)
    face_cue = None
    if getattr(args, "adapt_face_cues", False):
        from .face_cue import FaceCue

        face_cue = FaceCue(args.face_detector_model, args.face_recognizer_model,
                           args.roster, matcher.identities)
    number_anchor_features = None
    if getattr(args, "adapt_number_anchors", False):
        from .numbers import load as load_number_anchors

        if matcher.model.number_adapter is None:
            raise ValueError("Number-anchor adaptation needs a trained number adapter")
        with torch.inference_mode():
            number_anchor_features = matcher.model.number_adapter(
                load_number_anchors(matcher.device)).float().cpu()

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    preview = None
    label_delay = getattr(args, "label_delay_frames", 0)
    finalize_labels = getattr(args, "finalize_track_labels", False)
    if not 0 <= label_delay <= getattr(args, "track_ttl", 60):
        capture.release()
        raise ValueError("Label delay must be between zero and the track TTL")
    if label_delay and finalize_labels:
        capture.release()
        raise ValueError("Choose delayed labels or finalized track labels, not both")
    if (getattr(args, "adapt_video_prototypes", False) and
            (not finalize_labels or cues is None or not getattr(cues, "kits", {}))):
        capture.release()
        raise ValueError("Video-prototype adaptation needs finalized labels and a manual lineup")
    if (label_delay or finalize_labels) and getattr(args, "preview", False):
        capture.release()
        raise ValueError("Deferred labels are only supported for saved video, not live preview")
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
    writer = create_video_writer(
        args.output, fps, width, height, getattr(args, "video_writer", "opencv"))
    if not writer.isOpened():
        capture.release()
        if preview is not None:
            preview.close()
        raise ValueError(f"Could not create output video: {args.output}")

    states = {}
    cut_detector = ShotCutDetector(
        args.cut_threshold, args.cut_min_gap,
        getattr(args, "fast_cut_detection", False))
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
    appearance_reset_events = []
    team_switch_resets = 0
    team_switch_reset_events = []
    team_switch_checks = 0
    quarantined_appearance_observations = 0
    raw_duplicate_name_frames = 0
    displayed_duplicate_name_frames = 0
    suppressed_duplicate_assignments = 0
    preview_stopped = False
    preview_start = None
    pending_frames = deque()
    frame_tracks = []
    final_states = {}
    adapted_video_prototype_ids = 0
    adapted_long_photo_ids = 0
    adapted_goalkeeper_kit_ids = 0
    adapted_face_ids = 0
    adapted_face_alias_ids = 0
    adapted_number_anchor_ids = 0
    reid_crops = 0
    reid_skipped_crops = 0
    reid_quality_skipped_crops = 0
    frames = 0
    start_time = time.perf_counter()

    def render_and_record(render_frame, visible_rows, label_states, label_shot):
        nonlocal raw_duplicate_name_frames, displayed_duplicate_name_frames
        nonlocal suppressed_duplicate_assignments
        raw_names = Counter(label_states[track_id].name for track_id, _ in visible_rows
                            if label_states[track_id].name is not None)
        if any(count > 1 for count in raw_names.values()):
            raw_duplicate_name_frames += 1
        frame_labels, suppressed = visible_labels(
            label_states, [track_id for track_id, _ in visible_rows],
            getattr(args, "unique_visible_names", False))
        displayed_names = Counter(label for label in frame_labels.values()
                                  if label != "Unknown")
        if any(count > 1 for count in displayed_names.values()):
            displayed_duplicate_name_frames += 1
        suppressed_duplicate_assignments += suppressed
        for track_id, box in visible_rows:
            key = (label_shot, track_id)
            label = frame_labels[track_id]
            displayed[key][label] += 1
            if label != "Unknown":
                if key in last_named and last_named[key] != label:
                    name_switches[key] += 1
                last_named[key] = label
            draw_player(render_frame, box, label)
            if label_states[track_id].name is not None:
                named_ids.add(key)
        return render_frame

    def flush_pending():
        while pending_frames:
            buffered_frame, buffered_visible, buffered_shot = pending_frames.popleft()
            writer.write(render_and_record(
                buffered_frame, buffered_visible, states, buffered_shot))

    try:
        for frame, shot_cut, tracked_rows in tracked_frame_results(
                capture, detector, args, cut_detector):
            if shot_cut:
                flush_pending()
                if finalize_labels:
                    final_states.update({
                        (shot_index, track_id): copy.deepcopy(state)
                        for track_id, state in states.items()
                    })
                states.clear()
                if cues is not None:
                    cues.reset()
                shot_index += 1
                shot_start = frames
                cut_frames.append(frames)
            visible = []
            crops = []
            sampled_ids = []
            cue_only_crops = []
            cue_only_ids = []
            kit_observed_ids = set()
            if tracked_rows:
                for coordinates, track_id in tracked_rows:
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
                    sample_offset = frames - shot_start
                    if sample_offset % args.sample_every == 0:
                        crop = None
                        forced_identity_refresh = False
                        if (getattr(args, "team_switch_reset", False) and
                                min(x2 - x1, y2 - y1) >=
                                getattr(args, "team_switch_min_crop_side", 20)):
                            crop = frame[y1:y2, x1:x2]
                            team_switch_checks += 1
                            event = cues.detect_team_switch(
                                state, crop,
                                getattr(args, "team_switch_min_score", 0.15),
                                getattr(args, "team_switch_min_ratio", 1.5),
                                getattr(args, "team_switch_min_observations", 2))
                            if event is not None:
                                state.reset_identity_evidence()
                                state.last_feature = None
                                cues.forget(track_id)
                                team_switch_resets += 1
                                team_switch_reset_events.append({
                                    "shot": shot_index, "track_id": track_id,
                                    "frame": frames, **event,
                                })
                                forced_identity_refresh = True
                            cues.observe_kit(state, crop)
                            kit_observed_ids.add(track_id)
                        named_interval = getattr(args, "named_sample_every", 0)
                        confirmed_name = (state.name is not None and
                                          (cues is None or not cues.read_numbers or
                                           state.number is not None))
                        named_min_side = getattr(args, "named_min_crop_side", 0)
                        required_side = (named_min_side
                                         if confirmed_name and named_min_side
                                         else args.min_crop_side)
                        if (not forced_identity_refresh and
                                min(x2 - x1, y2 - y1) < required_side):
                            reid_quality_skipped_crops += 1
                            continue
                        if (not forced_identity_refresh and named_interval and confirmed_name and
                                sample_offset % named_interval != 0):
                            reid_skipped_crops += 1
                            continue
                        if crop is None:
                            crop = frame[y1:y2, x1:x2]
                        pending_interval = getattr(
                            args, "number_pending_reid_sample_every", 0)
                        number_pending = (
                            cues is not None and cues.read_numbers and
                            cues.require_ocr_number and state.number is None)
                        pending_phase = (sample_offset % pending_interval
                                         if pending_interval else 0)
                        pending_identity_check = (
                            pending_phase == 0 or
                            pending_phase + args.sample_every >= pending_interval)
                        if (not forced_identity_refresh and pending_interval and
                                number_pending and
                                state.observations >= args.min_observations and
                                not pending_identity_check):
                            cue_only_crops.append(crop)
                            cue_only_ids.append(track_id)
                            reid_skipped_crops += 1
                            continue
                        crops.append(crop)
                        sampled_ids.append(track_id)
            cues_observed_ids = set()
            if cue_only_crops:
                # Continue number/team observations at the ordinary cadence even when
                # appearance encoding is deferred.  If this observation confirms a
                # number, promote its crop into the current ReID batch so naming is not
                # delayed until the next coarse-cadence frame.
                cues.observe_crops(
                    states, cue_only_ids, cue_only_crops, shot_index)
                cues_observed_ids.update(cue_only_ids)
                for track_id, crop in zip(cue_only_ids, cue_only_crops):
                    if states[track_id].number is not None:
                        crops.append(crop)
                        sampled_ids.append(track_id)
                        reid_skipped_crops -= 1
            if crops:
                reid_crops += len(crops)
                features = matcher.encode_crops(crops)
                accepted = []
                for track_id, feature, crop in zip(sampled_ids, features, crops):
                    state = states[track_id]
                    if state.check_appearance(
                            feature, getattr(args, "appearance_threshold", 0.35), frame=frames):
                        appearance_resets += 1
                        appearance_reset_events.append({
                            "shot": shot_index,
                            "track_id": track_id,
                            **state.appearance_reset_events[-1],
                        })
                        if cues is not None:
                            cues.forget(track_id)
                    if state.appearance_stable:
                        accepted.append((track_id, feature, crop))
                    else:
                        quarantined_appearance_observations += 1
                if cues is not None:
                    for track_id, _, crop in accepted:
                        if track_id not in kit_observed_ids:
                            cues.observe_kit(states[track_id], crop)
                    cue_rows = [row for row in accepted
                                if row[0] not in cues_observed_ids]
                    if cue_rows:
                        cues.observe_crops(
                            states, [row[0] for row in cue_rows],
                            [row[2] for row in cue_rows], shot_index)
                if getattr(args, "adapt_goalkeeper_kits", False):
                    from .team_color import role_kit_descriptor

                    for track_id, _, crop in accepted:
                        states[track_id].observe_role_kit(role_kit_descriptor(crop))
                if face_cue is not None:
                    for track_id, _, crop in accepted:
                        state = states[track_id]
                        if state.name is None and state.number is None and state.team is not None:
                            observation = face_cue.observe(crop)
                            if observation is not None:
                                state.face_observations.append(observation)
                if number_anchor_features is not None:
                    for track_id, feature, _ in accepted:
                        state = states[track_id]
                        if state.name is None and state.number is None and state.team is not None:
                            state.number_anchor_observations.append(
                                number_anchor_features @ F.normalize(feature, dim=0))
                for track_id, feature, _ in accepted:
                    state = states[track_id]
                    candidates, prototypes = (cues.candidates(state, matcher) if cues is not None
                                              else (None, matcher.prototypes))
                    state.observe(feature, matcher.identities, prototypes,
                                             required_observations(
                                                 state, candidates, args.min_observations,
                                                 bool(cues is not None and
                                                      getattr(cues, "kits", {}))),
                                             args.min_margin,
                                             args.min_similarity, candidates,
                                             getattr(args, "min_agree", 1),
                                             matcher.number_margin_weight(
                                                 feature,
                                                 getattr(args, "number_margin_weight_beta", 0.0))
                                             if hasattr(matcher, "number_margin_weight") else 1.0)
            if finalize_labels:
                frame_tracks.append((shot_index, list(visible)))
            elif label_delay:
                pending_frames.append((frame.copy(), list(visible), shot_index))
                if len(pending_frames) > label_delay:
                    buffered_frame, buffered_visible, buffered_shot = pending_frames.popleft()
                    writer.write(render_and_record(
                        buffered_frame, buffered_visible, states, buffered_shot))
            else:
                writer.write(render_and_record(frame, visible, states, shot_index))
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
                    if finalize_labels:
                        final_states[(shot_index, track_id)] = copy.deepcopy(states[track_id])
                    del states[track_id]
    finally:
        capture.release()
        if finalize_labels:
            final_states.update({
                (shot_index, track_id): copy.deepcopy(state)
                for track_id, state in states.items()
            })
            if getattr(args, "adapt_video_prototypes", False):
                adapted_video_prototype_ids = adapt_video_prototypes(
                    final_states, cues, track_bounds,
                    getattr(args, "video_prototype_min_similarity", 0.85),
                    getattr(args, "video_prototype_min_margin", 0.02))
            if getattr(args, "adapt_long_photo_tracks", False):
                adapted_long_photo_ids = adapt_long_photo_tracks(
                    final_states, cues, matcher.identities, matcher.photo_prototypes,
                    track_bounds,
                    getattr(args, "long_photo_min_observations", 20),
                    getattr(args, "long_photo_min_team_observations", 10),
                    getattr(args, "long_photo_min_similarity", 0.55),
                    getattr(args, "long_photo_min_margin", 0.005))
            if getattr(args, "adapt_goalkeeper_kits", False):
                adapted_goalkeeper_kit_ids = adapt_goalkeeper_kit_tracks(
                    final_states, cues, matcher.identities, matcher.photo_prototypes,
                    track_bounds,
                    getattr(args, "goalkeeper_kit_min_observations", 3),
                    getattr(args, "goalkeeper_kit_min_similarity", 0.8))
            if face_cue is not None:
                from .face_cue import adapt_face_tracks

                adapted_face_ids = adapt_face_tracks(
                    final_states, cues, face_cue, track_bounds,
                    getattr(args, "face_min_detection", 0.85),
                    getattr(args, "face_min_similarity", 0.35),
                    getattr(args, "face_min_margin", 0.1))
            if number_anchor_features is not None:
                adapted_number_anchor_ids = adapt_number_anchor_tracks(
                    final_states, cues, track_bounds,
                    getattr(args, "number_anchor_min_votes", 2),
                    getattr(args, "number_anchor_min_score", 0.15),
                    getattr(args, "number_anchor_min_margin", 0.06),
                    getattr(args, "number_anchor_strong_score", 0.18),
                    getattr(args, "number_anchor_strong_margin", 0.1))
            if getattr(args, "adapt_face_aliases", False):
                from .face_cue import adapt_face_alias_tracks

                adapted_face_alias_ids = adapt_face_alias_tracks(
                    final_states, cues, track_bounds)
            render_capture = cv2.VideoCapture(str(args.video))
            if not render_capture.isOpened():
                writer.release()
                raise ValueError(f"Could not reopen video for finalized labels: {args.video}")
            try:
                for buffered_shot, buffered_visible in frame_tracks:
                    ok, buffered_frame = render_capture.read()
                    if not ok:
                        raise ValueError("Could not reread every frame for finalized labels")
                    label_states = {
                        track_id: final_states[(buffered_shot, track_id)]
                        for track_id, _ in buffered_visible
                    }
                    writer.write(render_and_record(
                        buffered_frame, buffered_visible, label_states, buffered_shot))
            finally:
                render_capture.release()
        else:
            flush_pending()
        writer.release()
        if preview is not None:
            preview.close()
    elapsed = time.perf_counter() - start_time
    final_diagnostics = {}
    if finalize_labels:
        for key, state in final_states.items():
            diagnostic = {
                "confirmed_number": state.number,
                "number_votes": {str(number): count
                                 for number, count in sorted(state.number_votes.items())},
                "observations": state.observations,
                "final_name_score": state.name_score,
                "final_name_margin": state.name_margin,
                "final_name_source": state.name_source,
                "confirmed_team": state.team,
                "team_scores": {team: float(score)
                                for team, score in sorted(state.team_scores.items())},
                "team_observations": state.team_observations,
                "video_candidate": state.video_candidate,
                "video_candidate_score": state.video_candidate_score,
                "video_candidate_margin": state.video_candidate_margin,
                "role_kit_observations": state.role_kit_observations,
                "appearance_reset_events": state.appearance_reset_events,
                "face_observations": len(state.face_observations),
                "face_candidate": state.face_candidate,
                "face_candidate_score": state.face_candidate_score,
                "face_candidate_margin": state.face_candidate_margin,
                "face_detection_score": state.face_detection_score,
                "fallback_name": state.fallback_name,
                "fallback_score": state.fallback_score,
                "fallback_margin": state.fallback_margin,
                "fallback_source": state.fallback_source,
                "number_anchor_observations": len(state.number_anchor_observations),
                "number_anchor_candidate": state.number_anchor_candidate,
                "number_anchor_votes": state.number_anchor_votes,
                "number_anchor_score": state.number_anchor_score,
                "number_anchor_margin": state.number_anchor_margin,
            }
            if state.feature_sum is not None and hasattr(matcher, "photo_prototypes"):
                scores = matcher.photo_prototypes @ F.normalize(state.feature_sum, dim=0)
                top = torch.topk(scores, min(2, len(scores)))
                diagnostic.update({
                    "appearance_candidate": matcher.identities[int(top.indices[0])],
                    "appearance_score": float(top.values[0]),
                    "appearance_margin": (float(top.values[0] - top.values[1])
                                          if len(top.values) > 1 else float("inf")),
                })
            if state.number_soft_evidence:
                ranked = state.number_soft_evidence.most_common(2)
                runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
                diagnostic.update({
                    "soft_number_candidate": ranked[0][0],
                    "soft_number_margin": float(ranked[0][1] - runner_up),
                })
            final_diagnostics[key] = diagnostic
    predictions_path = getattr(args, "predictions", None)
    if predictions_path is not None:
        payload = {
            "video_sha256": digest_file(args.video),
            "frames_processed": frames,
            "tracking_settings": tracking_settings(args),
            "preview_stopped": preview_stopped,
            "processing_fps": frames / max(elapsed, 1e-6),
            "video_writer": getattr(args, "video_writer", "opencv"),
            "reid_mps_fp16": getattr(args, "reid_mps_fp16", False),
            "reid_batch_size": getattr(args, "reid_batch_size", 8),
            "number_pending_reid_sample_every": getattr(
                args, "number_pending_reid_sample_every", 0),
            "roster_cache_hit": getattr(matcher, "roster_cache_hit", False),
            "detector_batch_size": getattr(args, "detector_batch_size", 1),
            "detector_cpu_nms": getattr(args, "detector_cpu_nms", False),
            "reid_crops": reid_crops,
            "reid_skipped_crops": reid_skipped_crops,
            "reid_quality_skipped_crops": reid_quality_skipped_crops,
            "unique_visible_names": getattr(args, "unique_visible_names", False),
            "number_margin_weight_beta": getattr(args, "number_margin_weight_beta", 0.0),
            "jnr_soft_confirm_margin": getattr(args, "jnr_soft_confirm_margin", None),
            "jnr_multiview": getattr(args, "jnr_multiview", False),
            "stop_number_reader_after_confirmation": getattr(
                args, "stop_number_reader_after_confirmation", False),
            "number_reader_crops": (cues.number_reader_crops
                                    if cues is not None and cues.read_numbers else 0),
            "number_reader_skipped_crops": (cues.number_reader_skipped_crops
                                            if cues is not None and cues.read_numbers else 0),
            "label_delay_frames": label_delay,
            "finalize_track_labels": finalize_labels,
            "adapted_video_prototype_ids": adapted_video_prototype_ids,
            "adapted_long_photo_ids": adapted_long_photo_ids,
            "adapted_goalkeeper_kit_ids": adapted_goalkeeper_kit_ids,
            "adapted_face_ids": adapted_face_ids,
            "adapted_face_alias_ids": adapted_face_alias_ids,
            "adapted_number_anchor_ids": adapted_number_anchor_ids,
            "face_cue": ({
                "opencv_version": cv2.__version__,
                "detector_sha256": digest_file(args.face_detector_model),
                "recognizer_sha256": digest_file(args.face_recognizer_model),
                "min_detection": getattr(args, "face_min_detection", 0.85),
                "min_similarity": getattr(args, "face_min_similarity", 0.35),
                "min_margin": getattr(args, "face_min_margin", 0.1),
            } if face_cue is not None else None),
            "number_anchor_cue": ({
                "min_votes": getattr(args, "number_anchor_min_votes", 2),
                "min_score": getattr(args, "number_anchor_min_score", 0.15),
                "min_margin": getattr(args, "number_anchor_min_margin", 0.06),
                "strong_score": getattr(args, "number_anchor_strong_score", 0.18),
                "strong_margin": getattr(args, "number_anchor_strong_margin", 0.1),
            } if number_anchor_features is not None else None),
            "appearance_resets": appearance_resets,
            "appearance_reset_events": appearance_reset_events,
            "team_switch_resets": team_switch_resets,
            "team_switch_checks": team_switch_checks,
            "team_switch_reset_events": team_switch_reset_events,
            "quarantined_appearance_observations": quarantined_appearance_observations,
            "raw_duplicate_name_frames": raw_duplicate_name_frames,
            "displayed_duplicate_name_frames": displayed_duplicate_name_frames,
            "suppressed_duplicate_assignments": suppressed_duplicate_assignments,
            "tracks": [
                {"shot": shot, "track_id": track_id,
                 "first_frame": track_bounds[(shot, track_id)][0],
                 "last_frame": track_bounds[(shot, track_id)][1],
                 "displayed": dict(displayed[(shot, track_id)]),
                 "name_switches": name_switches[(shot, track_id)],
                 **final_diagnostics.get((shot, track_id), {})}
                for shot, track_id in sorted(displayed)
            ],
        }
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {frames} frames to {args.output} in {elapsed:.1f}s "
          f"({frames / max(elapsed, 1e-6):.2f} fps); "
          f"tracked IDs: {len(tracked_ids)}, named IDs: {len(named_ids)}, "
          f"shot cuts: {cut_frames}, appearance resets: {appearance_resets}, "
          f"team-switch resets: {team_switch_resets}, checks: {team_switch_checks}, "
          f"quarantined appearance observations: {quarantined_appearance_observations}, "
          f"raw duplicate-name frames: {raw_duplicate_name_frames}, "
          f"displayed duplicate-name frames: {displayed_duplicate_name_frames}, "
          f"suppressed duplicate assignments: {suppressed_duplicate_assignments}, "
          f"long-photo adapted IDs: {adapted_long_photo_ids}, "
          f"goalkeeper-kit adapted IDs: {adapted_goalkeeper_kit_ids}, "
          f"face adapted IDs: {adapted_face_ids}, "
          f"face alias IDs: {adapted_face_alias_ids}, "
          f"number-anchor adapted IDs: {adapted_number_anchor_ids}, "
          f"ReID crops: {reid_crops}, cadence-skipped: {reid_skipped_crops}, "
          f"quality-skipped: {reid_quality_skipped_crops}, "
          f"evidence revocations: {cues.evidence_revocations if cues is not None else 0}"
          + (", preview stopped early" if preview_stopped else "")
          + (f", number-reader crops: {cues.number_reader_crops}, "
             f"skipped: {cues.number_reader_skipped_crops}, "
             f"OCR reads: {cues.ocr_reads}, OCR-confirmed IDs: {len(cues.ocr_confirmed)}"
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
    parser.add_argument("--video-writer",
                        choices=("opencv", "ffmpeg-x264", "ffmpeg-x264-async",
                                 "ffmpeg-x264-null"),
                        default="opencv",
                        help="Output encoder; async overlaps the optional ultrafast x264 CLI; "
                             "null benchmarks the async encoder without storing an MP4")
    parser.add_argument("--predictions", type=Path,
                        help="Write per-track displayed names for later blind evaluation")
    parser.add_argument("--preview", action="store_true",
                        help="Show annotated frames while processing; Q, Esc or close stops early")
    parser.add_argument("--preview-max-width", type=int, default=1280,
                        help="Maximum display width; saved MP4 retains the source resolution")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reid-mps-fp16", action="store_true",
                        help="Use FP16 autocast for roster and video ReID encoding on Apple MPS")
    parser.add_argument("--reid-batch-size", type=int, default=8,
                        help="Maximum roster/video crops per ReID model call")
    parser.add_argument("--roster-cache", type=Path,
                        help="Optional fingerprinted cache for fixed roster photo prototypes")
    parser.add_argument("--detector-batch-size", type=int, default=1,
                        help="Batch detector inference; tracking still updates frame by frame")
    parser.add_argument("--detector-cpu-nms", action="store_true",
                        help="Transfer each detector prediction batch once and run identical NMS "
                             "on CPU; an opt-in Apple-MPS performance setting")
    parser.add_argument("--tracker", default="botsort.yaml")
    parser.add_argument("--person-class", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fast-cut-detection", action="store_true",
                        help="Use fast linear 96x54 cut previews instead of area averaging; "
                             "validate cut boundaries on each video source")
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--named-sample-every", type=int, default=0,
                        help="After a track is named, sample ReID at this coarser interval; 0 disables")
    parser.add_argument("--number-pending-reid-sample-every", type=int, default=0,
                        help="After enough appearance observations, run two adjacent ReID checks "
                             "per coarse interval while a required shirt number is pending; "
                             "number cues keep the ordinary cadence and a new confirmation "
                             "triggers immediate ReID")
    parser.add_argument("--local-feature-weight", type=float, default=0.0,
                        help="Blend upper-body features into global ReID features; pure-ReID validation setting is 0.4")
    parser.add_argument("--min-observations", type=int, default=3)
    parser.add_argument("--min-agree", type=int, default=1,
                        help="Required agreeing crop predictions among the last five samples")
    parser.add_argument("--unique-visible-names", action="store_true",
                        help="Display each identity on at most one simultaneously visible track")
    parser.add_argument("--min-margin", type=float, default=0.05)
    parser.add_argument("--min-similarity", type=float,
                        help="Optional cosine-similarity gate; calibrate on known and unknown tracks")
    parser.add_argument("--min-crop-side", type=int, default=20)
    parser.add_argument("--named-min-crop-side", type=int, default=0,
                        help="Use this stricter minimum crop side after identity confirmation; 0 disables")
    parser.add_argument("--appearance-threshold", type=float, default=0.35,
                        help="Reset a tracker ID after two consecutive feature changes below this cosine similarity")
    parser.add_argument("--team-switch-reset", action="store_true",
                        help="Reset immediate labels after repeated strong opposing-kit observations")
    parser.add_argument("--team-switch-min-score", type=float, default=0.15)
    parser.add_argument("--team-switch-min-ratio", type=float, default=1.5)
    parser.add_argument("--team-switch-min-observations", type=int, default=2)
    parser.add_argument("--team-switch-min-crop-side", type=int, default=20,
                        help="Minimum crop side for lightweight kit-switch checks")
    parser.add_argument("--track-ttl", type=int, default=60)
    parser.add_argument("--label-delay-frames", type=int, default=0,
                        help="Delay saved-video labels so later track evidence can backfill frames")
    parser.add_argument("--finalize-track-labels", action="store_true",
                        help="Render a second pass using each track's final saved-video label")
    parser.add_argument("--adapt-video-prototypes", action="store_true",
                        help="Adapt identity prototypes from number-verified finalized tracks")
    parser.add_argument("--video-prototype-min-similarity", type=float, default=0.85)
    parser.add_argument("--video-prototype-min-margin", type=float, default=0.02)
    parser.add_argument("--adapt-long-photo-tracks", action="store_true",
                        help="Name long finalized tracks when photo and manual-team cues agree")
    parser.add_argument("--long-photo-min-observations", type=int, default=20)
    parser.add_argument("--long-photo-min-team-observations", type=int, default=10)
    parser.add_argument("--long-photo-min-similarity", type=float, default=0.55)
    parser.add_argument("--long-photo-min-margin", type=float, default=0.005)
    parser.add_argument("--adapt-goalkeeper-kits", action="store_true",
                        help="Link finalized goalkeeper fragments to a long-photo anchor")
    parser.add_argument("--goalkeeper-kit-min-observations", type=int, default=3)
    parser.add_argument("--goalkeeper-kit-min-similarity", type=float, default=0.8)
    parser.add_argument("--adapt-face-cues", action="store_true",
                        help="Use optional YuNet/SFace close-up evidence on finalized tracks")
    parser.add_argument("--face-detector-model", type=Path)
    parser.add_argument("--face-recognizer-model", type=Path)
    parser.add_argument("--face-min-detection", type=float, default=0.85)
    parser.add_argument("--face-min-similarity", type=float, default=0.35)
    parser.add_argument("--face-min-margin", type=float, default=0.1)
    parser.add_argument("--adapt-face-aliases", action="store_true",
                        help="Use corroborated faces only to fill primary-track detection gaps")
    parser.add_argument("--adapt-number-anchors", action="store_true",
                        help="Use repeated trained number-text anchor evidence offline")
    parser.add_argument("--number-anchor-min-votes", type=int, default=2)
    parser.add_argument("--number-anchor-min-score", type=float, default=0.15)
    parser.add_argument("--number-anchor-min-margin", type=float, default=0.06)
    parser.add_argument("--number-anchor-strong-score", type=float, default=0.18)
    parser.add_argument("--number-anchor-strong-margin", type=float, default=0.1)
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
    if (args.sample_every < 1 or args.min_observations < 1 or
            not 1 <= args.min_agree <= 5 or args.min_crop_side < 1 or
            args.track_ttl < 1 or args.max_frames < 0 or args.detector_batch_size < 1):
        parser.error("Sampling, crop size, TTL, and detector batch size must be positive; "
                     "max-frames must be nonnegative")
    if args.preview and args.detector_batch_size != 1:
        parser.error("Preview requires --detector-batch-size 1 for responsive stopping")
    if args.detector_cpu_nms and torch.device(args.device).type != "mps":
        parser.error("--detector-cpu-nms is currently supported only when --device is MPS")
    if (args.named_sample_every < 0 or
            (args.named_sample_every and
             (args.named_sample_every < args.sample_every or
              args.named_sample_every % args.sample_every))):
        parser.error("Named sampling must be 0 or a positive multiple of --sample-every")
    if (args.number_pending_reid_sample_every < 0 or
            (args.number_pending_reid_sample_every and
             (args.number_pending_reid_sample_every < args.sample_every or
              args.number_pending_reid_sample_every % args.sample_every))):
        parser.error("Pending-number ReID sampling must be 0 or a positive multiple of "
                     "--sample-every")
    if (args.number_pending_reid_sample_every and not args.require_ocr_number):
        parser.error("--number-pending-reid-sample-every requires --require-ocr-number")
    if (args.named_min_crop_side < 0 or
            (args.named_min_crop_side and
             args.named_min_crop_side < args.min_crop_side)):
        parser.error("Named minimum crop side must be 0 or at least --min-crop-side")
    if not 0 <= args.label_delay_frames <= args.track_ttl:
        parser.error("Label delay must be between zero and the track TTL")
    if args.label_delay_frames and args.finalize_track_labels:
        parser.error("Choose delayed labels or finalized track labels, not both")
    if args.team_switch_reset and (args.lineup is None or args.auto_team):
        parser.error("--team-switch-reset requires a manual lineup")
    if args.team_switch_reset and (args.label_delay_frames or args.finalize_track_labels):
        parser.error("--team-switch-reset currently requires immediate streaming labels")
    if args.adapt_video_prototypes and (not args.finalize_track_labels or
                                        args.lineup is None or args.auto_team):
        parser.error("--adapt-video-prototypes requires finalized labels and a manual lineup")
    if args.adapt_long_photo_tracks and (not args.finalize_track_labels or
                                         args.lineup is None or args.auto_team):
        parser.error("--adapt-long-photo-tracks requires finalized labels and a manual lineup")
    if args.adapt_goalkeeper_kits and not args.adapt_long_photo_tracks:
        parser.error("--adapt-goalkeeper-kits requires --adapt-long-photo-tracks")
    if args.adapt_face_cues and (not args.finalize_track_labels or
                                 args.lineup is None or args.auto_team):
        parser.error("--adapt-face-cues requires finalized labels and a manual lineup")
    if args.adapt_face_cues and (args.face_detector_model is None or
                                 args.face_recognizer_model is None):
        parser.error("--adapt-face-cues requires both face model paths")
    if args.adapt_face_aliases and (not args.adapt_face_cues or
                                    not args.adapt_video_prototypes):
        parser.error("--adapt-face-aliases requires face cues and video-prototype adaptation")
    for path in (args.face_detector_model, args.face_recognizer_model):
        if path is not None and not path.is_file():
            parser.error(f"Missing face model: {path}")
    if args.adapt_number_anchors and (not args.finalize_track_labels or
                                      args.lineup is None or args.auto_team or
                                      not args.ocr_numbers):
        parser.error("--adapt-number-anchors requires finalized labels, OCR numbers, and a manual lineup")
    if not 0 <= args.conf <= 1 or args.min_margin < 0:
        parser.error("Confidence must be in [0, 1] and min-margin must be nonnegative")
    if not 0 <= args.local_feature_weight <= 1:
        parser.error("Local-feature-weight must be in [0, 1]")
    if args.reid_mps_fp16 and torch.device(args.device).type != "mps":
        parser.error("--reid-mps-fp16 requires --device mps")
    if args.reid_batch_size < 1:
        parser.error("--reid-batch-size must be positive")
    if args.min_similarity is not None and not -1 <= args.min_similarity <= 1:
        parser.error("Min-similarity must be in [-1, 1]")
    if not -1 <= args.video_prototype_min_similarity <= 1:
        parser.error("Video-prototype similarity must be in [-1, 1]")
    if args.video_prototype_min_margin < 0:
        parser.error("Video-prototype margin must be nonnegative")
    if (args.long_photo_min_observations < 1 or
            args.long_photo_min_team_observations < 1):
        parser.error("Long-photo observation thresholds must be positive")
    if not -1 <= args.long_photo_min_similarity <= 1:
        parser.error("Long-photo similarity must be in [-1, 1]")
    if args.long_photo_min_margin < 0:
        parser.error("Long-photo margin must be nonnegative")
    if args.goalkeeper_kit_min_observations < 1:
        parser.error("Goalkeeper-kit observation threshold must be positive")
    if not -1 <= args.goalkeeper_kit_min_similarity <= 1:
        parser.error("Goalkeeper-kit similarity must be in [-1, 1]")
    if not 0 <= args.face_min_detection <= 1:
        parser.error("Face detection threshold must be in [0, 1]")
    if not -1 <= args.face_min_similarity <= 1 or args.face_min_margin < 0:
        parser.error("Face similarity must be in [-1, 1] and margin nonnegative")
    if args.number_anchor_min_votes < 1:
        parser.error("Number-anchor minimum votes must be positive")
    for value in (args.number_anchor_min_score, args.number_anchor_strong_score):
        if not -1 <= value <= 1:
            parser.error("Number-anchor similarity thresholds must be in [-1, 1]")
    if args.number_anchor_min_margin < 0 or args.number_anchor_strong_margin < 0:
        parser.error("Number-anchor margins must be nonnegative")
    if not -1 <= args.appearance_threshold <= 1:
        parser.error("Appearance threshold must be in [-1, 1]")
    if (not 0 <= args.team_switch_min_score <= 1 or
            args.team_switch_min_ratio <= 1 or
            args.team_switch_min_observations < 1 or
            args.team_switch_min_crop_side < 1):
        parser.error("Team-switch score must be in [0, 1], ratio above 1, and thresholds positive")
    if not 0 < args.cut_threshold <= 1 or args.cut_min_gap < 1:
        parser.error("Cut threshold must be in (0, 1] and cut-min-gap must be positive")
    torch.set_num_threads(4)
    run_video(args)


if __name__ == "__main__":
    main()
