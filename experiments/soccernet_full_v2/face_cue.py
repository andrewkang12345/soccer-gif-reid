"""Optional OpenCV YuNet/SFace cue for clear close-up track fragments."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from soccer_gif_reid.common import image_paths


class FaceCue:
    def __init__(self, detector_model, recognizer_model, roster, identities,
                 detection_threshold=0.55):
        self.detector = cv2.FaceDetectorYN.create(
            str(detector_model), "", (320, 320), detection_threshold, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_model), "")
        roster = Path(roster).resolve()
        features = defaultdict(list)
        for path in image_paths(roster):
            relative = path.relative_to(roster)
            if len(relative.parts) != 2:
                continue
            observation = self.observe(cv2.imread(str(path)), scales=(1, 2))
            if observation is not None:
                features[relative.parts[0]].append(observation[1])
        missing = sorted(set(identities) - set(features))
        if missing:
            raise ValueError(f"No roster face detected for: {missing}")
        self.prototypes = {
            name: self._normalize(np.mean(features[name], axis=0))
            for name in identities
        }

    @staticmethod
    def _normalize(feature):
        return feature / max(float(np.linalg.norm(feature)), 1e-8)

    def observe(self, crop, scales=(1,)):
        """Return the highest-confidence upper-body face across resize scales."""
        if crop is None or crop.size == 0:
            return None
        candidates = []
        for scale in scales:
            image = (cv2.resize(crop, None, fx=scale, fy=scale,
                                interpolation=cv2.INTER_CUBIC)
                     if scale != 1 else crop)
            height, width = image.shape[:2]
            self.detector.setInputSize((width, height))
            _, faces = self.detector.detect(image)
            if faces is None:
                continue
            for face in faces:
                x, y, face_width, face_height = face[:4]
                if y + face_height / 2 > height * 0.62:
                    continue
                try:
                    aligned = self.recognizer.alignCrop(image, face)
                    feature = self.recognizer.feature(aligned).reshape(-1).astype(np.float32)
                except cv2.error:
                    continue
                candidates.append((float(face[-1]), float(face_width * face_height),
                                   self._normalize(feature)))
        if not candidates:
            return None
        score, _, feature = max(candidates, key=lambda row: (row[0], row[1]))
        return score, feature


def adapt_face_tracks(states, cues, face_cue, track_bounds=None,
                      min_detection=0.85, min_similarity=0.35, min_margin=0.1):
    """Name unknown tracks from one independently strong, team-restricted face."""
    reserved = defaultdict(list)
    for key, state in states.items():
        if state.name is not None:
            reserved[state.name].append(key)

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
        if state.name is not None or state.number is not None or state.team is None:
            continue
        names = [name for name, team in cues.teams.items()
                 if team == state.team and name in face_cue.prototypes]
        if len(names) < 2:
            continue
        best = None
        for detection_score, feature in state.face_observations:
            if detection_score < min_detection:
                continue
            ranked = sorted(
                ((float(feature @ face_cue.prototypes[name]), name) for name in names),
                reverse=True)
            margin = ranked[0][0] - ranked[1][0]
            row = (margin, ranked[0][0], detection_score, ranked[0][1])
            if best is None or row[:3] > best[:3]:
                best = row
        if best is None:
            continue
        margin, similarity, detection_score, name = best
        state.face_candidate = name
        state.face_candidate_score = similarity
        state.face_candidate_margin = margin
        state.face_detection_score = detection_score
        if similarity >= min_similarity and margin >= min_margin:
            proposals.append((similarity, margin, detection_score, key, state, name))

    adapted = 0
    for similarity, margin, detection_score, key, state, name in sorted(
            proposals, key=lambda row: row[:3], reverse=True):
        if any(overlaps(key, other) for other in reserved[name]):
            continue
        state.name = name
        state.name_score = similarity
        state.name_margin = margin
        state.name_source = "face"
        reserved[name].append(key)
        adapted += 1
    return adapted


def adapt_face_alias_tracks(states, cues, track_bounds=None, min_detection=0.85,
                            min_similarity=0.30, min_margin=0.15,
                            min_video_similarity=0.80, min_video_margin=0.02,
                            min_containment=0.80):
    """Create display-only aliases for corroborated overlapping track fragments.

    A slightly weaker face than the direct naming gate is allowed only when a
    separately learned video prototype selects the same player and the unnamed
    fragment is mostly contained by an already named track in the same shot.
    Rendering uses the alias only on frames where the primary track is absent.
    """
    if track_bounds is None:
        return 0
    anchors = defaultdict(list)
    for key, state in states.items():
        if state.name is not None:
            anchors[state.name].append(key)

    adapted = 0
    for key, state in states.items():
        name = state.face_candidate
        if (state.name is not None or state.number is not None or state.team is None or
                name is None or state.video_candidate != name or
                state.face_detection_score is None or
                state.face_detection_score < min_detection or
                state.face_candidate_score is None or
                state.face_candidate_score < min_similarity or
                state.face_candidate_margin is None or
                state.face_candidate_margin < min_margin or
                state.video_candidate_score is None or
                state.video_candidate_score < min_video_similarity or
                state.video_candidate_margin is None or
                state.video_candidate_margin < min_video_margin or
                cues.teams.get(name) != state.team or key not in track_bounds):
            continue
        start, end = track_bounds[key]
        duration = max(end - start + 1, 1)
        best_containment = 0.0
        for anchor_key in anchors[name]:
            if anchor_key not in track_bounds:
                continue
            if (isinstance(key, tuple) and isinstance(anchor_key, tuple) and
                    key[0] != anchor_key[0]):
                continue
            anchor_state = states[anchor_key]
            if anchor_state.team is not None and anchor_state.team != state.team:
                continue
            anchor_start, anchor_end = track_bounds[anchor_key]
            overlap = max(0, min(end, anchor_end) - max(start, anchor_start) + 1)
            best_containment = max(best_containment, overlap / duration)
        if best_containment < min_containment:
            continue
        state.fallback_name = name
        # The face remains the independent identity score; temporal containment
        # is a structural safety condition rather than identity evidence.
        state.fallback_score = state.face_candidate_score
        state.fallback_margin = state.face_candidate_margin
        state.fallback_source = "face_video_alias"
        adapted += 1
    return adapted
