"""Choose visible names and draw them on tracked video frames."""

from collections import defaultdict

import cv2
import torch
from torch.nn import functional as F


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


class DisplayBoxSmoother:
    def __init__(self):
        self.previous = {}

    def update(self, track_id, box, frame_index):
        prior = self.previous.get(track_id)
        if prior is not None and prior[0] == frame_index - 1:
            old_box = prior[1]
            old_center = ((old_box[0] + old_box[2]) / 2, (old_box[1] + old_box[3]) / 2)
            new_center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            max_shift = max(old_box[2] - old_box[0], old_box[3] - old_box[1]) / 2
            if max(abs(new_center[0] - old_center[0]),
                   abs(new_center[1] - old_center[1])) <= max_shift:
                box = tuple(round((old + current) / 2) for old, current in zip(old_box, box))
        self.previous[track_id] = (frame_index, box)
        return box

    def forget(self, track_id):
        self.previous.pop(track_id, None)

    def reset(self):
        self.previous.clear()


def track_display_label(name, track_id, show_track_ids=False):
    return f"{name} [track {track_id}]" if show_track_ids else name


def unique_visible_labels(visible, states, matcher, fallback_min_similarity=None,
                          fallback_max_gap=0.1, min_margin=0.05):
    rank_scores = getattr(matcher, "score", None)
    if rank_scores is None:
        rank_scores = lambda embedding, gallery: gallery @ F.normalize(embedding, dim=0)
    labels = {track_id: states[track_id].name or "Unknown" for track_id, _ in visible}
    by_name = defaultdict(list)
    for track_id, name in labels.items():
        if name != "Unknown":
            by_name[name].append(track_id)
    identity_indices = {name: index for index, name in enumerate(matcher.identities)}
    suppressed = 0
    losers = []
    for name, track_ids in by_name.items():
        if len(track_ids) < 2:
            continue
        def evidence(track_id):
            state = states[track_id]
            if state.surname_name == name:
                return float("inf"), state.observations, -track_id
            feature = (torch.stack(list(state.recent_features)).mean(0) if state.recent_features
                       else state.feature_sum if state.feature_sum is not None else state.last_feature)
            prototypes = state.ranking_prototypes if state.ranking_prototypes is not None else matcher.prototypes
            score = (float(rank_scores(feature, prototypes)[identity_indices[name]])
                     if feature is not None else float("-inf"))
            return score, state.observations, -track_id

        winner = max(track_ids, key=evidence)
        for track_id in track_ids:
            if track_id != winner:
                labels[track_id] = "Unknown"
                losers.append((track_id, evidence(track_id)[0]))
                suppressed += 1
    if fallback_min_similarity is not None:
        used = set(labels.values()) - {"Unknown"}
        for track_id, _ in sorted(losers, key=lambda item: item[1], reverse=True):
            state = states[track_id]
            feature = (torch.stack(list(state.recent_features)).mean(0) if state.recent_features
                       else state.feature_sum if state.feature_sum is not None else state.last_feature)
            if feature is None:
                continue
            indices = (range(len(matcher.identities)) if state.candidate_indices is None
                       else state.candidate_indices)
            prototypes = state.ranking_prototypes if state.ranking_prototypes is not None else matcher.prototypes
            scores = rank_scores(feature, prototypes)
            ranked = sorted(((float(scores[index]),
                              matcher.identities[index]) for index in indices), reverse=True)
            if not ranked:
                continue
            available = [(score, name) for score, name in ranked if name not in used]
            if not available:
                continue
            score, candidate = available[0]
            next_score = available[1][0] if len(available) > 1 else float("-inf")
            if (score >= fallback_min_similarity and
                    ranked[0][0] - score <= fallback_max_gap and
                    score - next_score >= min_margin):
                labels[track_id] = candidate
                used.add(candidate)
    return labels, suppressed
