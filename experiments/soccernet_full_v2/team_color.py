"""Learn match kit colors from confirmed, team-unique shirt numbers."""

from collections import defaultdict

import cv2
import numpy as np


def _shirt_hue_descriptor(crop, bins):
    height, width = crop.shape[:2]
    shirt = crop[int(height * 0.2):int(height * 0.6),
                 int(width * 0.25):int(width * 0.75)]
    if shirt.size == 0:
        return None
    hsv = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3)
    vivid = (pixels[:, 1] > 55) & (pixels[:, 2] > 55)
    if vivid.mean() < 0.25:
        return None
    histogram, _ = np.histogram(pixels[vivid, 0], bins=bins, range=(0, 180))
    descriptor = histogram.astype(np.float32)
    return descriptor / max(float(np.linalg.norm(descriptor)), 1e-8)


def shirt_descriptor(crop):
    return _shirt_hue_descriptor(crop, bins=18)


def shirt_hs_descriptor(crop):
    """Joint hue/saturation histogram for offline complete-tracklet assignment."""
    height, width = crop.shape[:2]
    shirt = crop[int(height * 0.2):int(height * 0.6),
                 int(width * 0.25):int(width * 0.75)]
    if shirt.size == 0:
        return None
    pixels = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    vivid = (pixels[:, 1] > 55) & (pixels[:, 2] > 55)
    if vivid.mean() < 0.25:
        return None
    histogram, _, _ = np.histogram2d(
        pixels[vivid, 0], pixels[vivid, 1], bins=(18, 3),
        range=((0, 180), (55, 256)))
    descriptor = histogram.astype(np.float32).reshape(-1)
    return descriptor / max(float(np.linalg.norm(descriptor)), 1e-8)


def role_kit_descriptor(crop):
    """Coarse hue descriptor that tolerates broadcast color and pose shifts."""
    return _shirt_hue_descriptor(crop, bins=9)


def mean_shirt_descriptor(crops):
    """Average valid per-frame hue histograms into one unit tracklet descriptor."""
    descriptors = [shirt_descriptor(crop) for crop in crops]
    descriptors = [descriptor for descriptor in descriptors if descriptor is not None]
    if not descriptors:
        return None
    mean = np.mean(descriptors, axis=0)
    return mean / max(float(np.linalg.norm(mean)), 1e-8)


def mean_shirt_hs_descriptor(crops):
    """Average validation-selected joint hue/saturation tracklet descriptors."""
    descriptors = [shirt_hs_descriptor(crop) for crop in crops]
    descriptors = [descriptor for descriptor in descriptors if descriptor is not None]
    if not descriptors:
        return None
    mean = np.mean(descriptors, axis=0)
    return mean / max(float(np.linalg.norm(mean)), 1e-8)


class AutoTeamColors:
    def __init__(self, teams, roster_numbers):
        self.teams = set(teams.values())
        if len(self.teams) != 2:
            raise ValueError("Automatic shirt-color calibration needs exactly two teams")
        number_teams = defaultdict(set)
        for name, number in roster_numbers.items():
            number_teams[number].add(teams[name])
        self.unique_numbers = {
            number: next(iter(members)) for number, members in number_teams.items()
            if len(members) == 1
        }
        self.anchors = defaultdict(dict)
        self.anchor_counts = defaultdict(dict)

    def forget(self, track_id):
        for anchors in self.anchors.values():
            anchors.pop(track_id, None)
        for counts in self.anchor_counts.values():
            counts.pop(track_id, None)

    def observe(self, track_id, number, descriptor):
        if descriptor is None or number not in self.unique_numbers:
            return
        team = self.unique_numbers[number]
        if track_id in self.anchors[team]:
            self.anchors[team][track_id] += descriptor
            self.anchor_counts[team][track_id] += 1
        else:
            self.anchors[team][track_id] = descriptor.copy()
            self.anchor_counts[team][track_id] = 1

    def predict(self, descriptor):
        if descriptor is None or any(not self.anchors[team] for team in self.teams):
            return None
        prototypes = {}
        for team in self.teams:
            # Average within each track first so long tracks do not dominate the
            # team prototype, while repeated frames can repair a bad first crop.
            tracks = [total / self.anchor_counts[team][track_id]
                      for track_id, total in self.anchors[team].items()]
            mean = np.mean(tracks, axis=0)
            prototypes[team] = mean / max(float(np.linalg.norm(mean)), 1e-8)
        ranked = sorted(((team, float(descriptor @ prototype))
                         for team, prototype in prototypes.items()),
                        key=lambda item: item[1], reverse=True)
        if ranked[0][1] < 0.8 or ranked[0][1] - ranked[1][1] < 0.15:
            return None
        return ranked[0][0]
