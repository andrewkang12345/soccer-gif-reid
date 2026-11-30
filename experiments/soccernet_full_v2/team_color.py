"""Learn match kit colors from confirmed, team-unique shirt numbers."""

from collections import defaultdict

import cv2
import numpy as np


def shirt_descriptor(crop):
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
    histogram, _ = np.histogram(pixels[vivid, 0], bins=18, range=(0, 180))
    descriptor = histogram.astype(np.float32)
    return descriptor / max(float(np.linalg.norm(descriptor)), 1e-8)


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

    def forget(self, track_id):
        for anchors in self.anchors.values():
            anchors.pop(track_id, None)

    def observe(self, track_id, number, descriptor):
        if descriptor is None or number not in self.unique_numbers:
            return
        team = self.unique_numbers[number]
        self.anchors[team].setdefault(track_id, descriptor)

    def predict(self, descriptor):
        if descriptor is None or any(not self.anchors[team] for team in self.teams):
            return None
        prototypes = {}
        for team in self.teams:
            mean = np.mean(list(self.anchors[team].values()), axis=0)
            prototypes[team] = mean / max(float(np.linalg.norm(mean)), 1e-8)
        ranked = sorted(((team, float(descriptor @ prototype))
                         for team, prototype in prototypes.items()),
                        key=lambda item: item[1], reverse=True)
        if ranked[0][1] < 0.8 or ranked[0][1] - ranked[1][1] < 0.15:
            return None
        return ranked[0][0]
