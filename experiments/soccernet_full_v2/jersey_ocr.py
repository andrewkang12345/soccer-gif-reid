"""Conservative OCR of visible shirt numbers in player crops."""

import re
from collections import Counter

import cv2


def accepted_number(texts, scores, allowed, min_score):
    readings = []
    if texts is None or scores is None:
        return None
    for text, score in zip(texts, scores):
        value = str(text).strip()
        if re.fullmatch(r"\d{1,2}", value) and float(score) >= min_score:
            number = int(value)
            if number in allowed:
                readings.append(number)
    return readings[0] if len(set(readings)) == 1 and readings else None


class JerseyNumberReader:
    def __init__(self, allowed, min_score=0.9, min_width=60, min_height=100, engine=None):
        if engine is None:
            from rapidocr import RapidOCR

            engine = RapidOCR()
        self.engine = engine
        self.allowed = set(allowed)
        self.min_score = min_score
        self.min_width = min_width
        self.min_height = min_height

    def __call__(self, crop):
        height, width = crop.shape[:2]
        if width < self.min_width or height < self.min_height:
            return None
        torso = crop[int(height * 0.1):int(height * 0.75),
                     int(width * 0.1):int(width * 0.9)]
        if torso.size == 0:
            return None
        enlarged = cv2.resize(torso, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        result = self.engine(enlarged)
        return accepted_number(result.txts, result.scores, self.allowed, self.min_score)


def confirmed_number(votes, min_votes):
    if not votes:
        return None
    number, count = votes.most_common(1)[0]
    runner_up = max((value for key, value in votes.items() if key != number), default=0)
    return number if count >= min_votes and count > runner_up else None
