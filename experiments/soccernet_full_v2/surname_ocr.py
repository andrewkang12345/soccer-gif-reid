"""Read a roster player's surname from a large shirt crop."""

import re
import unicodedata


def normalized_text(text):
    return "".join(character for character in unicodedata.normalize("NFKD", str(text))
                   if not unicodedata.combining(character)).upper()


def surname_key(text):
    words = re.findall(r"[A-Z]+", normalized_text(text))
    return words[-1] if words else ""


def within_one_edit(left, right):
    if abs(len(left) - len(right)) > 1:
        return False
    left_index = right_index = changes = 0
    while left_index < len(left) and right_index < len(right):
        if left[left_index] == right[right_index]:
            left_index += 1
            right_index += 1
            continue
        changes += 1
        if changes > 1:
            return False
        if len(left) >= len(right):
            left_index += 1
        if len(right) >= len(left):
            right_index += 1
    return changes + int(left_index < len(left) or right_index < len(right)) <= 1


def accepted_surname(texts, scores, surnames, min_score):
    matches = set()
    for text, score in zip(texts or [], scores or []):
        if float(score) < min_score:
            continue
        for token in re.findall(r"[A-Z]+", normalized_text(text)):
            if len(token) < 6:
                continue
            candidates = [name for surname, name in surnames.items()
                          if within_one_edit(token, surname)]
            if len(candidates) == 1:
                matches.add(candidates[0])
    return next(iter(matches)) if len(matches) == 1 else None


class JerseySurnameReader:
    def __init__(self, identities, min_score=0.9, min_width=300, min_height=250,
                 engine=None):
        if engine is None:
            from rapidocr import RapidOCR

            engine = RapidOCR()
        self.engine = engine
        self.min_score = min_score
        self.min_width = min_width
        self.min_height = min_height
        names = {}
        for identity in identities:
            key = surname_key(identity)
            if len(key) >= 6:
                names.setdefault(key, []).append(identity)
        self.surnames = {key: values[0] for key, values in names.items() if len(values) == 1}

    def __call__(self, crop):
        height, width = crop.shape[:2]
        if width < self.min_width or height < self.min_height:
            return None
        torso = crop[int(height * 0.1):int(height * 0.75),
                     int(width * 0.1):int(width * 0.9)]
        if torso.size == 0:
            return None
        result = self.engine(torso)
        return accepted_surname(result.txts, result.scores,
                                self.surnames, self.min_score)
