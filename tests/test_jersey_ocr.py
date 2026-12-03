from types import SimpleNamespace

import numpy as np

from experiments.soccernet_full_v2.jersey_ocr import (
    JerseyNumberReader, accepted_number, confirmed_number,
)
from experiments.soccernet_full_v2.surname_ocr import (
    JerseySurnameReader, accepted_surname, surname_key, within_one_edit,
)


def test_ocr_accepts_only_unambiguous_roster_digits():
    assert accepted_number(["HAALAND", "20"], [0.99, 0.97], {15, 20}, 0.9) == 20
    assert accepted_number(["0", "20"], [0.99, 0.97], {20}, 0.9) == 20
    assert accepted_number(["15", "20"], [0.99, 0.97], {15, 20}, 0.9) is None
    assert accepted_number(["15"], [0.89], {15}, 0.9) is None
    assert accepted_number(["15a"], [0.99], {15}, 0.9) is None


def test_ocr_skips_small_crops_and_uses_model_for_large_crops():
    seen = []

    def engine(image):
        seen.append(image.shape)
        return SimpleNamespace(txts=["15"], scores=[0.95])

    reader = JerseyNumberReader({15}, engine=engine)
    assert reader(np.zeros((80, 40, 3), dtype=np.uint8)) is None
    assert reader(np.zeros((200, 100, 3), dtype=np.uint8)) == 15
    assert len(seen) == 1
    assert seen[0][0] > 200


def test_ocr_requires_repeated_agreeing_reads():
    from collections import Counter

    assert confirmed_number(Counter({15: 1}), 2) is None
    assert confirmed_number(Counter({15: 2, 20: 2}), 2) is None
    assert confirmed_number(Counter({15: 3, 20: 1}), 2) == 15


def test_surname_ocr_matches_unique_high_confidence_text():
    surnames = {"DOUVIKAS": "Tasos Douvikas", "CUISANCE": "Mickael Cuisance"}
    assert surname_key("Francisco Conceição") == "CONCEICAO"
    assert within_one_edit("DOUVIRAS", "DOUVIKAS")
    assert not within_one_edit("DOUVIRAC", "DOUVIKAS")
    assert accepted_surname(["DOUVIRAS"], [0.96], surnames, 0.9) == "Tasos Douvikas"
    assert accepted_surname(["DOUVIRAS"], [0.88], surnames, 0.9) is None
    assert accepted_surname(["CBS SPORTS"], [0.99], surnames, 0.9) is None
    ambiguous = {"DOUVIKAS": "Alex", "DOUVIRAS": "Blair"}
    assert accepted_surname(["DOUVINAS"], [0.99], ambiguous, 0.9) is None


def test_surname_reader_skips_small_crops_and_checks_torso():
    seen = []

    def engine(image):
        seen.append(image.shape)
        return SimpleNamespace(txts=["DOUVIKAS"], scores=[0.96])

    reader = JerseySurnameReader(["Tasos Douvikas", "Mickael Cuisance"], engine=engine)
    assert reader(np.zeros((200, 200, 3), dtype=np.uint8)) is None
    assert reader(np.zeros((500, 600, 3), dtype=np.uint8)) == "Tasos Douvikas"
    assert seen[0][0] < 500 and seen[0][1] < 600
