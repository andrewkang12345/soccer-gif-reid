from types import SimpleNamespace

import numpy as np

from experiments.soccernet_full_v2.jersey_ocr import (
    JerseyNumberReader, accepted_number, confirmed_number,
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
