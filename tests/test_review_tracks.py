from experiments.soccernet_full_v2.review_tracks import choose_samples, retain_sample


def test_choose_samples_prefers_clear_separated_views():
    samples = [(40, 3, None), (100, 6, None), (80, 9, None),
               (70, 24, None), (60, 40, None)]
    selected = choose_samples(samples, count=3, min_gap=12)
    assert [sample[1] for sample in selected] == [6, 24, 40]


def test_retain_sample_keeps_three_separated_crops():
    samples = []
    for candidate in [(40, 3), (100, 6), (80, 9), (70, 24), (60, 40), (110, 48)]:
        retain_sample(samples, candidate)
    assert len(samples) == 3
    assert sorted(sample[1] for sample in samples) == [6, 24, 48]
