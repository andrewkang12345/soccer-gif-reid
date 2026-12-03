import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from experiments.soccernet_full_v2 import demo_video
from experiments.soccernet_full_v2.demo_video import (
    ShotCutDetector, TrackState, adapt_goalkeeper_kit_tracks,
    adapt_long_photo_tracks, adapt_number_anchor_tracks, adapt_video_prototypes,
    required_observations, run_video, track_detector_results, visible_labels,
)
from experiments.soccernet_full_v2.optional_cues import (
    detect_team_switch, fuse_number_prototypes, load_lineup, observe_kit, observe_number,
    observe_soft_number, revoke_conflicting_name, shirt_color_scores,
)
from experiments.soccernet_full_v2.face_cue import (
    adapt_face_alias_tracks, adapt_face_tracks,
)
from experiments.soccernet_full_v2.compare_resnet50 import validate_relocated_manifest


def test_tracking_settings_default_to_botsort():
    assert demo_video.tracking_settings(SimpleNamespace())["tracker"] == "botsort.yaml"


def test_tracked_box_rows_preserves_frame_boundaries_and_integer_values():
    results = [
        SimpleNamespace(boxes=SimpleNamespace(
            xyxy=torch.tensor([[1.9, 2.1, 9.8, 10.2], [3.0, 4.0, 7.0, 8.0]]),
            id=torch.tensor([5.0, 6.0]))),
        SimpleNamespace(boxes=None),
        SimpleNamespace(boxes=SimpleNamespace(
            xyxy=torch.empty((0, 4)), id=torch.empty(0))),
        SimpleNamespace(boxes=SimpleNamespace(
            xyxy=torch.tensor([[11.0, 12.0, 19.0, 20.0]]), id=torch.tensor([9.0]))),
    ]
    assert demo_video.tracked_box_rows(results) == [
        [([1, 2, 9, 10], 5), ([3, 4, 7, 8], 6)],
        [],
        [],
        [([11, 12, 19, 20], 9)],
    ]


def test_detector_cpu_nms_transfers_prediction_and_restores_function(monkeypatch):
    from ultralytics.utils import nms

    observed = []

    def sentinel(prediction, *args, **kwargs):
        observed.append((prediction.device.type, args, kwargs))
        return [prediction]

    monkeypatch.setattr(nms, "non_max_suppression", sentinel)

    class Detector:
        def track(self, source, **kwargs):
            assert source == "frames"
            return nms.non_max_suppression(
                (torch.ones(1, 6, 1), torch.zeros(1)), "argument", marker=True)

    args = SimpleNamespace(
        detector_cpu_nms=True, tracker="botsort.yaml", person_class=0,
        conf=0.15, imgsz=640, device="mps")
    result = track_detector_results(Detector(), "frames", args)
    assert result[0].shape == (1, 6, 1)
    assert observed == [("cpu", ("argument",), {"marker": True})]
    assert nms.non_max_suppression is sentinel


def test_detector_cpu_nms_transfers_only_selected_class_logits(monkeypatch):
    from ultralytics.utils import nms

    observed = []

    def sentinel(prediction, *args, **kwargs):
        observed.append((prediction.clone(), args, kwargs))
        return [torch.tensor([[1.0, 2.0, 3.0, 4.0, 0.9, 0.0]])]

    monkeypatch.setattr(nms, "non_max_suppression", sentinel)
    prediction = torch.arange(14.0).reshape(1, 7, 2)

    class Detector:
        def track(self, source, **kwargs):
            return nms.non_max_suppression(
                prediction, 0.15, 0.7, [2], False, nc=3)

    args = SimpleNamespace(
        detector_cpu_nms=True, tracker="botsort.yaml", person_class=2,
        conf=0.15, imgsz=640, device="mps")
    result = track_detector_results(Detector(), "frames", args)
    transferred, positional, keywords = observed[0]
    expected = torch.cat((prediction[:, :4], prediction[:, 6:7]), dim=1)
    assert torch.equal(transferred, expected)
    assert positional == (0.15, 0.7, None, False)
    assert keywords == {"nc": 1}
    assert result[0][0, 5] == 2


def test_resnet_comparison_validates_relocated_manifest_by_frozen_split_counts():
    rows = [
        {"split": "train", "domain": "query", "pid": "a", "game": "g1"},
        {"split": "train", "domain": "reference", "pid": "a", "game": "web"},
        {"split": "val", "domain": "query", "pid": "b", "game": "g2"},
        {"split": "val", "domain": "reference", "pid": "b", "game": "web"},
        {"split": "test", "domain": "query", "pid": "c", "game": "g3"},
        {"split": "test", "domain": "reference", "pid": "c", "game": "web"},
    ]
    splits = {name: {"players": 1, "queries": 1, "references": 1, "games": 1}
              for name in ("train", "val", "test")}
    validate_relocated_manifest(rows, {"review_passed": True, "splits": splits})
    splits["test"]["queries"] = 2
    with pytest.raises(ValueError, match="split counts"):
        validate_relocated_manifest(rows, {"review_passed": True, "splits": splits})


def test_ffmpeg_writer_streams_contiguous_frames_and_releases_once(monkeypatch, tmp_path):
    class Sink:
        def __init__(self):
            self.data = bytearray()
            self.closed = False

        def write(self, data):
            self.data.extend(data)

        def close(self):
            self.closed = True

    class ErrorStream:
        def read(self):
            return b""

    class Process:
        def __init__(self):
            self.stdin = Sink()
            self.stderr = ErrorStream()
            self.waits = 0

        def poll(self):
            return None

        def wait(self):
            self.waits += 1
            return 0

    process = Process()
    commands = []
    monkeypatch.setattr(demo_video.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        demo_video.subprocess, "Popen",
        lambda command, **kwargs: commands.append((command, kwargs)) or process)
    writer = demo_video.FFmpegVideoWriter(tmp_path / "output.mp4", 25, 4, 3)
    frame = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)[:, ::-1]
    writer.write(frame)
    writer.release()
    writer.release()
    assert bytes(process.stdin.data) == np.ascontiguousarray(frame).tobytes()
    assert process.stdin.closed
    assert process.waits == 1
    assert "libx264" in commands[0][0]
    assert "ultrafast" in commands[0][0]


def test_ffmpeg_writer_requires_executable(monkeypatch, tmp_path):
    monkeypatch.setattr(demo_video.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="requires ffmpeg"):
        demo_video.FFmpegVideoWriter(tmp_path / "output.mp4", 25, 4, 3)


def test_ffmpeg_writer_can_discard_encoded_output(monkeypatch, tmp_path):
    class Sink:
        def write(self, _data):
            pass

        def close(self):
            pass

    class Process:
        stdin = Sink()
        stderr = SimpleNamespace(read=lambda: b"")

        def poll(self):
            return None

        def wait(self):
            return 0

    commands = []
    monkeypatch.setattr(demo_video.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        demo_video.subprocess, "Popen",
        lambda command, **kwargs: commands.append(command) or Process())
    writer = demo_video.create_video_writer(
        tmp_path / "unused.mp4", 25, 4, 3, "ffmpeg-x264-null")
    writer.write(np.zeros((3, 4, 3), dtype=np.uint8))
    writer.release()
    assert commands[0][-3:] == ["-f", "null", "-"]


def test_queued_writer_preserves_frame_order_and_releases_once():
    class Writer:
        def __init__(self):
            self.frames = []
            self.releases = 0

        def isOpened(self):
            return self.releases == 0

        def write(self, frame):
            self.frames.append(frame.copy())

        def release(self):
            self.releases += 1

    inner = Writer()
    writer = demo_video.QueuedVideoWriter(inner, max_pending=1)
    expected = [np.full((3, 4, 3), value, dtype=np.uint8) for value in range(4)]
    for frame in expected:
        writer.write(frame[:, ::-1])
    writer.release()
    writer.release()
    assert inner.releases == 1
    assert len(inner.frames) == len(expected)
    for actual, source in zip(inner.frames, expected):
        assert actual.flags.c_contiguous
        assert np.array_equal(actual, source[:, ::-1])


def test_queued_writer_propagates_background_failure_and_releases():
    class Writer:
        def __init__(self):
            self.attempted = demo_video.threading.Event()
            self.releases = 0

        def isOpened(self):
            return True

        def write(self, frame):
            self.attempted.set()
            raise RuntimeError("encoder stopped")

        def release(self):
            self.releases += 1

    inner = Writer()
    writer = demo_video.QueuedVideoWriter(inner, max_pending=1)
    try:
        writer.write(np.zeros((2, 2, 3), dtype=np.uint8))
    except ValueError:
        pass
    assert inner.attempted.wait(1)
    with pytest.raises(ValueError, match="Background video writer failed"):
        writer.release()
    assert inner.releases == 1


def test_reid_fp16_rejects_non_mps_device():
    with pytest.raises(ValueError, match="only on MPS"):
        demo_video.RosterMatcher(None, None, "cpu", mps_fp16=True)


def test_reid_rejects_nonpositive_batch_size():
    with pytest.raises(ValueError, match="batch size must be positive"):
        demo_video.RosterMatcher(None, None, "cpu", batch_size=0)


def test_roster_cache_skips_reencoding_and_invalidates_on_photo_change(
        monkeypatch, tmp_path):
    roster = tmp_path / "roster"
    for identity, offset in (("Alex", 0), ("Blair", 5)):
        folder = roster / identity
        folder.mkdir(parents=True)
        for index in range(5):
            image = np.full((12, 8, 3), offset + index + 20, dtype=np.uint8)
            assert cv2.imwrite(str(folder / f"{index}.png"), image)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    cache = tmp_path / "roster.pt"
    calls = []

    class Model(torch.nn.Module):
        def forward(self, batch):
            calls.append(len(batch))
            means = batch.mean(dim=(1, 2, 3))
            return torch.stack((means, torch.ones_like(means)), dim=1)

    monkeypatch.setattr(
        demo_video, "load_model", lambda path, device: (Model(), {"kind": "clip"}))
    first = demo_video.RosterMatcher(
        checkpoint, roster, "cpu", batch_size=10, roster_cache=cache)
    assert calls == [8, 2]
    assert not first.roster_cache_hit
    assert cache.is_file()

    calls.clear()
    second = demo_video.RosterMatcher(
        checkpoint, roster, "cpu", batch_size=10, roster_cache=cache)
    assert calls == []
    assert second.roster_cache_hit
    assert torch.equal(first.photo_prototypes, second.photo_prototypes)

    changed = np.full((12, 8, 3), 240, dtype=np.uint8)
    assert cv2.imwrite(str(roster / "Alex" / "0.png"), changed)
    calls.clear()
    third = demo_video.RosterMatcher(
        checkpoint, roster, "cpu", batch_size=10, roster_cache=cache)
    assert calls == [8, 2]
    assert not third.roster_cache_hit
    assert not torch.equal(second.photo_prototypes, third.photo_prototypes)


def test_number_fusion_uses_roster_mapping_and_allows_duplicate_numbers():
    photos = torch.eye(2)
    numbers = {"Alex": 9, "Blair": 9}
    number_features = torch.zeros((100, 2))
    number_features[9] = torch.tensor([1.0, 1.0])
    fused = fuse_number_prototypes(photos, ["Alex", "Blair"], numbers,
                                   number_features, 0.5)
    assert torch.allclose(fused.norm(dim=-1), torch.ones(2))
    assert fused[0, 0] > fused[0, 1]
    assert fused[1, 1] > fused[1, 0]


def test_number_fusion_rejects_missing_and_invalid_numbers():
    photos = torch.eye(2)
    number_features = torch.zeros((100, 2))
    for numbers in ({"Alex": 9}, {"Alex": 9, "Blair": 101}):
        try:
            fuse_number_prototypes(photos, ["Alex", "Blair"], numbers,
                                   number_features, 0.5)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid roster numbers were accepted")


def test_track_aggregation_can_favor_number_confident_frames():
    identities = ["Alex", "Blair"]
    prototypes = torch.eye(2)
    unweighted = TrackState()
    weighted = TrackState()
    misleading = torch.tensor([0.3, 0.7])
    useful = torch.tensor([0.8, 0.2])
    for state in (unweighted, weighted):
        state.observe(misleading, identities, prototypes, 3, 0.0)
        state.observe(misleading, identities, prototypes, 3, 0.0)
    unweighted.observe(useful, identities, prototypes, 3, 0.0)
    weighted.observe(useful, identities, prototypes, 3, 0.0, aggregation_weight=4.0)
    assert unweighted.name == "Blair"
    assert weighted.name == "Alex"


def test_number_margin_weight_uses_unique_roster_anchors():
    matcher = object.__new__(demo_video.RosterMatcher)
    matcher.roster_number_anchors = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert matcher.number_margin_weight(torch.tensor([1.0, 0.0]), 10) > 1000
    assert matcher.number_margin_weight(torch.tensor([1.0, 1.0]), 10) == pytest.approx(1.0)
    assert matcher.number_margin_weight(torch.tensor([1.0, 0.0]), 0) == 1.0


def test_shirt_colors_and_team_votes_hold_unknown_when_color_is_missing():
    kits = {"Arsenal": "red", "Manchester City": "sky_blue"}
    red = np.full((80, 40, 3), (0, 0, 210), dtype=np.uint8)
    blue = np.full((80, 40, 3), (225, 170, 95), dtype=np.uint8)
    black = np.zeros((80, 40, 3), dtype=np.uint8)
    assert shirt_color_scores(red, kits)["Arsenal"] > 0.9
    assert shirt_color_scores(blue, kits)["Manchester City"] > 0.9
    state = TrackState()
    observe_kit(state, black, kits)
    observe_kit(state, red, kits)
    assert state.team == "Arsenal"

    weak_red = black.copy()
    weak_red[16:52, 8:14] = (0, 0, 210)
    weak_state = TrackState()
    observe_kit(weak_state, weak_red, kits)
    assert weak_state.team is None
    observe_kit(weak_state, weak_red, kits)
    assert weak_state.team == "Arsenal"


def test_unique_number_and_team_candidate_needs_two_observations():
    state = TrackState(number=6, team="Arsenal")
    assert required_observations(state, [0], 3, manual_team=True) == 2
    assert required_observations(state, [0], 3) == 3
    assert required_observations(state, [0, 1], 3, manual_team=True) == 3
    assert required_observations(TrackState(number=6), [0], 3, manual_team=True) == 3


def test_video_prototype_adaptation_uses_verified_anchors_and_stable_team():
    cues = SimpleNamespace(
        roster_numbers={"Alex": 6, "Blair": 9},
        teams={"Alex": "A", "Blair": "A"},
    )
    states = {
        1: TrackState(feature_sum=torch.tensor([3.0, 0.0]), observations=3,
                      name="Alex", number=6, team="A"),
        2: TrackState(feature_sum=torch.tensor([0.0, 3.0]), observations=3,
                      name="Blair", number=9, team="A"),
        3: TrackState(feature_sum=torch.tensor([2.0, 0.1]), observations=3,
                      team="A", team_scores={"A": 1.0}, team_observations=3),
        4: TrackState(feature_sum=torch.tensor([2.0, 0.1]), observations=3,
                      team="A", team_scores={"A": 1.0, "B": 0.2}, team_observations=3),
    }
    assert adapt_video_prototypes(
        states, cues, min_similarity=0.8, min_margin=0.1) == 1
    assert states[3].name == "Alex"
    assert states[3].name_source == "video_prototype"
    assert states[3].video_candidate == "Alex"
    assert states[3].video_candidate_score > 0.99
    assert states[3].video_candidate_margin > 0.9
    assert states[4].name is None


def test_video_prototype_adaptation_rejects_overlapping_identity_claim():
    cues = SimpleNamespace(
        roster_numbers={"Alex": 6, "Blair": 9},
        teams={"Alex": "A", "Blair": "A"},
    )
    states = {
        (1, 1): TrackState(feature_sum=torch.tensor([3.0, 0.0]), observations=3,
                           name="Alex", number=6, team="A"),
        (1, 2): TrackState(feature_sum=torch.tensor([0.0, 3.0]), observations=3,
                           name="Blair", number=9, team="A"),
        (1, 3): TrackState(feature_sum=torch.tensor([2.0, 0.1]), observations=3,
                           team="A", team_scores={"A": 1.0}, team_observations=3),
    }
    bounds = {(1, 1): (0, 20), (1, 2): (0, 20), (1, 3): (10, 30)}
    assert adapt_video_prototypes(
        states, cues, bounds, min_similarity=0.8, min_margin=0.1) == 0
    assert states[(1, 3)].name is None


def test_video_prototype_adaptation_uses_other_shots_only():
    cues = SimpleNamespace(
        roster_numbers={"Alex": 6, "Blair": 9},
        teams={"Alex": "A", "Blair": "A"},
    )
    states = {
        (1, 1): TrackState(feature_sum=torch.tensor([3.0, 0.0]), observations=3,
                           name="Alex", number=6, team="A"),
        (1, 2): TrackState(feature_sum=torch.tensor([0.0, 3.0]), observations=3,
                           name="Blair", number=9, team="A"),
        (2, 3): TrackState(feature_sum=torch.tensor([2.0, 0.1]), observations=3,
                           team="A", team_scores={"A": 1.0}, team_observations=3),
    }
    bounds = {(1, 1): (0, 20), (1, 2): (0, 20), (2, 3): (30, 50)}
    assert adapt_video_prototypes(
        states, cues, bounds, min_similarity=0.8, min_margin=0.1) == 1
    assert states[(2, 3)].name == "Alex"


def test_long_photo_adaptation_requires_stable_team_agreement():
    cues = SimpleNamespace(teams={"Alex": "A", "Blair": "B"})
    states = {
        (1, 1): TrackState(feature_sum=torch.tensor([20.0, 1.0]), observations=20,
                           team="A", team_scores={"A": 5.0}, team_observations=10),
        (1, 2): TrackState(feature_sum=torch.tensor([20.0, 1.0]), observations=20,
                           team="B", team_scores={"B": 5.0}, team_observations=10),
    }
    assert adapt_long_photo_tracks(
        states, cues, ["Alex", "Blair"], torch.eye(2),
        min_similarity=0.9, min_margin=0.5) == 1
    assert states[(1, 1)].name == "Alex"
    assert states[(1, 1)].name_source == "long_photo"
    assert states[(1, 2)].name is None


def test_goalkeeper_kit_adaptation_uses_cross_shot_role_and_rejects_overlap():
    cues = SimpleNamespace(
        roster_numbers={"Alex Keeper": 1, "Blair Keeper": 1, "Forward": 9},
    )
    states = {
        (1, 1): TrackState(
            feature_sum=torch.tensor([3.0, 0.0, 0.0]), observations=20,
            name="Alex Keeper", name_source="long_photo", team="A",
            role_kit_sum=np.array([3.0, 0.0]), role_kit_observations=3),
        (2, 2): TrackState(
            feature_sum=torch.tensor([0.0, 4.0, 0.0]), observations=3,
            role_kit_sum=np.array([2.9, 0.1]), role_kit_observations=3),
        (2, 3): TrackState(
            feature_sum=torch.tensor([0.0, 3.0, 1.0]), observations=3,
            role_kit_sum=np.array([3.0, 0.0]), role_kit_observations=3),
        (2, 4): TrackState(
            feature_sum=torch.tensor([0.0, 0.1, 3.0]), observations=3,
            role_kit_sum=np.array([3.0, 0.0]), role_kit_observations=3),
        (1, 5): TrackState(
            feature_sum=torch.tensor([0.0, 4.0, 0.0]), observations=3,
            role_kit_sum=np.array([3.0, 0.0]), role_kit_observations=3),
        (3, 6): TrackState(
            feature_sum=torch.tensor([0.0, 4.0, 0.0]), observations=3, team="B",
            role_kit_sum=np.array([3.0, 0.0]), role_kit_observations=3),
    }
    bounds = {(1, 1): (0, 20), (2, 2): (30, 50), (2, 3): (40, 60),
              (2, 4): (70, 90), (1, 5): (30, 50), (3, 6): (70, 90)}
    # Both overlapping fragments look like a goalkeeper, but the stronger
    # independent photo score wins. The non-goalkeeper photo winner is held.
    assert adapt_goalkeeper_kit_tracks(
        states, cues, ["Alex Keeper", "Blair Keeper", "Forward"], torch.eye(3),
        bounds, min_similarity=0.8) == 1
    assert states[(2, 2)].name == "Alex Keeper"
    assert states[(2, 2)].name_source == "goalkeeper_kit"
    assert states[(2, 3)].name is None
    assert states[(2, 4)].name is None
    assert states[(1, 5)].name is None
    assert states[(3, 6)].name is None


def test_role_kit_descriptor_coarsens_small_hue_shifts():
    from experiments.soccernet_full_v2.team_color import role_kit_descriptor

    left_bgr = cv2.cvtColor(
        np.uint8([[[145, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
    right_bgr = cv2.cvtColor(
        np.uint8([[[155, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
    left = np.full((80, 40, 3), left_bgr, dtype=np.uint8)
    right = np.full((80, 40, 3), right_bgr, dtype=np.uint8)
    assert float(role_kit_descriptor(left) @ role_kit_descriptor(right)) > 0.99


def test_face_adaptation_requires_independent_score_margin_and_no_overlap():
    cues = SimpleNamespace(teams={
        "Alex": "A", "Blair": "A", "Unrostered Substitute": "A", "Casey": "B",
    })
    face_cue = SimpleNamespace(prototypes={
        "Alex": np.array([1.0, 0.0]),
        "Blair": np.array([0.0, 1.0]),
        "Casey": np.array([-1.0, 0.0]),
    })
    states = {
        (1, 1): TrackState(name="Alex", team="A"),
        (1, 2): TrackState(team="A", face_observations=[
            (0.9, np.array([0.95, 0.05])),
        ]),
        (1, 3): TrackState(team="A", face_observations=[
            (0.9, np.array([0.7, 0.65])),
        ]),
        (2, 4): TrackState(team="A", face_observations=[
            (0.8, np.array([0.95, 0.05])),
        ]),
    }
    bounds = {(1, 1): (0, 20), (1, 2): (10, 30), (1, 3): (40, 60),
              (2, 4): (70, 90)}
    assert adapt_face_tracks(states, cues, face_cue, bounds) == 0
    assert states[(1, 2)].face_candidate == "Alex"
    assert states[(1, 3)].face_candidate == "Alex"
    assert states[(2, 4)].face_candidate is None

    bounds[(1, 2)] = (21, 30)
    assert adapt_face_tracks(states, cues, face_cue, bounds) == 1
    assert states[(1, 2)].name == "Alex"
    assert states[(1, 2)].name_source == "face"


def test_face_alias_requires_corroboration_and_only_fills_primary_gaps():
    cues = SimpleNamespace(teams={"Alex": "A", "Blair": "A"})
    states = {
        (1, 1): TrackState(name="Alex", team="A"),
        (1, 2): TrackState(
            team="A", observations=5, face_candidate="Alex",
            face_candidate_score=0.33, face_candidate_margin=0.19,
            face_detection_score=0.90, video_candidate="Alex",
            video_candidate_score=0.84, video_candidate_margin=0.03),
        (1, 3): TrackState(
            team="A", observations=5, face_candidate="Alex",
            face_candidate_score=0.33, face_candidate_margin=0.19,
            face_detection_score=0.90, video_candidate="Blair",
            video_candidate_score=0.84, video_candidate_margin=0.03),
        (1, 4): TrackState(
            team="A", observations=5, face_candidate="Alex",
            face_candidate_score=0.33, face_candidate_margin=0.19,
            face_detection_score=0.90, video_candidate="Alex",
            video_candidate_score=0.84, video_candidate_margin=0.03),
    }
    bounds = {
        (1, 1): (0, 100), (1, 2): (10, 80), (1, 3): (10, 80),
        (1, 4): (70, 140),
    }

    assert adapt_face_alias_tracks(states, cues, bounds) == 1
    assert states[(1, 2)].name is None
    assert states[(1, 2)].fallback_name == "Alex"
    assert states[(1, 3)].fallback_name is None
    assert states[(1, 4)].fallback_name is None

    labels, _ = visible_labels(
        {1: states[(1, 1)], 2: states[(1, 2)]}, [1, 2], unique=False)
    assert labels == {1: "Alex", 2: "Unknown"}
    labels, _ = visible_labels({2: states[(1, 2)]}, [2], unique=False)
    assert labels == {2: "Alex"}


def test_number_anchor_adaptation_needs_repeated_and_strong_team_unique_evidence():
    cues = SimpleNamespace(
        teams={"Alex": "A", "Blair": "A", "Casey": "B"},
        roster_numbers={"Alex": 20, "Blair": 39, "Casey": 20},
    )

    def scores(twenty, thirty_nine):
        row = torch.zeros(40)
        row[20] = twenty
        row[39] = thirty_nine
        return row

    states = {
        (2, 9): TrackState(name="Alex", number=20, team="A"),
        (1, 1): TrackState(team="A", number_anchor_observations=[
            scores(0.19, 0.07), scores(0.17, 0.08),
        ]),
        (1, 2): TrackState(team="A", number_anchor_observations=[
            scores(0.20, 0.05), scores(0.10, 0.09),
        ]),
        (1, 3): TrackState(team="A", number_anchor_observations=[
            scores(0.17, 0.08), scores(0.16, 0.08),
        ]),
        (1, 4): TrackState(team="A", number_anchor_observations=[
            scores(0.05, 0.20), scores(0.06, 0.19),
        ]),
    }
    assert adapt_number_anchor_tracks(states, cues) == 1
    assert states[(1, 1)].name == "Alex"
    assert states[(1, 1)].name_source == "number_anchor"
    assert states[(1, 1)].number_anchor_votes == 2
    assert states[(1, 2)].name is None
    assert states[(1, 3)].name is None
    assert states[(1, 4)].name is None


def test_team_candidate_gate_never_names_the_other_team():
    state = TrackState()
    identities = ["Alex", "Blair", "Casey", "Drew"]
    prototypes = torch.eye(4)
    state.observe(torch.tensor([0.0, 0.0, 1.0, 0.0]), identities, prototypes,
                  2, 0.1, candidate_indices=[0, 1])
    state.observe(torch.tensor([0.0, 0.0, 1.0, 0.0]), identities, prototypes,
                  2, 0.1, candidate_indices=[0, 1])
    assert state.name is None
    state.observe(torch.tensor([1.0, 0.0, 0.0, 0.0]), identities, prototypes,
                  2, 0.1, candidate_indices=[0, 1])
    assert state.name == "Alex"


def test_lineup_maps_roster_names_to_distinct_kits(tmp_path):
    path = tmp_path / "lineup.json"
    path.write_text(json.dumps({
        "Arsenal": {"kit_color": "red", "starters": ["Alex"]},
        "Manchester City": {"kit_color": "sky_blue", "starters": ["Blair"]},
    }), encoding="utf-8")
    kits, teams = load_lineup(path, ["Alex", "Blair"])
    assert kits == {"Arsenal": "red", "Manchester City": "sky_blue"}
    assert teams == {"Alex": "Arsenal", "Blair": "Manchester City"}


def test_auto_lineup_needs_no_manual_kit_colors(tmp_path):
    path = tmp_path / "lineup.json"
    path.write_text(json.dumps({
        "Arsenal": {"starters": ["Alex"]},
        "Manchester City": {"starters": ["Blair"]},
    }), encoding="utf-8")
    kits, teams = load_lineup(path, ["Alex", "Blair"], use_colors=False)
    assert kits == {}
    assert teams == {"Alex": "Arsenal", "Blair": "Manchester City"}


def test_team_switch_needs_repeated_strong_opposing_kit_evidence():
    kits = {"Arsenal": "red", "Manchester City": "sky_blue"}
    red = np.full((80, 40, 3), (0, 0, 210), dtype=np.uint8)
    blue = np.full((80, 40, 3), (220, 140, 60), dtype=np.uint8)
    state = TrackState(team="Arsenal")
    assert detect_team_switch(state, blue, kits) is None
    event = detect_team_switch(state, blue, kits)
    assert event["previous_team"] == "Arsenal"
    assert event["new_team"] == "Manchester City"
    assert event["observations"] == 2
    assert event["score_ratio"] > 1.5

    state.team_switch_candidate = "Manchester City"
    state.team_switch_observations = 1
    assert detect_team_switch(state, red, kits) is None
    assert state.team_switch_candidate is None
    assert state.team_switch_observations == 0


def test_auto_team_colors_learn_from_unique_number_anchors_only():
    from experiments.soccernet_full_v2.team_color import (
        AutoTeamColors, mean_shirt_descriptor, mean_shirt_hs_descriptor,
        shirt_descriptor, shirt_hs_descriptor,
    )

    teams = {"Alex": "Arsenal", "Casey": "Arsenal", "Blair": "City", "Drew": "City"}
    colors = AutoTeamColors(teams, {"Alex": 7, "Casey": 9, "Blair": 9, "Drew": 8})
    red = shirt_descriptor(np.full((80, 40, 3), (0, 0, 210), dtype=np.uint8))
    blue = shirt_descriptor(np.full((80, 40, 3), (220, 140, 60), dtype=np.uint8))
    black = shirt_descriptor(np.zeros((80, 40, 3), dtype=np.uint8))
    assert np.allclose(mean_shirt_descriptor([
        np.full((80, 40, 3), (0, 0, 210), dtype=np.uint8),
        np.full((80, 40, 3), (0, 0, 180), dtype=np.uint8),
    ]), red)
    assert mean_shirt_descriptor([
        np.zeros((80, 40, 3), dtype=np.uint8)]) is None
    vivid = np.full((80, 40, 3), (0, 0, 210), dtype=np.uint8)
    muted_hsv = np.full((80, 40, 3), (0, 80, 210), dtype=np.uint8)
    muted = cv2.cvtColor(muted_hsv, cv2.COLOR_HSV2BGR)
    assert shirt_hs_descriptor(vivid).shape == (54,)
    assert not np.allclose(shirt_hs_descriptor(vivid), shirt_hs_descriptor(muted))
    assert np.allclose(mean_shirt_hs_descriptor([vivid, vivid]),
                       shirt_hs_descriptor(vivid))
    colors.observe(1, 7, red)
    colors.observe(2, 9, blue)
    assert colors.predict(red) is None
    colors.observe(3, 8, blue)
    assert colors.predict(red) == "Arsenal"
    assert colors.predict(blue) == "City"
    assert colors.predict(black) is None
    colors.forget(3)
    assert colors.predict(red) is None


def test_auto_team_colors_repeated_frames_repair_a_bad_first_anchor():
    from experiments.soccernet_full_v2.team_color import AutoTeamColors

    colors = AutoTeamColors({"Alex": "A", "Blair": "B"}, {"Alex": 7, "Blair": 9})
    red = np.array([1.0, 0.0], dtype=np.float32)
    blue = np.array([0.0, 1.0], dtype=np.float32)
    colors.observe(1, 7, blue)
    colors.observe(2, 9, blue)
    assert colors.predict(red) is None
    for _ in range(4):
        colors.observe(1, 7, red)
    assert colors.predict(red) == "A"
    assert colors.predict(blue) == "B"


def test_track_revokes_name_after_persistent_appearance_change():
    state = TrackState()
    identities = ["Alex", "Blair"]
    prototypes = torch.eye(2)
    for feature in (torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0])):
        assert not state.check_appearance(feature)
        state.observe(feature, identities, prototypes, 2, 0.1)
    assert state.name == "Alex"
    assert not state.check_appearance(torch.tensor([0.0, 1.0]))
    assert state.name == "Alex"
    assert state.check_appearance(torch.tensor([0.0, 1.0]), frame=12)
    assert state.appearance_reset_events == [{
        "frame": 12, "similarity": 0.0, "threshold": 0.35,
    }]
    assert state.name is None
    for feature in (torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0])):
        state.observe(feature, identities, prototypes, 2, 0.1)
    assert state.name == "Blair"


def test_track_identity_reset_clears_team_switch_evidence():
    state = TrackState(
        feature_sum=torch.ones(2), observations=3, name="Alex", team="A",
        team_scores={"A": 2.0}, team_observations=2,
        number=7, team_switch_candidate="B", team_switch_observations=2)
    state.reset_identity_evidence()
    assert state.feature_sum is None
    assert state.name is None
    assert state.team is None
    assert state.number is None
    assert state.team_switch_candidate is None
    assert state.team_switch_observations == 0


def test_suspicious_appearance_is_quarantined_until_resolved():
    state = TrackState()
    identities = ["Alex", "Blair"]
    prototypes = torch.eye(2)
    red = torch.tensor([1.0, 0.0])
    blue = torch.tensor([0.0, 1.0])
    assert not state.check_appearance(red)
    assert state.appearance_stable
    state.observe(red, identities, prototypes, 2, 0.1)

    assert not state.check_appearance(blue)
    assert not state.appearance_stable
    # The video loop does not pass this quarantined feature to observe or optional cues.
    assert state.observations == 1

    assert not state.check_appearance(red)
    assert state.appearance_stable
    state.observe(red, identities, prototypes, 2, 0.1)
    assert state.name == "Alex"
    assert state.observations == 2


def test_video_quarantines_suspicious_crop_from_optional_cues(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    predictions = tmp_path / "predictions.json"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(
                xyxy=torch.tensor([[10, 5, 40, 55]]), id=torch.tensor([7]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def __init__(self):
            self.index = 0

        def encode_crops(self, crops):
            sequence = ([1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0])
            feature = torch.tensor([sequence[self.index]])
            self.index += 1
            return feature

    observed = {"kit": 0, "crops": 0}

    class Cues:
        read_numbers = False
        evidence_revocations = 0

        def __init__(self, args, identities, number_reader):
            pass

        def reset(self):
            pass

        def forget(self, track_id):
            pass

        def observe_kit(self, state, crop):
            observed["kit"] += 1

        def observe_crops(self, states, sampled_ids, crops, shot_index):
            observed["crops"] += len(crops)

        def candidates(self, state, matcher):
            return None, matcher.prototypes

    monkeypatch.setattr("experiments.soccernet_full_v2.optional_cues.OptionalCues", Cues)
    args = SimpleNamespace(
        video=source, output=output, predictions=predictions, ocr_numbers=True,
        lineup=None, tracker="botsort.yaml", person_class=0, conf=0.15, imgsz=640,
        device="cpu", sample_every=1, min_observations=2, min_margin=0.1,
        min_similarity=None, min_crop_side=10, track_ttl=60, max_frames=0,
        cut_threshold=0.22, cut_min_gap=1, no_cut_detection=True)
    run_video(args, detector=Detector(), matcher=Matcher())
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    assert observed == {"kit": 3, "crops": 3}
    assert payload["appearance_resets"] == 0
    assert payload["appearance_reset_events"] == []
    assert payload["quarantined_appearance_observations"] == 1
    assert payload["jnr_multiview"] is False


@pytest.mark.parametrize(("label_delay", "finalize_labels"), ((2, False), (0, True)))
def test_video_deferred_labels_backfill_early_unknowns(
        tmp_path, label_delay, finalize_labels):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    predictions = tmp_path / "predictions.json"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(
                xyxy=torch.tensor([[10, 5, 40, 55]]), id=torch.tensor([7]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def encode_crops(self, crops):
            return torch.tensor([[1.0, 0.0]])

    args = SimpleNamespace(
        video=source, output=output, predictions=predictions, ocr_numbers=False,
        lineup=None, tracker="botsort.yaml", person_class=0, conf=0.15, imgsz=640,
        device="cpu", sample_every=1, min_observations=2, min_margin=0.1,
        min_similarity=None, min_crop_side=10, track_ttl=3,
        label_delay_frames=label_delay, finalize_track_labels=finalize_labels,
        max_frames=0, cut_threshold=0.22, cut_min_gap=1, no_cut_detection=True)
    run_video(args, detector=Detector(), matcher=Matcher())
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    track = payload["tracks"][0]
    assert track["displayed"] == {"Alex": 4}
    assert payload["label_delay_frames"] == label_delay
    assert payload["finalize_track_labels"] is finalize_labels
    if finalize_labels:
        assert track["confirmed_number"] is None
        assert track["confirmed_team"] is None
        assert track["team_scores"] == {}
        assert track["team_observations"] == 0
        assert track["observations"] == 2
    capture = cv2.VideoCapture(str(output))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    capture.release()


def test_conflicting_confirmed_number_revokes_displayed_name():
    state = TrackState()
    state.name = "Alex"
    state.feature_sum = torch.tensor([1.0, 0.0])
    state.observations = 3
    observe_number(state, 9, 2)
    observe_number(state, 9, 2)
    assert state.number == 9
    assert revoke_conflicting_name(state, {"Alex": 7, "Blair": 9}, {})
    assert state.name is None
    assert state.number == 9
    assert state.feature_sum is None
    assert not revoke_conflicting_name(state, {"Alex": 7, "Blair": 9}, {})


def test_soft_number_confirmation_accumulates_only_after_two_frames():
    state = TrackState()
    prediction = {
        "uncertainty": 0.0,
        "number_probabilities": [0.05, 0.8, 0.1, 0.05],
    }
    observe_soft_number(state, prediction, {1, 2}, min_margin=0.8)
    assert state.number is None
    observe_soft_number(state, prediction, {1, 2}, min_margin=0.8)
    assert state.number == 1


def test_track_name_stays_fixed_after_enough_observations():
    state = TrackState()
    identities = ["Alex", "Blair"]
    prototypes = torch.eye(2)
    state.observe(torch.tensor([1.0, 0.0]), identities, prototypes, 2, 0.1)
    assert state.name is None
    state.observe(torch.tensor([1.0, 0.0]), identities, prototypes, 2, 0.1)
    assert state.name == "Alex"
    state.observe(torch.tensor([0.0, 1.0]), identities, prototypes, 2, 0.1)
    assert state.name == "Alex"


def test_visible_name_conflict_keeps_only_the_stronger_track():
    states = {
        1: TrackState(name="Alex", name_score=0.7, name_margin=0.2, observations=4),
        2: TrackState(name="Alex", name_score=0.8, name_margin=0.1, observations=3),
        3: TrackState(name="Blair", name_score=0.6, name_margin=0.1, observations=3),
    }

    labels, suppressed = visible_labels(states, [1, 2, 3], unique=True)

    assert labels == {1: "Unknown", 2: "Alex", 3: "Blair"}
    assert suppressed == 1
    assert visible_labels(states, [1, 2, 3], unique=False)[0] == {
        1: "Alex", 2: "Alex", 3: "Blair",
    }


def test_track_waits_for_repeated_identity_votes():
    state = TrackState()
    identities = ["Alex", "Blair"]
    prototypes = torch.eye(2)
    for feature in (torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]),
                    torch.tensor([1.0, 0.0])):
        state.observe(feature, identities, prototypes, 2, 0.1, min_agree=3)
    assert state.name is None
    state.observe(torch.tensor([1.0, 0.0]), identities, prototypes, 2, 0.1,
                  min_agree=3)
    assert state.name == "Alex"


def test_track_remains_unknown_until_both_gates_pass():
    state = TrackState()
    identities = ["Alex", "Blair"]
    prototypes = torch.eye(2)
    state.observe(torch.tensor([0.8, 0.6]), identities, prototypes, 2, 0.2, 0.94)
    state.observe(torch.tensor([0.8, 0.6]), identities, prototypes, 2, 0.2, 0.94)
    assert state.name is None
    state.observe(torch.tensor([1.0, 0.0]), identities, prototypes, 2, 0.2, 0.94)
    assert state.name is None
    state.observe(torch.tensor([1.0, 0.0]), identities, prototypes, 2, 0.2, 0.94)
    assert state.name == "Alex"


def test_track_uses_confirmed_ocr_number_as_candidate_gate():
    state = TrackState()
    identities = ["Alex", "Blair"]
    prototypes = torch.eye(2)
    observe_number(state, 7, 2)
    state.observe(torch.tensor([0.6, 0.8]), identities, prototypes,
                  2, 0.0, candidate_indices=[])
    assert state.name is None
    observe_number(state, 7, 2)
    assert state.number == 7
    state.observe(torch.tensor([0.6, 0.8]), identities, prototypes,
                  2, 0.0, candidate_indices=[0])
    assert state.name == "Alex"


def test_video_ocr_waits_for_two_reads_before_naming(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    numbers = tmp_path / "numbers.json"
    numbers.write_text(json.dumps({"Alex": 7, "Blair": 9}), encoding="utf-8")
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 120))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((120, 80, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(xyxy=torch.tensor([[5, 5, 75, 115]]), id=torch.tensor([1]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def encode_crops(self, crops):
            return torch.tensor([[0.6, 0.8] for _ in crops])

    labels = []
    monkeypatch.setattr(demo_video, "draw_player", lambda frame, box, label: labels.append(label))
    args = SimpleNamespace(video=source, output=output, roster_numbers=numbers,
                           ocr_numbers=True, require_ocr_number=True, min_ocr_votes=2,
                           lineup=None, tracker="bytetrack.yaml", person_class=0, conf=0.15,
                           imgsz=640, device="cpu", sample_every=1, min_observations=1,
                           min_margin=0.0, min_similarity=None, min_crop_side=10,
                           track_ttl=60, max_frames=0, cut_threshold=0.22,
                           cut_min_gap=1, no_cut_detection=True)
    run_video(args, detector=Detector(), matcher=Matcher(), number_reader=lambda crop: 7)
    assert labels == ["Unknown", "Alex", "Alex"]


def test_video_number_reader_can_stop_after_confirmation(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    predictions = tmp_path / "predictions.json"
    numbers = tmp_path / "numbers.json"
    numbers.write_text(json.dumps({"Alex": 7, "Blair": 9}), encoding="utf-8")
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 120))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((120, 80, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(
                xyxy=torch.tensor([[5, 5, 75, 115]]), id=torch.tensor([1]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def encode_crops(self, crops):
            return torch.tensor([[1.0, 0.0] for _ in crops])

    calls = []

    def reader(crop):
        calls.append(crop)
        return 7

    args = SimpleNamespace(
        video=source, output=output, predictions=predictions, roster_numbers=numbers,
        ocr_numbers=True, require_ocr_number=True, min_ocr_votes=2,
        stop_number_reader_after_confirmation=True, lineup=None,
        tracker="bytetrack.yaml", person_class=0, conf=0.15, imgsz=640,
        device="cpu", sample_every=1, min_observations=1, min_margin=0.0,
        min_similarity=None, min_crop_side=10, track_ttl=60, max_frames=0,
        cut_threshold=0.22, cut_min_gap=1, no_cut_detection=True)
    run_video(args, detector=Detector(), matcher=Matcher(), number_reader=reader)
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    assert len(calls) == 2
    assert payload["number_reader_crops"] == 2
    assert payload["number_reader_skipped_crops"] == 2
    assert payload["tracks"][0]["displayed"] == {"Alex": 3, "Unknown": 1}


def test_video_can_defer_reid_while_number_reader_keeps_full_cadence(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    predictions = tmp_path / "predictions.json"
    numbers = tmp_path / "numbers.json"
    numbers.write_text(json.dumps({"Alex": 7, "Blair": 9}), encoding="utf-8")
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 120))
    assert writer.isOpened()
    for _ in range(6):
        writer.write(np.zeros((120, 80, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(
                xyxy=torch.tensor([[5, 5, 75, 115]]), id=torch.tensor([1]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def __init__(self):
            self.crops = 0

        def encode_crops(self, crops):
            self.crops += len(crops)
            return torch.tensor([[1.0, 0.0] for _ in crops])

    reads = []

    def reader(crop):
        reads.append(crop)
        return None

    matcher = Matcher()
    args = SimpleNamespace(
        video=source, output=output, predictions=predictions, roster_numbers=numbers,
        ocr_numbers=True, require_ocr_number=True, min_ocr_votes=2,
        number_pending_reid_sample_every=4, lineup=None,
        tracker="bytetrack.yaml", person_class=0, conf=0.15, imgsz=640,
        device="cpu", sample_every=1, min_observations=2, min_margin=0.0,
        min_similarity=None, min_crop_side=10, track_ttl=60, max_frames=0,
        cut_threshold=0.22, cut_min_gap=1, no_cut_detection=True)
    run_video(args, detector=Detector(), matcher=matcher, number_reader=reader)
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    assert len(reads) == 6
    assert matcher.crops == 4
    assert payload["number_reader_crops"] == 6
    assert payload["reid_crops"] == 4
    assert payload["reid_skipped_crops"] == 2
    assert payload["number_pending_reid_sample_every"] == 4
    assert payload["tracks"][0]["displayed"] == {"Unknown": 6}


def test_pending_number_confirmation_promotes_crop_to_reid_immediately(
        tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    numbers = tmp_path / "numbers.json"
    numbers.write_text(json.dumps({"Alex": 7, "Blair": 9}), encoding="utf-8")
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 120))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((120, 80, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(
                xyxy=torch.tensor([[5, 5, 75, 115]]), id=torch.tensor([1]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def encode_crops(self, crops):
            return torch.tensor([[1.0, 0.0] for _ in crops])

    readings = iter((None, 7, 7))
    labels = []
    monkeypatch.setattr(demo_video, "draw_player", lambda frame, box, label: labels.append(label))
    args = SimpleNamespace(
        video=source, output=output, roster_numbers=numbers,
        ocr_numbers=True, require_ocr_number=True, min_ocr_votes=1,
        number_pending_reid_sample_every=3, lineup=None,
        tracker="bytetrack.yaml", person_class=0, conf=0.15, imgsz=640,
        device="cpu", sample_every=1, min_observations=1, min_margin=0.0,
        min_similarity=None, min_crop_side=10, track_ttl=60, max_frames=0,
        cut_threshold=0.22, cut_min_gap=1, no_cut_detection=True)
    run_video(
        args, detector=Detector(), matcher=Matcher(),
        number_reader=lambda crop: next(readings))
    assert labels == ["Unknown", "Alex", "Alex"]


def test_video_can_sample_named_tracks_less_often(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    predictions = tmp_path / "predictions.json"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 120))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((120, 80, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(
                xyxy=torch.tensor([[5, 5, 75, 115]]), id=torch.tensor([1]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def __init__(self):
            self.crops = 0

        def encode_crops(self, crops):
            self.crops += len(crops)
            return torch.tensor([[1.0, 0.0] for _ in crops])

    matcher = Matcher()
    args = SimpleNamespace(
        video=source, output=output, predictions=predictions, lineup=None,
        ocr_numbers=False, tracker="bytetrack.yaml", person_class=0, conf=0.15,
        imgsz=640, device="cpu", sample_every=1, named_sample_every=2,
        min_observations=1, min_margin=0.0, min_similarity=None, min_crop_side=10,
        track_ttl=60, max_frames=0, cut_threshold=0.22, cut_min_gap=1,
        no_cut_detection=True)
    run_video(args, detector=Detector(), matcher=matcher)
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    assert matcher.crops == 3
    assert payload["reid_crops"] == 3
    assert payload["reid_skipped_crops"] == 2
    assert payload["tracks"][0]["displayed"] == {"Alex": 5}


def test_video_can_require_larger_crops_after_naming(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    predictions = tmp_path / "predictions.json"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 120))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((120, 80, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(
                xyxy=torch.tensor([[10, 5, 70, 115]]), id=torch.tensor([1]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def __init__(self):
            self.crops = 0

        def encode_crops(self, crops):
            self.crops += len(crops)
            return torch.tensor([[1.0, 0.0] for _ in crops])

    matcher = Matcher()
    args = SimpleNamespace(
        video=source, output=output, predictions=predictions, lineup=None,
        ocr_numbers=False, tracker="bytetrack.yaml", person_class=0, conf=0.15,
        imgsz=640, device="cpu", sample_every=1, min_observations=1,
        min_margin=0.0, min_similarity=None, min_crop_side=50,
        named_min_crop_side=70, track_ttl=60, max_frames=0,
        cut_threshold=0.22, cut_min_gap=1, no_cut_detection=True)
    run_video(args, detector=Detector(), matcher=matcher)
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    assert matcher.crops == 1
    assert payload["reid_crops"] == 1
    assert payload["reid_quality_skipped_crops"] == 3
    assert payload["tracks"][0]["displayed"] == {"Alex": 4}


def test_team_switch_guard_runs_when_named_reid_crop_is_skipped(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    predictions = tmp_path / "predictions.json"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 120))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((120, 80, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(
                xyxy=torch.tensor([[10, 5, 70, 115]]), id=torch.tensor([1]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def __init__(self):
            self.crops = 0

        def encode_crops(self, crops):
            self.crops += len(crops)
            return torch.tensor([[1.0, 0.0] for _ in crops])

    class Cues:
        read_numbers = False
        evidence_revocations = 0
        kit_observations = 0

        def __init__(self, args, identities, number_reader):
            self.checks = 0

        def reset(self):
            pass

        def forget(self, track_id):
            pass

        def detect_team_switch(self, state, crop, *args):
            self.checks += 1
            return ({"previous_team": "A", "new_team": "B"}
                    if self.checks == 3 else None)

        def observe_kit(self, state, crop):
            type(self).kit_observations += 1

        def observe_crops(self, states, sampled_ids, crops, shot_index):
            pass

        def candidates(self, state, matcher):
            return None, matcher.prototypes

    monkeypatch.setattr("experiments.soccernet_full_v2.optional_cues.OptionalCues", Cues)
    matcher = Matcher()
    args = SimpleNamespace(
        video=source, output=output, predictions=predictions, lineup=tmp_path / "lineup.json",
        ocr_numbers=False, team_switch_reset=True, tracker="bytetrack.yaml",
        person_class=0, conf=0.15, imgsz=640, device="cpu", sample_every=1,
        named_sample_every=2, min_observations=1, min_margin=0.0,
        min_similarity=None, min_crop_side=50, named_min_crop_side=80,
        track_ttl=60, max_frames=0, cut_threshold=0.22, cut_min_gap=1,
        no_cut_detection=True)
    run_video(args, detector=Detector(), matcher=matcher)
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    assert payload["team_switch_checks"] == 3
    assert payload["team_switch_resets"] == 1
    assert payload["team_switch_reset_events"][0]["frame"] == 2
    assert Cues.kit_observations == 3
    assert matcher.crops == 2


def test_shot_cut_detector_ignores_small_brightness_change():
    detector = ShotCutDetector()
    assert not detector.update(np.full((64, 64, 3), 80, dtype=np.uint8), 0)
    assert not detector.update(np.full((64, 64, 3), 90, dtype=np.uint8), 1)
    assert detector.update(np.full((64, 64, 3), 140, dtype=np.uint8), 2)


def test_fast_shot_cut_detector_uses_same_threshold_contract():
    detector = ShotCutDetector(fast=True)
    assert not detector.update(np.full((64, 64, 3), 80, dtype=np.uint8), 0)
    assert not detector.update(np.full((64, 64, 3), 90, dtype=np.uint8), 1)
    assert detector.update(np.full((64, 64, 3), 140, dtype=np.uint8), 2)


def test_video_tracks_each_frame_and_writes_output(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    predictions = tmp_path / "predictions.json"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def __init__(self):
            self.calls = 0

        def track(self, frame, **kwargs):
            assert kwargs["persist"] is True
            self.calls += 1
            boxes = SimpleNamespace(xyxy=torch.tensor([[10, 5, 40, 55]]), id=torch.tensor([7]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def encode_crops(self, crops):
            return torch.tensor([[1.0, 0.0] for _ in crops])

    detector = Detector()
    args = SimpleNamespace(video=source, output=output, detector=None, checkpoint=None,
                           predictions=predictions,
                           roster=None, device="cpu", tracker="bytetrack.yaml", person_class=0,
                           conf=0.15, imgsz=640, sample_every=1, min_observations=2,
                           min_margin=0.1, min_similarity=None, min_crop_side=10, track_ttl=60, max_frames=0,
                           cut_threshold=0.22, cut_min_gap=1, no_cut_detection=False)
    run_video(args, detector=detector, matcher=Matcher())
    result = cv2.VideoCapture(str(output))
    assert result.isOpened()
    assert int(result.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    assert detector.calls == 4
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    assert payload["frames_processed"] == 4
    assert payload["roster_cache_hit"] is False
    assert payload["tracking_settings"]["tracker"] == "bytetrack.yaml"
    assert "detector_batch_size" not in payload["tracking_settings"]
    assert payload["tracks"][0]["displayed"] == {"Unknown": 1, "Alex": 3}
    result.release()


def test_video_batches_detector_but_tracks_every_frame(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    predictions = tmp_path / "predictions.json"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    for value in range(5):
        writer.write(np.full((64, 64, 3), value * 10, dtype=np.uint8))
    writer.release()

    class Detector:
        def __init__(self):
            self.batch_sizes = []

        def track(self, source, **kwargs):
            frames = source if isinstance(source, list) else [source]
            self.batch_sizes.append(len(frames))
            return [SimpleNamespace(boxes=SimpleNamespace(
                xyxy=torch.tensor([[10, 5, 40, 55]]), id=torch.tensor([7])))
                    for _ in frames]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def encode_crops(self, crops):
            return torch.tensor([[1.0, 0.0] for _ in crops])

    detector = Detector()
    args = SimpleNamespace(
        video=source, output=output, predictions=predictions, ocr_numbers=False,
        lineup=None, tracker="botsort.yaml", person_class=0, conf=0.15, imgsz=640,
        device="cpu", detector_batch_size=2, sample_every=1, min_observations=1,
        min_margin=0.0, min_similarity=None, min_crop_side=10, track_ttl=60,
        max_frames=0, cut_threshold=0.22, cut_min_gap=1, no_cut_detection=True)
    run_video(args, detector=detector, matcher=Matcher())
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    assert detector.batch_sizes == [2, 2, 1]
    assert payload["frames_processed"] == 5
    assert payload["detector_batch_size"] == 2
    assert payload["tracking_settings"]["detector_batch_size"] == 2
    assert payload["tracks"][0]["displayed"] == {"Alex": 5}


def test_preview_shows_annotated_frames_and_stops_cleanly(tmp_path, monkeypatch):
    from experiments.soccernet_full_v2 import preview as preview_module

    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    predictions = tmp_path / "predictions.json"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    class Detector:
        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(xyxy=torch.tensor([[10, 5, 40, 55]]), id=torch.tensor([7]))
            return [SimpleNamespace(boxes=boxes)]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def encode_crops(self, crops):
            return torch.tensor([[1.0, 0.0] for _ in crops])

    class Preview:
        def __init__(self):
            self.frames = []
            self.opened = False
            self.closed = False

        def open(self):
            self.opened = True

        def show(self, frame):
            self.frames.append(frame.copy())
            return len(self.frames) < 2

        def close(self):
            self.closed = True

    preview = Preview()
    monkeypatch.setattr(preview_module, "VideoPreview", lambda max_width: preview)
    args = SimpleNamespace(video=source, output=output, predictions=predictions,
                           preview=True, preview_max_width=64, device="cpu",
                           tracker="bytetrack.yaml", person_class=0, conf=0.15,
                           imgsz=640, sample_every=1, min_observations=1,
                           min_margin=0.1, min_similarity=None, min_crop_side=10,
                           track_ttl=60, max_frames=0, cut_threshold=0.22,
                           cut_min_gap=1, no_cut_detection=True)
    run_video(args, detector=Detector(), matcher=Matcher())
    capture = cv2.VideoCapture(str(output))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
    capture.release()
    assert preview.opened and preview.closed
    assert len(preview.frames) == 2
    assert np.any(preview.frames[0][25:50, 10:41] != 0)
    assert json.loads(predictions.read_text(encoding="utf-8"))["preview_stopped"]


def test_preview_open_failure_does_not_create_output(tmp_path, monkeypatch):
    from experiments.soccernet_full_v2 import preview as preview_module

    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    class Preview:
        closed = False

        def open(self):
            raise RuntimeError("No graphical desktop")

        def close(self):
            self.closed = True

    preview = Preview()
    monkeypatch.setattr(preview_module, "VideoPreview", lambda max_width: preview)
    args = SimpleNamespace(video=source, output=output, preview=True,
                           preview_max_width=64)
    with pytest.raises(RuntimeError, match="No graphical desktop"):
        run_video(args, detector=object(), matcher=SimpleNamespace(identities=["Alex", "Blair"]))
    assert preview.closed
    assert not output.exists()


def test_shot_cut_resets_tracker_and_name(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    for brightness in [0, 0, 0, 255, 255, 255]:
        writer.write(np.full((64, 64, 3), brightness, dtype=np.uint8))
    writer.release()

    class Tracker:
        resets = 0

        def reset(self):
            self.resets += 1

    class Detector:
        def __init__(self):
            self.tracker = Tracker()
            self.predictor = SimpleNamespace(trackers=[self.tracker])
            self.batch_sizes = []

        def track(self, source, **kwargs):
            frames = source if isinstance(source, list) else [source]
            self.batch_sizes.append(len(frames))
            return [SimpleNamespace(boxes=SimpleNamespace(
                xyxy=torch.tensor([[10, 5, 40, 55]]), id=torch.tensor([7])))
                    for _ in frames]

    class Matcher:
        identities = ["Alex", "Blair"]
        prototypes = torch.eye(2)

        def encode_crops(self, crops):
            return torch.tensor([[1.0, 0.0] if crop.mean() < 128 else [0.0, 1.0] for crop in crops])

    labels = []
    monkeypatch.setattr(demo_video, "draw_player", lambda frame, box, label: labels.append(label))
    detector = Detector()
    args = SimpleNamespace(video=source, output=output, detector=None, checkpoint=None,
                           roster=None, device="cpu", tracker="bytetrack.yaml", person_class=0,
                           conf=0.15, imgsz=640, detector_batch_size=4,
                           sample_every=1, min_observations=2,
                           min_margin=0.1, min_similarity=None, min_crop_side=10, track_ttl=60, max_frames=0,
                           cut_threshold=0.22, cut_min_gap=1, no_cut_detection=False)
    run_video(args, detector=detector, matcher=Matcher())
    assert labels == ["Unknown", "Alex", "Alex", "Unknown", "Blair", "Blair"]
    assert detector.batch_sizes == [3, 3]
    assert detector.tracker.resets == 1
    assert "shot cuts: [3]" in capsys.readouterr().out
