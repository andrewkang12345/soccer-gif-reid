import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from experiments.soccernet_full_v2 import demo_video
from experiments.soccernet_full_v2.demo_video import (
    ShotCutDetector, TrackState, run_video,
)
from experiments.soccernet_full_v2.optional_cues import (
    fuse_number_prototypes, load_lineup, observe_kit, observe_number,
    revoke_conflicting_name, shirt_color_scores,
)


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
    assert state.team is None
    observe_kit(state, red, kits)
    assert state.team == "Arsenal"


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


def test_auto_team_colors_learn_from_unique_number_anchors_only():
    from experiments.soccernet_full_v2.team_color import AutoTeamColors, shirt_descriptor

    teams = {"Alex": "Arsenal", "Casey": "Arsenal", "Blair": "City", "Drew": "City"}
    colors = AutoTeamColors(teams, {"Alex": 7, "Casey": 9, "Blair": 9, "Drew": 8})
    red = shirt_descriptor(np.full((80, 40, 3), (0, 0, 210), dtype=np.uint8))
    blue = shirt_descriptor(np.full((80, 40, 3), (220, 140, 60), dtype=np.uint8))
    black = shirt_descriptor(np.zeros((80, 40, 3), dtype=np.uint8))
    colors.observe(1, 7, red)
    colors.observe(2, 9, blue)
    assert colors.predict(red) is None
    colors.observe(3, 8, blue)
    assert colors.predict(red) == "Arsenal"
    assert colors.predict(blue) == "City"
    assert colors.predict(black) is None
    colors.forget(3)
    assert colors.predict(red) is None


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
    assert state.check_appearance(torch.tensor([0.0, 1.0]))
    assert state.name is None
    for feature in (torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0])):
        state.observe(feature, identities, prototypes, 2, 0.1)
    assert state.name == "Blair"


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


def test_shot_cut_detector_ignores_small_brightness_change():
    detector = ShotCutDetector()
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
    assert payload["tracks"][0]["displayed"] == {"Unknown": 1, "Alex": 3}
    result.release()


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

        def track(self, frame, **kwargs):
            boxes = SimpleNamespace(xyxy=torch.tensor([[10, 5, 40, 55]]), id=torch.tensor([7]))
            return [SimpleNamespace(boxes=boxes)]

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
                           conf=0.15, imgsz=640, sample_every=1, min_observations=2,
                           min_margin=0.1, min_similarity=None, min_crop_side=10, track_ttl=60, max_frames=0,
                           cut_threshold=0.22, cut_min_gap=1, no_cut_detection=False)
    run_video(args, detector=detector, matcher=Matcher())
    assert labels == ["Unknown", "Alex", "Alex", "Unknown", "Blair", "Blair"]
    assert detector.tracker.resets == 1
    assert "shot cuts: [3]" in capsys.readouterr().out
