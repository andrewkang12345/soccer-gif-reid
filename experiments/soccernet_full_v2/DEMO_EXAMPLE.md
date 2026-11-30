# Video demo inputs

This folder contains examples of the optional metadata files. It does not include a match video, player photos, or weights. The basic video command in the root [README](../../README.md) does not need either JSON file.

Prepare your own files in this layout (the names and locations are up to you):

```text
video.mp4
roster/
  Alex Example/
    photo_1.jpg
  Casey Example/
    photo_1.jpg
detector.pt
```

Use a continuous clip and separate reference photos, each cropped to one player. For the
SoccerNet train and validation crop examples, download the data and v8 checkpoints in
[DATA.md](../../DATA.md). The [Arsenal–City bundle](../../demo_assets/arsenal_city/README.md)
contains its own clip, roster photos, and lineup files. The examples in this directory are
templates for preparing a new match.

To try optional team filtering or number reading, copy `lineup.example.json` and `roster_numbers.example.json` to your own files. Replace every example player name with the exact matching roster-folder name. Add all roster players to the lineup and number map, including substitutes if their photos are in the roster. For manual kit colors, the current code accepts only `red` and `sky_blue`; use this mode only when the clip shows those colors. `--auto-team` uses lineup teams but learns colors from number-confirmed tracks; it also requires number reading. Neither option is a measured accuracy improvement.

The basic demo uses the v8 checkpoint at `runs/soccernet_full_v8/best.pt` and a separate person detector. If your detector file is absent, install the `video` extra and, while online, run `python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"` from the repository root. Then pass `--detector yolo11n.pt`. This may download third-party weights; check their license before redistributing them. To reproduce a particular annotated video, teammates also need the same clip, cropped roster photos, detector and v8 weights, and CLI options. Code alone cannot reproduce its labels.
