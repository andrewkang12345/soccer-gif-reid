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

Use a continuous clip you are allowed to use and reference photos that are separate from that clip. Crop each photo to one player. For the SoccerNet train/validation crop examples, download the data and v8 checkpoint archives in [DATA.md](../../DATA.md); no video or roster folder is needed for those commands. For a new match, obtain the clip, photos, and detector weights separately under their respective terms. The local Arsenal–City clip and images are not distributed in Git. The example files here are templates, not a verified lineup for that match.

To try optional team filtering or number reading, copy `lineup.example.json` and `roster_numbers.example.json` to your own files. Replace every example player name with the exact matching roster-folder name. Add all roster players to the lineup and number map, including substitutes if their photos are in the roster. For manual kit colors, the current code accepts only `red` and `sky_blue`; use this mode only when the clip shows those colors. `--auto-team` uses lineup teams but learns colors from number-confirmed tracks; it also requires number reading. Neither option is a measured accuracy improvement.

The basic demo uses the v8 checkpoint at `runs/soccernet_full_v8/best.pt` and a separate person detector. If your detector file is absent, install the `video` extra and, while online, run `python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"` from the repository root. Then pass `--detector yolo11n.pt`. This may download third-party weights; check their license before redistributing them. To reproduce a particular annotated video, teammates also need the same clip, cropped roster photos, detector and v8 weights, and CLI options. Code alone cannot reproduce its labels.
