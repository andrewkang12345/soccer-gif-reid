"""Export tracked player crops for a human-labelled external-video evaluation."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from .demo_video import ShotCutDetector, tracked_frame_results, tracking_settings
from soccer_gif_reid.common import digest_file


def choose_samples(samples, count=3, min_gap=12):
    selected = []
    for sample in sorted(samples, key=lambda item: item[0], reverse=True):
        if all(abs(sample[1] - previous[1]) >= min_gap for previous in selected):
            selected.append(sample)
        if len(selected) == count:
            break
    return sorted(selected, key=lambda item: item[1])


def retain_sample(samples, candidate, count=3, min_gap=12):
    nearby = next((index for index, sample in enumerate(samples)
                   if abs(sample[1] - candidate[1]) < min_gap), None)
    if nearby is not None:
        if candidate[0] > samples[nearby][0]:
            samples[nearby] = candidate
    elif len(samples) < count:
        samples.append(candidate)
    else:
        smallest = min(range(len(samples)), key=lambda index: samples[index][0])
        if candidate[0] > samples[smallest][0]:
            samples[smallest] = candidate


def write_sheets(rows, output, page_size=15):
    for page_start in range(0, len(rows), page_size):
        page = rows[page_start:page_start + page_size]
        width, height = 230, 175
        sheet = Image.new("RGB", (width * 5, height * len(page)), "white")
        draw = ImageDraw.Draw(sheet)
        for row_index, row in enumerate(page):
            label = f"shot {row['shot']}  ID {row['track_id']}"
            draw.text((8, row_index * height + 10), label, fill="black")
            draw.text((8, row_index * height + 30),
                      f"frames {row['first_frame']}-{row['last_frame']}", fill="black")
            for image_index, path in enumerate([row["context_path"], *row["paths"]], 1):
                with Image.open(path) as source:
                    image = source.convert("RGB")
                image.thumbnail((width - 10, height - 25))
                x = image_index * width + (width - image.width) // 2
                y = row_index * height + (height - image.height) // 2
                sheet.paste(image, (x, y))
                draw.text((image_index * width + 8, row_index * height + height - 17),
                          "context" if image_index == 1 else path.stem.split("_")[-1],
                          fill="black")
        sheet.save(output / f"sheet_{page_start // page_size + 1:02d}.jpg", quality=90)


def export(args):
    from ultralytics import YOLO

    detector = YOLO(str(args.detector))
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {args.video}")
    args.output.mkdir(parents=True, exist_ok=True)
    crops_dir = args.output / "crops"
    crops_dir.mkdir(exist_ok=True)
    tracks = defaultdict(lambda: {"first": None, "last": None, "frames": 0, "samples": []})
    cut_detector = ShotCutDetector(
        args.cut_threshold, args.cut_min_gap,
        getattr(args, "fast_cut_detection", False))
    shot_index = 0
    frame_index = 0
    try:
        for frame, shot_cut, tracked_rows in tracked_frame_results(
                capture, detector, args, cut_detector):
            if shot_cut:
                shot_index += 1
            if tracked_rows:
                for coordinates, track_id in tracked_rows:
                    x1, y1, x2, y2 = coordinates
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    track = tracks[(shot_index, track_id)]
                    track["first"] = frame_index if track["first"] is None else track["first"]
                    track["last"] = frame_index
                    track["frames"] += 1
                    if (frame_index % args.sample_every == 0 and
                            min(x2 - x1, y2 - y1) >= args.min_crop_side):
                        crop = frame[y1:y2, x1:x2].copy()
                        area = (x2 - x1) * (y2 - y1)
                        retain_sample(track["samples"], (area, frame_index, crop,
                                                         (x1, y1, x2, y2)))
            frame_index += 1
    finally:
        capture.release()

    ranked = sorted(((key, value) for key, value in tracks.items() if value["samples"]),
                    key=lambda item: item[1]["frames"] * max(sample[0] for sample in item[1]["samples"]),
                    reverse=True)
    if args.max_tracks:
        ranked = ranked[:args.max_tracks]
    rows = []
    context_capture = cv2.VideoCapture(str(args.video))
    for (shot, track_id), track in ranked:
        paths = []
        selected = choose_samples(track["samples"])
        for _, sample_frame, crop, _ in selected:
            path = crops_dir / f"shot{shot:02d}_track{track_id:03d}_frame{sample_frame:04d}.jpg"
            cv2.imwrite(str(path), crop)
            paths.append(path)
        _, context_frame, _, box = max(selected, key=lambda sample: sample[0])
        context_capture.set(cv2.CAP_PROP_POS_FRAMES, context_frame)
        ok, frame = context_capture.read()
        if not ok:
            raise ValueError(f"Could not read review frame {context_frame}")
        cv2.rectangle(frame, box[:2], box[2:], (0, 220, 255), 3)
        context_path = crops_dir / f"shot{shot:02d}_track{track_id:03d}_context.jpg"
        cv2.imwrite(str(context_path), frame)
        rows.append({"shot": shot, "track_id": track_id,
                     "first_frame": track["first"], "last_frame": track["last"],
                     "frames_seen": track["frames"], "paths": paths,
                     "context_path": context_path})
    context_capture.release()
    write_sheets(rows, args.output)
    with (args.output / "labels.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("shot", "track_id", "first_frame", "last_frame", "frames_seen",
                         "context_path", "sample_paths", "true_name_or_unknown", "notes"))
        for row in rows:
            writer.writerow((row["shot"], row["track_id"], row["first_frame"],
                             row["last_frame"], row["frames_seen"], row["context_path"],
                             ";".join(str(path) for path in row["paths"]), "", ""))
    (args.output / "metadata.json").write_text(json.dumps({
        "video_sha256": digest_file(args.video), "frames_processed": frame_index,
        "detected_tracks": len(tracks), "exported_tracks": len(rows),
        "max_tracks": args.max_tracks, "min_crop_side": args.min_crop_side,
        "tracking_settings": tracking_settings(args),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(rows)} tracks from {frame_index} frames to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tracker", default="botsort.yaml")
    parser.add_argument("--person-class", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--detector-batch-size", type=int, default=1)
    parser.add_argument("--cut-threshold", type=float, default=0.18)
    parser.add_argument("--cut-min-gap", type=int, default=8)
    parser.add_argument("--no-cut-detection", action="store_true")
    parser.add_argument("--fast-cut-detection", action="store_true")
    parser.add_argument("--max-frames", type=int, default=360)
    parser.add_argument("--max-tracks", type=int, default=40)
    parser.add_argument("--sample-every", type=int, default=6)
    parser.add_argument("--min-crop-side", type=int, default=30)
    args = parser.parse_args()
    if not args.video.is_file() or not args.detector.is_file():
        parser.error("Video and detector weights must exist")
    if (args.max_frames < 0 or args.max_tracks < 0 or args.sample_every < 1 or
            args.min_crop_side < 1 or args.detector_batch_size < 1):
        parser.error("Frame count must be nonnegative; other limits must be positive")
    if not 0 <= args.conf <= 1 or args.imgsz < 1 or args.person_class < 0:
        parser.error("Confidence must be in [0, 1]; image size must be positive")
    if not 0 < args.cut_threshold <= 1 or args.cut_min_gap < 1:
        parser.error("Cut threshold must be in (0, 1] and minimum gap must be positive")
    export(args)


if __name__ == "__main__":
    main()
