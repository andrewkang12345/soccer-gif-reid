"""Select horizontal-flip TTA weight on validation, then score test once."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import ImageOps
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from experiments.ap3d_no_quality_v2.evaluate import load_model
from soccer_gif_reid.augment import preprocess
from soccer_gif_reid.common import atomic_json, atomic_write, digest_file, read_rgb

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import linear_assignment, sinkhorn_scores
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .views import UPPER_BODY_FRACTION, fuse_global_local, upper_body


WEIGHTS = tuple(float(value) for value in np.round(np.arange(0, 1.01, 0.1), 1))


class FlippedImages(Dataset):
    def __init__(self, paths, body_fraction=1.0):
        self.paths = [Path(path) for path in paths]
        self.body_fraction = body_fraction

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = read_rgb(self.paths[index])
        if self.body_fraction < 1:
            image = upper_body(image, self.body_fraction)
        return preprocess(ImageOps.mirror(image))


@torch.inference_mode()
def encode(model, paths, body_fraction, device, batch_size):
    output = []
    dataset = FlippedImages(paths, body_fraction)
    for images in DataLoader(dataset, batch_size=batch_size, num_workers=0):
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16,
                            enabled=str(device).startswith("cuda")):
            output.append(model(images.to(device)).float().cpu())
    return F.normalize(torch.cat(output), dim=-1)


def cached(model, paths, path, fingerprint, body_fraction, device, batch_size):
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("fingerprint") == fingerprint and saved.get("paths") == paths:
            return F.normalize(saved["features"].float(), dim=-1)
    features = encode(model, paths, body_fraction, device, batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, lambda target: torch.save({
        "features": features, "paths": paths, "fingerprint": fingerprint,
    }, target))
    return features


def score(loaded, query, references):
    _, _, anchors, query_rows, reference_rows = loaded
    by_identity = defaultdict(list)
    for index, row in enumerate(reference_rows):
        by_identity[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in by_identity.items()}
    numbers = {}
    games = defaultdict(list)
    for index, row in enumerate(query_rows):
        numbers.setdefault(row["pid"], number_label(row.get("number")))
        games[row["game"]].append(index)

    ranks, assignment_hits = [], []
    for indices in games.values():
        roster = sorted({query_rows[index]["pid"] for index in indices
                         if query_rows[index]["pid"] in photos})
        prototypes = torch.stack([
            F.normalize(0.4 * photos[pid] + 0.6 * anchors[numbers[pid]], dim=0)
            for pid in roster
        ])
        grouped = defaultdict(list)
        for index in indices:
            grouped[query_rows[index]["pid"]].append(index)
        score_rows, truths = [], []
        for pid, group in sorted(grouped.items()):
            if pid not in photos:
                continue
            frame_scores = query[group] @ prototypes.T
            frame_weights = torch.softmax(10 * frame_scores, dim=0)
            score_rows.append((frame_weights * frame_scores).sum(0))
            truths.append(roster.index(pid))
        scores = sinkhorn_scores(torch.stack(score_rows).numpy(), 40, 20)
        assignment = linear_assignment(-scores)
        for row, truth in enumerate(truths):
            order = np.argsort(-scores[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            assignment_hits.append(assignment[row] == truth)
    return {**metrics(ranks), "assignment_rank1": float(np.mean(assignment_hits))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--flip-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/flip_tta_cache")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/soccernet_full_v2/flip_tta_ablation.json")
    parser.add_argument("--device", help="Defaults to the accelerator type in feature-cache")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    saved = torch.load(args.feature_cache / "val_query.pt", map_location="cpu",
                       weights_only=True)
    feature_device = saved.get("fingerprint", {}).get("device_type")
    if feature_device is None:
        raise ValueError("Feature cache has no device fingerprint")
    device = args.device or feature_device
    if torch.device(device).type != feature_device:
        raise ValueError("Flip-TTA device type must match the global feature cache")
    model, payload = load_model(args.run / "best.pt", device)
    if payload.get("kind") != "clip":
        raise ValueError("Flip TTA evaluation requires a CLIP checkpoint")

    loaded = {}
    features = {}
    for split in ("val", "test"):
        loaded[split] = load_cached(
            args.run, args.feature_cache, split, rows)[:-1]
        features[split] = {}
        for domain, position in (("query", 0), ("reference", 1)):
            selected = [row for row in rows
                        if row["split"] == split and row["domain"] == domain]
            paths = [row["path"] for row in selected]
            global_features = loaded[split][position]
            local_features = torch.load(
                args.local_cache / f"{split}_{domain}.pt", map_location="cpu",
                weights_only=True)["features"].float()
            original = fuse_global_local(global_features, local_features, 0.4)
            flipped_views = []
            for view, fraction in (("global", 1.0), ("upper", UPPER_BODY_FRACTION)):
                fingerprint = {
                    "checkpoint_sha256": digest_file(args.run / "best.pt"),
                    "manifest_sha256": digest_file(manifest),
                    "device_type": torch.device(device).type,
                    "preprocess": f"horizontal_flip_{view}_letterbox_clip_224_v1",
                }
                flipped_views.append(cached(
                    model, paths, args.flip_cache / f"{split}_{domain}_{view}.pt",
                    fingerprint, fraction, device, args.batch_size))
            flipped = fuse_global_local(*flipped_views, 0.4)
            features[split][domain] = (original, flipped)

    def blended(split, domain, weight):
        original, flipped = features[split][domain]
        return F.normalize((1 - weight) * original + weight * flipped, dim=-1)

    validation = {(query_weight, reference_weight): score(
        loaded["val"], blended("val", "query", query_weight),
        blended("val", "reference", reference_weight))
        for query_weight in WEIGHTS for reference_weight in WEIGHTS}
    chosen = max(validation, key=lambda weights: (
        validation[weights]["MRR"], validation[weights]["rank1"],
        validation[weights]["assignment_rank1"],
        -sum(weights), -weights[0], -weights[1]))
    report = {
        "selection": "Separate query/reference TTA weights selected on validation MRR; test scored once.",
        "checkpoint": str(args.run / "best.pt"),
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "manifest_sha256": digest_file(manifest),
        "flip_cache": str(args.flip_cache),
        "weights": WEIGHTS,
        "chosen_query_weight": chosen[0],
        "chosen_reference_weight": chosen[1],
        "validation_sweep": {
            f"query_{query_weight:g}_reference_{reference_weight:g}": result
            for (query_weight, reference_weight), result in validation.items()
        },
        "test": {
            "original": score(
                loaded["test"], blended("test", "query", 0),
                blended("test", "reference", 0)),
            "flip_tta": score(
                loaded["test"], blended("test", "query", chosen[0]),
                blended("test", "reference", chosen[1])),
        },
        "recipe": {
            "views": ["full_player", f"upper_{UPPER_BODY_FRACTION:g}"],
            "augmentation": "horizontal_flip_before_letterbox",
            "local_feature_weight": 0.4,
            "photo_weight": 0.4,
            "score_pool_temperature": 10,
            "score_normalization": "sinkhorn40x20",
        },
        "caveats": [
            "This doubles encoding on top of the two-view global/local pipeline.",
            "The test split was reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
