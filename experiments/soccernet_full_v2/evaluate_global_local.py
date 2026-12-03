"""Select global/upper-body feature fusion on validation, then score test once."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiments.ap3d_no_quality_v2.evaluate import load_model
from soccer_gif_reid.common import atomic_json, atomic_write, digest_file

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import linear_assignment, sinkhorn_scores
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .views import UPPER_BODY_FRACTION, UpperBodyImages, fuse_global_local


WEIGHTS = tuple(float(value) for value in np.round(np.arange(0, 1.01, 0.1), 1))


@torch.inference_mode()
def encode_upper(model, paths, device, batch_size):
    output = []
    for images in DataLoader(UpperBodyImages(paths), batch_size=batch_size, num_workers=0):
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16,
                            enabled=str(device).startswith("cuda")):
            output.append(model(images.to(device)).float().cpu())
    return F.normalize(torch.cat(output), dim=-1)


def cached_upper(model, paths, path, fingerprint, device, batch_size):
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("fingerprint") == fingerprint and saved.get("paths") == paths:
            return F.normalize(saved["features"].float(), dim=-1)
    features = encode_upper(model, paths, device, batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, lambda target: torch.save({
        "features": features, "paths": paths, "fingerprint": fingerprint,
    }, target))
    return features


def score_split(loaded, upper_query, upper_references, local_weight):
    query, references, anchors, query_rows, reference_rows = loaded
    query = fuse_global_local(query, upper_query, local_weight)
    references = fuse_global_local(references, upper_references, local_weight)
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
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/soccernet_full_v2/global_local_ablation.json")
    parser.add_argument("--device", help="Defaults to the accelerator type recorded in feature-cache")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    cached_query = torch.load(
        args.feature_cache / "val_query.pt", map_location="cpu", weights_only=True)
    feature_device = cached_query.get("fingerprint", {}).get("device_type")
    if feature_device is None:
        raise ValueError("Feature cache has no device fingerprint")
    device = args.device or feature_device
    if torch.device(device).type != feature_device:
        raise ValueError("Local-view device type must match the global feature cache")
    fingerprint = {
        "checkpoint_sha256": digest_file(args.run / "best.pt"),
        "device_type": torch.device(device).type,
        "preprocess": f"upper_{UPPER_BODY_FRACTION:g}_letterbox_clip_224_v1",
        "manifest_sha256": digest_file(manifest),
    }
    model, payload = load_model(args.run / "best.pt", device)
    if payload.get("kind") != "clip":
        raise ValueError("Global/local evaluation requires a CLIP checkpoint")
    upper = {}
    for split in ("val", "test"):
        upper[split] = {}
        for domain in ("query", "reference"):
            selected = [row for row in rows
                        if row["split"] == split and row["domain"] == domain]
            paths = [row["path"] for row in selected]
            cache_path = args.local_cache / f"{split}_{domain}.pt"
            upper[split][domain] = cached_upper(
                model, paths, cache_path, fingerprint, device, args.batch_size)

    loaded = {split: load_cached(
        args.run, args.feature_cache, split, rows)[:-1] for split in ("val", "test")}
    sweep = {weight: score_split(
        loaded["val"], upper["val"]["query"], upper["val"]["reference"], weight)
        for weight in WEIGHTS}
    chosen = max(WEIGHTS, key=lambda weight: (
        sweep[weight]["MRR"], sweep[weight]["rank1"],
        sweep[weight]["assignment_rank1"], -weight))
    report = {
        "selection": "Local-feature weight selected on validation MRR; test scored once.",
        "checkpoint": str(args.run / "best.pt"),
        "feature_cache": str(args.feature_cache),
        "local_cache": str(args.local_cache),
        "local_view": {"upper_body_fraction": UPPER_BODY_FRACTION},
        "weights": WEIGHTS,
        "chosen_weight": chosen,
        "validation_sweep": {str(weight): result for weight, result in sweep.items()},
        "test": {
            "global_only": score_split(
                loaded["test"], upper["test"]["query"], upper["test"]["reference"], 0),
            "global_local": score_split(
                loaded["test"], upper["test"]["query"], upper["test"]["reference"], chosen),
        },
        "caveats": [
            "This doubles CLIP image encoding and is intended for accuracy-oriented runs.",
            "The test split was reused during project development.",
            "The gain applies before the external JNR hard and soft cues; the full JNR stack did not improve.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
