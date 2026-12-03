"""Select a body crop and asymmetric query/reference fusion on validation.

The original global/local ablation used the same 0.72 upper-body crop and the
same fusion weight on broadcast queries and roster photographs.  Their framing
is different, so this experiment selects one crop fraction plus separate query
and reference weights on validation, then encodes and scores test only once.
"""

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
from .views import BodyFractionImages, fuse_global_local


DEFAULT_FRACTIONS = (0.55, 0.62, 0.72, 0.82, 0.90)
WEIGHTS = tuple(float(value) for value in np.round(np.arange(0, 0.81, 0.1), 1))


@torch.inference_mode()
def encode_view(model, paths, fraction, device, batch_size):
    output = []
    dataset = BodyFractionImages(paths, fraction)
    for images in DataLoader(dataset, batch_size=batch_size, num_workers=0):
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16,
                            enabled=str(device).startswith("cuda")):
            output.append(model(images.to(device)).float().cpu())
    return F.normalize(torch.cat(output), dim=-1)


def cached_view(model, paths, path, fingerprint, fraction, device, batch_size):
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("fingerprint") == fingerprint and saved.get("paths") == paths:
            return F.normalize(saved["features"].float(), dim=-1)
    features = encode_view(model, paths, fraction, device, batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, lambda target: torch.save({
        "features": features, "paths": paths, "fingerprint": fingerprint,
    }, target))
    return features


def score_split(loaded, local_query, local_references, query_weight, reference_weight):
    query, references, anchors, query_rows, reference_rows = loaded
    query = fuse_global_local(query, local_query, query_weight)
    references = fuse_global_local(references, local_references, reference_weight)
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


def parse_fractions(value):
    try:
        fractions = tuple(float(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("fractions must be comma-separated numbers") from error
    if not fractions or any(not 0 < fraction < 1 for fraction in fractions):
        raise argparse.ArgumentTypeError("fractions must be in (0, 1)")
    return fractions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--view-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/body_fraction_cache")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/soccernet_full_v2/body_fraction_ablation.json")
    parser.add_argument("--fractions", type=parse_fractions,
                        default=DEFAULT_FRACTIONS)
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=32)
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
        raise ValueError("Body-view device type must match the global feature cache")
    model, payload = load_model(args.run / "best.pt", device)
    if payload.get("kind") != "clip":
        raise ValueError("Body-view evaluation requires a CLIP checkpoint")

    checkpoint_hash = digest_file(args.run / "best.pt")
    manifest_hash = digest_file(manifest)
    val_views = {}
    for fraction in args.fractions:
        val_views[fraction] = {}
        for domain in ("query", "reference"):
            selected = [row for row in rows
                        if row["split"] == "val" and row["domain"] == domain]
            paths = [row["path"] for row in selected]
            fingerprint = {
                "checkpoint_sha256": checkpoint_hash,
                "device_type": torch.device(device).type,
                "preprocess": f"upper_{fraction:g}_letterbox_clip_224_v1",
                "manifest_sha256": manifest_hash,
            }
            cache_path = args.view_cache / f"fraction_{fraction:g}" / f"val_{domain}.pt"
            val_views[fraction][domain] = cached_view(
                model, paths, cache_path, fingerprint, fraction, device, args.batch_size)
        print(f"encoded validation fraction {fraction:g}", flush=True)

    loaded = {split: load_cached(
        args.run, args.feature_cache, split, rows)[:-1] for split in ("val", "test")}
    candidates = []
    for fraction in args.fractions:
        for query_weight in WEIGHTS:
            for reference_weight in WEIGHTS:
                result = score_split(
                    loaded["val"], val_views[fraction]["query"],
                    val_views[fraction]["reference"], query_weight, reference_weight)
                candidates.append({"fraction": fraction, "query_weight": query_weight,
                                   "reference_weight": reference_weight, **result})
    candidates.sort(key=lambda item: (
        item["MRR"], item["rank1"], item["assignment_rank1"],
        -item["query_weight"] - item["reference_weight"]), reverse=True)
    chosen = candidates[0]
    fraction = chosen["fraction"]

    test_views = {}
    for domain in ("query", "reference"):
        selected = [row for row in rows
                    if row["split"] == "test" and row["domain"] == domain]
        paths = [row["path"] for row in selected]
        fingerprint = {
            "checkpoint_sha256": checkpoint_hash,
            "device_type": torch.device(device).type,
            "preprocess": f"upper_{fraction:g}_letterbox_clip_224_v1",
            "manifest_sha256": manifest_hash,
        }
        cache_path = args.view_cache / f"fraction_{fraction:g}" / f"test_{domain}.pt"
        test_views[domain] = cached_view(
            model, paths, cache_path, fingerprint, fraction, device, args.batch_size)

    report = {
        "selection": ("Crop fraction and separate query/reference fusion weights selected on "
                      "validation MRR; only the selected crop was encoded for test."),
        "checkpoint": str(args.run / "best.pt"),
        "fractions": args.fractions,
        "weights": WEIGHTS,
        "chosen": chosen,
        "top_validation_candidates": candidates[:10],
        "test": {
            "global_only": score_split(
                loaded["test"], test_views["query"], test_views["reference"], 0, 0),
            "selected": score_split(
                loaded["test"], test_views["query"], test_views["reference"],
                chosen["query_weight"], chosen["reference_weight"]),
        },
        "caveats": [
            "This doubles CLIP encoding for the selected deployment view.",
            "The test split was reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
