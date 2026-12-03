"""Select pooled-ranking stability checks that stop ReID tracklets early."""

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from soccer_gif_reid.common import atomic_json, default_device

from experiments.ap3d_no_quality_v2.evaluate import load_model
from .adaptive_fusion import load_cached
from .evaluate_factorized_jnr_assignment import evaluate, prepare, public
from .evaluate_jnr_adaptive_multiview import combine_adaptive
from .evaluate_jnr_multiview import VIEWS, fingerprint, load_or_generate
from .infer import pool_identity_scores, stable_score_pool_prefix
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .train import Images


BATCH_SIZES = (2, 4, 8, 16)
STABLE_CHECKS = (2, 3, 4)
MARGINS = (0., .005, .01, .02, .03, .04, .05, .075, .1, .15)
ORDER_VARIANTS = ("natural", "reverse", "even-odd", "outside-in", "hash-1", "hash-2")


def natural_key(path):
    return [(0, int(value)) if value.isdigit() else (1, value.lower())
            for value in re.split(r"(\d+)", Path(path).name)]


def context(loaded, predictions, settings):
    query, references, anchors, query_rows, reference_rows = loaded
    reference_indices = defaultdict(list)
    for index, row in enumerate(reference_rows):
        reference_indices[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in reference_indices.items()}
    numbers = {}
    groups = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(query_rows):
        numbers.setdefault(row["pid"], number_label(row.get("number")))
        groups[row["game"]][row["pid"]].append(index)
    for players in groups.values():
        for pid in players:
            players[pid].sort(key=lambda index: natural_key(query_rows[index]["path"]))
    return {
        "loaded": loaded,
        "games": prepare(loaded, predictions, **settings),
        "photos": photos,
        "numbers": numbers,
        "groups": groups,
    }


def ordered_indices(indices, variant, query_rows):
    if variant == "natural":
        return indices
    if variant == "reverse":
        return indices[::-1]
    if variant == "even-odd":
        return indices[::2] + indices[1::2]
    if variant == "outside-in":
        interleaved = [value for pair in zip(indices, indices[::-1]) for value in pair]
        return list(dict.fromkeys(interleaved))
    if variant.startswith("hash-"):
        return sorted(indices, key=lambda index: hashlib.sha256(
            (variant + query_rows[index]["path"]).encode()).digest())
    raise ValueError(f"Unsupported frame order: {variant}")


def score_policy(state, batch_size, stable_checks, min_margin, order="natural"):
    query, _, anchors, _, _ = state["loaded"]
    query_rows = state["loaded"][3]
    processed = stopped = 0
    for game in state["games"]:
        photo_prototypes = torch.stack([state["photos"][pid] for pid in game["roster"]])
        number_prototypes = torch.stack([
            anchors[state["numbers"][pid]] for pid in game["roster"]])
        prototypes = F.normalize(.4 * photo_prototypes + .6 * number_prototypes, dim=1)
        score_rows = []
        for pid in game["pids"]:
            indices = ordered_indices(
                state["groups"][game["game"]][pid], order, query_rows)
            frame_scores = query[indices] @ prototypes.T
            used, did_stop = stable_score_pool_prefix(
                frame_scores, 10, batch_size, stable_checks, min_margin)
            pooled, _ = pool_identity_scores(frame_scores[:used], 10)
            score_rows.append(pooled.numpy())
            processed += used
            stopped += int(did_stop and used < len(indices))
        game["standard_scores"] = np.stack(score_rows)
    return public(evaluate(state["games"])), {
        "input_frames": len(query),
        "processed_frames": processed,
        "skipped_frames": len(query) - processed,
        "stopped_tracklets": stopped,
        "tracklets": sum(len(players) for players in state["groups"].values()),
        "fraction_saved": 1 - processed / len(query),
    }


def same_metrics(left, right):
    return left == right


@torch.inference_mode()
def benchmark_policy(state, model, device, batch_size=None, stable_checks=2,
                     min_margin=0.):
    query_rows = state["loaded"][3]
    anchors = state["loaded"][2]

    def encode(indices):
        output = []
        dataset = Images([{"path": query_rows[index]["path"]} for index in indices])
        for images in DataLoader(dataset, batch_size=16, num_workers=0):
            output.append(model(images.to(device)).float().cpu())
        return F.normalize(torch.cat(output), dim=-1)

    started = time.monotonic()
    processed = stopped = 0
    for game in state["games"]:
        photo_prototypes = torch.stack([state["photos"][pid] for pid in game["roster"]])
        number_prototypes = torch.stack([
            anchors[state["numbers"][pid]] for pid in game["roster"]])
        prototypes = F.normalize(.4 * photo_prototypes + .6 * number_prototypes, dim=1)
        for pid in game["pids"]:
            indices = state["groups"][game["game"]][pid]
            if batch_size is None:
                encode(indices)
                processed += len(indices)
                continue
            encoded = []
            for start in range(0, len(indices), batch_size):
                block = indices[start:start + batch_size]
                encoded.append(encode(block))
                processed += len(block)
                _, did_stop = stable_score_pool_prefix(
                    torch.cat(encoded) @ prototypes.T, 10, batch_size,
                    stable_checks, min_margin)
                if did_stop:
                    stopped += int(start + len(block) < len(indices))
                    break
    return {
        "seconds": time.monotonic() - started,
        "processed_frames": processed,
        "stopped_tracklets": stopped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--prediction-dir", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/jnr_multiview")
    parser.add_argument("--jnr-checkpoint", type=Path,
                        default=ROOT / "weights/uncertainty_jnr_small.pt")
    parser.add_argument("--jnr-source", type=Path,
                        default=ROOT / "weights/uncertainty_jnr_source")
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/reid_early_stop_ablation.json"))
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    view_predictions = {
        name: load_or_generate(
            rows, args.prediction_dir / f"{name}.json",
            fingerprint(args.jnr_checkpoint, args.jnr_source, manifest, name, crop),
            args.jnr_checkpoint, args.jnr_source, args.device, 32, crop)
        for name, crop in VIEWS.items()
    }
    settings = {
        "min_score": .5, "max_uncertainty": .5, "min_votes": 2,
        "single_vote_min_score": .97, "single_vote_max_uncertainty": .05,
        "capacity_aware_single_votes": True,
        "team_color_weight": .05, "soft_number_weight": .05,
    }
    states = {}
    for split in ("val", "test"):
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        predictions, _ = combine_adaptive(view_predictions, split, .6, .4)
        states[split] = context(loaded, predictions, settings)

    full_validation, full_validation_compute = score_policy(
        states["val"], 10 ** 6, 2, 0.)
    candidates = []
    for batch_size in BATCH_SIZES:
        for checks in STABLE_CHECKS:
            for margin in MARGINS:
                results = {order: score_policy(
                    states["val"], batch_size, checks, margin, order)
                    for order in ORDER_VARIANTS}
                failed = [order for order, (result, _) in results.items()
                          if not same_metrics(result, full_validation)]
                candidates.append({
                    "batch_size": batch_size,
                    "stable_checks": checks,
                    "min_margin": margin,
                    "eligible": not failed,
                    "failed_orders": failed,
                    "processed_frames_by_order": {
                        order: result[1]["processed_frames"]
                        for order, result in results.items()},
                    "mean_processed_frames": sum(
                        result[1]["processed_frames"] for result in results.values()) /
                    len(results),
                })
    per_batch = {}
    for batch_size in BATCH_SIZES:
        eligible = [row for row in candidates
                    if row["batch_size"] == batch_size and row["eligible"]]
        if eligible:
            per_batch[batch_size] = min(
                eligible, key=lambda row: (
                    row["mean_processed_frames"], row["stable_checks"],
                    row["min_margin"]))
    if not per_batch:
        raise RuntimeError("No ReID early-stop policy matched full validation metrics")

    torch.set_num_threads(4)
    model, _ = load_model(args.run / "best.pt", args.device)
    warmup = list(range(min(16, len(states["val"]["loaded"][0]))))
    dataset = Images([{"path": states["val"]["loaded"][3][index]["path"]}
                      for index in warmup])
    with torch.inference_mode():
        for images in DataLoader(dataset, batch_size=16, num_workers=0):
            model(images.to(args.device))
    validation_runtime = {
        "full": benchmark_policy(states["val"], model, args.device),
    }
    for batch_size, candidate in per_batch.items():
        validation_runtime[str(batch_size)] = benchmark_policy(
            states["val"], model, args.device, batch_size,
            candidate["stable_checks"], candidate["min_margin"])
    chosen_batch = min(per_batch, key=lambda value: validation_runtime[str(value)]["seconds"])
    chosen = per_batch[chosen_batch]
    test_metrics, test_compute = score_policy(
        states["test"], chosen["batch_size"], chosen["stable_checks"],
        chosen["min_margin"])
    full_test, full_test_compute = score_policy(states["test"], 10 ** 6, 2, 0.)
    test_runtime = {
        "full": benchmark_policy(states["test"], model, args.device),
        "early_stop": benchmark_policy(
            states["test"], model, args.device, chosen["batch_size"],
            chosen["stable_checks"], chosen["min_margin"]),
    }
    test_runtime.update({
        "speedup": test_runtime["full"]["seconds"] / test_runtime["early_stop"]["seconds"],
        "time_saved_fraction": 1 - test_runtime["early_stop"]["seconds"] /
        test_runtime["full"]["seconds"],
    })
    report = {
        "selection": (
            "For each check batch, keep policies that exactly match all full-tracklet validation "
            "metrics under six deterministic frame orders, minimize mean encoded frames, then "
            "select the batch with the fastest warmed natural-order validation runtime. Test is "
            "scored once."),
        "policy": (
            "Encode naturally sorted tracklet frames in small batches; stop after the pooled "
            "top-1 identity repeats for the selected number of checks."),
        "chosen": {key: chosen[key] for key in (
            "batch_size", "stable_checks", "min_margin")},
        "full_validation": {
            "metrics": full_validation, "compute": full_validation_compute},
        "validation_order_stress": ORDER_VARIANTS,
        "validation_candidates": candidates,
        "validation_runtime": validation_runtime,
        "test": {
            "full": {"metrics": full_test, "compute": full_test_compute},
            "early_stop": {"metrics": test_metrics, "compute": test_compute},
        },
        "test_runtime": test_runtime,
        "caveats": [
            "Runtime is one warmed MPS ReID-stage measurement, not end-to-end latency.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
            "The policy is validated with identity score pooling at temperature 10.",
            "The test split was reused during project development.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
