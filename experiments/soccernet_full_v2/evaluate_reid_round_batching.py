"""Benchmark round-batched complete-tracklet ReID early stopping."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ap3d_no_quality_v2.evaluate import load_model
from soccer_gif_reid.common import atomic_json, default_device

from .adaptive_fusion import load_cached
from .evaluate_reid_early_stop import natural_key
from .infer import encode_paths, pool_identity_scores, stable_score_pool_prefix
from .metadata import DATA, ROOT
from .numbers import label as number_label


def prepare(loaded):
    query, references, anchors, query_rows, reference_rows = loaded
    reference_indices = defaultdict(list)
    for index, row in enumerate(reference_rows):
        reference_indices[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in reference_indices.items()}
    numbers = {}
    games = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(query_rows):
        numbers.setdefault(row["pid"], number_label(row.get("number")))
        games[row["game"]][row["pid"]].append(index)
    for players in games.values():
        for pid in players:
            players[pid].sort(key=lambda index: natural_key(query_rows[index]["path"]))
    prototypes = {
        game: F.normalize(
            .4 * torch.stack([photos[pid] for pid in sorted(players)]) +
            .6 * torch.stack([anchors[numbers[pid]] for pid in sorted(players)]), dim=1)
        for game, players in games.items()
    }
    return query, query_rows, games, prototypes


@torch.inference_mode()
def benchmark(prepared, model, device, round_batch):
    cached, rows, games, prototypes = prepared
    processed, feature_differences, pooled_scores = [], [], {}

    def encode(indices):
        values = encode_paths(model, [rows[index]["path"] for index in indices], device)
        processed.extend(indices)
        feature_differences.extend(
            torch.max(torch.abs(values - cached[indices]), dim=1).values.tolist())
        return values

    def sequential(game, pid):
        indices = games[game][pid]
        features = []
        for start in range(0, len(indices), 2):
            features.append(encode(indices[start:start + 2]))
            _, stopped = stable_score_pool_prefix(
                torch.cat(features) @ prototypes[game].T, 10, 2, 3, 0.)
            if stopped:
                break
        pooled_scores[(game, pid)] = pool_identity_scores(
            torch.cat(features) @ prototypes[game].T, 10)[0]

    started = time.monotonic()
    for game, players in sorted(games.items()):
        identities = sorted(players)
        if not round_batch:
            for pid in identities:
                sequential(game, pid)
            continue
        # rank_many initializes its shared roster/model context with the first tracklet.
        sequential(game, identities[0])
        states = {pid: {"position": 0, "features": []}
                  for pid in identities[1:]}
        active = list(states)
        while active:
            blocks, flat = [], []
            for pid in active:
                state = states[pid]
                indices = players[pid]
                block = indices[state["position"]:state["position"] + 2]
                blocks.append((pid, block))
                flat.extend(block)
            values = encode(flat)
            offset, remaining = 0, []
            for pid, block in blocks:
                state = states[pid]
                state["features"].append(values[offset:offset + len(block)])
                offset += len(block)
                state["position"] += len(block)
                _, stopped = stable_score_pool_prefix(
                    torch.cat(state["features"]) @ prototypes[game].T, 10, 2, 3, 0.)
                if not stopped and state["position"] < len(players[pid]):
                    remaining.append(pid)
                else:
                    pooled_scores[(game, pid)] = pool_identity_scores(
                        torch.cat(state["features"]) @ prototypes[game].T, 10)[0]
            active = remaining
    return {
        "seconds": time.monotonic() - started,
        "processed_frames": len(processed),
        "processed_indices": sorted(processed),
        "maximum_feature_difference_vs_cache": max(feature_differences, default=0.),
        "pooled_scores": pooled_scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/reid_round_batch_ablation.json"))
    args = parser.parse_args()

    rows = [json.loads(line) for line in
            (DATA / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    loaded = load_cached(args.run, args.feature_cache, "test", rows)[:-1]
    prepared = prepare(loaded)
    torch.set_num_threads(4)
    model, _ = load_model(args.run / "best.pt", args.device)
    encode_paths(model, [row["path"] for row in loaded[3][:16]], args.device)
    sequential = benchmark(prepared, model, args.device, False)
    batched = benchmark(prepared, model, args.device, True)
    same_paths = sequential.pop("processed_indices") == batched.pop("processed_indices")
    sequential_scores = sequential.pop("pooled_scores")
    batched_scores = batched.pop("pooled_scores")
    if sequential_scores.keys() != batched_scores.keys():
        raise RuntimeError("Round batching changed the scored tracklet set")
    maximum_score_difference = max(
        (float(torch.max(torch.abs(sequential_scores[key] - batched_scores[key])))
         for key in sequential_scores), default=0.)
    top1_mismatches = sum(
        int(torch.argmax(sequential_scores[key]) != torch.argmax(batched_scores[key]))
        for key in sequential_scores)
    report = {
        "policy": (
            "For each match, initialize rank_many with one sequential tracklet, then combine "
            "the next two frames of every active tracklet into one model batch. Each tracklet "
            "keeps the validation-selected three-check stopping rule."),
        "settings": {"batch_size": 2, "stable_checks": 3, "min_margin": 0.},
        "sequential": sequential,
        "round_batched": batched,
        "same_processed_paths": same_paths,
        "maximum_pooled_score_difference": maximum_score_difference,
        "top1_mismatches": top1_mismatches,
        "speedup": sequential["seconds"] / batched["seconds"],
        "time_saved_fraction": 1 - batched["seconds"] / sequential["seconds"],
        "caveats": [
            "One warmed MPS ReID-stage run; this is not end-to-end latency.",
            "Ground-truth player-match groups stand in for rank_many calls sharing one roster.",
            "The test split was reused during project development.",
        ],
    }
    if not same_paths:
        raise RuntimeError("Round batching changed the set of encoded tracklet frames")
    if top1_mismatches:
        raise RuntimeError("Round batching changed a pooled top-1 identity")
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
