"""Benchmark round-batched adaptive-JNR complete-tracklet early stopping."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2

from soccer_gif_reid.common import atomic_json, default_device

from .evaluate_jnr_early_stop import grouped_indices, make_reader
from .jersey_model import confirm_predictions
from .metadata import DATA, ROOT


def signature(values):
    return [(row["number"], row["score"], row["uncertainty"])
            for row in values]


def benchmark(rows, reader, round_batch):
    selected, groups, allowed = grouped_indices(rows, "test")
    crops = [cv2.imread(row["path"]) for row in selected]
    if any(crop is None for crop in crops):
        raise ValueError("A test query crop could not be read")
    predictions, processed, costs = {}, {}, {}

    def sequential(key, indices):
        reader.allowed = allowed[key[0]]
        values = reader.predict_tracklet([crops[index] for index in indices], 2, 4)
        predictions[key] = values
        processed[key] = indices[:len(values)]
        costs[key] = reader.last_view_evaluations

    started = time.monotonic()
    if not round_batch:
        for key, indices in groups.items():
            sequential(key, indices)
    else:
        games = defaultdict(dict)
        for (game, pid), indices in groups.items():
            games[game][pid] = indices
        for game, players in sorted(games.items()):
            identities = sorted(players)
            sequential((game, identities[0]), players[identities[0]])
            states = {pid: {"position": 0, "predictions": [], "cost": 0}
                      for pid in identities[1:]}
            active = list(states)
            while active:
                blocks, flat = [], []
                for pid in active:
                    state = states[pid]
                    block = players[pid][state["position"]:state["position"] + 4]
                    blocks.append((pid, block))
                    flat.extend(block)
                values = reader.predict_crops([crops[index] for index in flat])
                view_costs = reader.last_view_evaluations_by_crop
                offset, remaining = 0, []
                for pid, block in blocks:
                    state = states[pid]
                    block_values = values[offset:offset + len(block)]
                    block_costs = view_costs[offset:offset + len(block)]
                    offset += len(block)
                    state["predictions"].extend(block_values)
                    state["cost"] += sum(block_costs)
                    state["position"] += len(block)
                    evidence = confirm_predictions(
                        state["predictions"], allowed[game], .5, .5, 2)
                    if (evidence["confirmed_number"] is None and
                            state["position"] < len(players[pid])):
                        remaining.append(pid)
                    else:
                        key = (game, pid)
                        predictions[key] = state["predictions"]
                        processed[key] = players[pid][:state["position"]]
                        costs[key] = state["cost"]
                active = remaining
    return {
        "seconds": time.monotonic() - started,
        "predictions": predictions,
        "processed": processed,
        "costs": costs,
        "processed_frames": sum(len(indices) for indices in processed.values()),
        "view_evaluations": sum(costs.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jnr-checkpoint", type=Path,
                        default=ROOT / "weights/uncertainty_jnr_small.pt")
    parser.add_argument("--jnr-source", type=Path,
                        default=ROOT / "weights/uncertainty_jnr_source")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/jnr_round_batch_ablation.json"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in
            (DATA / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    reader = make_reader(
        args.jnr_checkpoint, args.jnr_source, args.device, args.batch_size)
    selected = [row for row in rows
                if row["split"] == "test" and row["domain"] == "query"]
    reader.predict_crops([cv2.imread(row["path"]) for row in selected[:16]])
    sequential = benchmark(rows, reader, False)
    batched = benchmark(rows, reader, True)
    keys_match = sequential["predictions"].keys() == batched["predictions"].keys()
    same_paths = keys_match and all(
        sequential["processed"][key] == batched["processed"][key]
        for key in sequential["processed"])
    same_costs = keys_match and sequential["costs"] == batched["costs"]
    number_mismatches = 0
    maximum_score_difference = maximum_uncertainty_difference = 0.
    maximum_probability_difference = maximum_soft_evidence_difference = 0.
    evidence_mismatches = 0
    _, _, allowed = grouped_indices(rows, "test")
    if keys_match:
        for key in sequential["predictions"]:
            left, right = sequential["predictions"][key], batched["predictions"][key]
            if len(left) != len(right):
                number_mismatches += abs(len(left) - len(right))
                continue
            for before, after in zip(left, right):
                number_mismatches += int(before["number"] != after["number"])
                maximum_score_difference = max(
                    maximum_score_difference, abs(before["score"] - after["score"]))
                maximum_uncertainty_difference = max(
                    maximum_uncertainty_difference,
                    abs(before["uncertainty"] - after["uncertainty"]))
                maximum_probability_difference = max(
                    maximum_probability_difference,
                    max(abs(x - y) for x, y in zip(
                        before["number_probabilities"],
                        after["number_probabilities"])))
            left_evidence = confirm_predictions(
                left, allowed[key[0]], .5, .5, 2, .97, .05)
            right_evidence = confirm_predictions(
                right, allowed[key[0]], .5, .5, 2, .97, .05)
            evidence_mismatches += int(
                left_evidence["confirmed_number"] != right_evidence["confirmed_number"] or
                left_evidence["accepted_votes"] != right_evidence["accepted_votes"])
            for number, value in left_evidence["soft_number_evidence"].items():
                maximum_soft_evidence_difference = max(
                    maximum_soft_evidence_difference,
                    abs(value - right_evidence["soft_number_evidence"][number]))
    for result in (sequential, batched):
        result.pop("predictions");result.pop("processed");result.pop("costs")
    report = {
        "policy": (
            "For each match, initialize rank_many with one sequential JNR tracklet, then "
            "combine the next four frames of every active tracklet. Keep each tracklet's "
            "two-vote stopping decision independent."),
        "settings": {"check_batch_size": 4, "stop_votes": 2},
        "sequential": sequential,
        "round_batched": batched,
        "same_processed_paths": same_paths,
        "same_per_tracklet_view_costs": same_costs,
        "number_mismatches": number_mismatches,
        "maximum_score_difference": maximum_score_difference,
        "maximum_uncertainty_difference": maximum_uncertainty_difference,
        "maximum_probability_difference": maximum_probability_difference,
        "evidence_mismatches": evidence_mismatches,
        "maximum_soft_evidence_difference": maximum_soft_evidence_difference,
        "speedup": sequential["seconds"] / batched["seconds"],
        "time_saved_fraction": 1 - batched["seconds"] / sequential["seconds"],
        "caveats": [
            "One warmed MPS JNR-stage run; this is not end-to-end latency.",
            "Ground-truth player-match groups stand in for rank_many calls sharing one roster.",
            "The external JNR model has a SoccerNet training-overlap caveat.",
            "The test split was reused during project development.",
        ],
    }
    if not same_paths or not same_costs or number_mismatches or evidence_mismatches:
        raise RuntimeError("Round batching changed JNR early-stop evidence")
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
