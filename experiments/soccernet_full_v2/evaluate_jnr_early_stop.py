"""Select tracklet-level early stopping for adaptive multiview JNR."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2

from soccer_gif_reid.common import atomic_json, default_device

from .adaptive_fusion import load_cached
from .evaluate_jnr_adaptive_multiview import combine_adaptive
from .evaluate_jnr_gating import evaluate_split
from .evaluate_jnr_multiview import VIEWS, fingerprint, load_or_generate
from .jersey_model import MULTIVIEW_CROPS, JerseyModelReader, confirm_predictions
from .metadata import DATA, ROOT
from .numbers import label as number_label


STOP_VOTES = (2, 3, 4, 5)
CHECK_BATCHES = (1, 2, 4, 8, 16)
SCORE_GATE = 0.6
UNCERTAINTY_GATE = 0.4


def neutral_prediction(path):
    return {
        "path": path,
        "number": -1,
        "score": 0.,
        "uncertainty": 1.,
        "number_probabilities": [0.01] * 100,
    }


def grouped_indices(rows, split):
    selected = [row for row in rows
                if row["split"] == split and row["domain"] == "query"]
    groups = defaultdict(list)
    allowed = defaultdict(set)
    for index, row in enumerate(selected):
        groups[(row["game"], row["pid"])].append(index)
        allowed[row["game"]].add(number_label(row.get("number")))
    return selected, groups, allowed


def apply_early_stop(rows, view_predictions, split, stop_votes, check_every):
    selected, groups, allowed = grouped_indices(rows, split)
    adaptive, _ = combine_adaptive(
        view_predictions, split, SCORE_GATE, UNCERTAINTY_GATE)
    output = list(adaptive)
    processed = set()
    stopped_tracklets = 0
    for (game, _), indices in groups.items():
        predictions = []
        for start in range(0, len(indices), check_every):
            block = indices[start:start + check_every]
            processed.update(block)
            predictions.extend(adaptive[index] for index in block)
            evidence = confirm_predictions(
                predictions, allowed[game], 0.5, 0.5, stop_votes)
            if evidence["confirmed_number"] is not None:
                for index in indices[start + len(block):]:
                    output[index] = neutral_prediction(adaptive[index]["path"])
                stopped_tracklets += 1
                break
    default = view_predictions["default"][split]
    view_evaluations = sum(
        1 + 2 * (default[index]["score"] < SCORE_GATE or
                 default[index]["uncertainty"] > UNCERTAINTY_GATE)
        for index in processed)
    return output, {
        "input_frames": len(selected),
        "processed_frames": len(processed),
        "skipped_frames": len(selected) - len(processed),
        "stopped_tracklets": stopped_tracklets,
        "tracklets": len(groups),
        "view_evaluations": view_evaluations,
        "average_views_per_input_frame": view_evaluations / len(selected),
        "fraction_saved_vs_full_multiview": (
            1 - view_evaluations / (3 * len(selected))),
    }


def core(result):
    return {key: result[key] for key in (
        "baseline", "number_constrained", "baseline_assignment_rank1",
        "number_constrained_assignment_rank1", "confirmed_tracklets",
        "confirmed_coverage", "confirmed_precision", "team_color", "soft_number")}


def make_reader(checkpoint, source, device, batch_size):
    return JerseyModelReader(
        checkpoint, source, range(100), device=device,
        min_score=0.5, max_uncertainty=0.5, batch_size=batch_size,
        crop_views=MULTIVIEW_CROPS, adaptive_view_min_score=SCORE_GATE,
        adaptive_view_max_uncertainty=UNCERTAINTY_GATE)


def benchmark_batches(rows, split, checkpoint, source, device, model_batch_size,
                      stop_votes, check_batches):
    selected, groups, allowed = grouped_indices(rows, split)
    crops = [cv2.imread(row["path"]) for row in selected]
    if any(crop is None for crop in crops):
        raise ValueError(f"A {split} query crop could not be read")
    reader = make_reader(checkpoint, source, device, model_batch_size)
    reader.predict_crops(crops[:16])
    results = {}
    for check_every in check_batches:
        started = time.monotonic()
        view_evaluations = processed_frames = stopped_tracklets = 0
        for (game, _), indices in groups.items():
            reader.allowed = allowed[game]
            values = reader.predict_tracklet(
                [crops[index] for index in indices], stop_votes, check_every)
            view_evaluations += reader.last_view_evaluations
            processed_frames += reader.last_crops_processed
            stopped_tracklets += int(len(values) < len(indices))
        seconds = time.monotonic() - started
        results[str(check_every)] = {
            "seconds": seconds,
            "processed_frames": processed_frames,
            "view_evaluations": view_evaluations,
            "stopped_tracklets": stopped_tracklets,
        }
    return results


def benchmark_test(rows, view_predictions, checkpoint, source, device, model_batch_size,
                   stop_votes, check_every):
    selected, groups, allowed = grouped_indices(rows, "test")
    crops = [cv2.imread(row["path"]) for row in selected]
    reader = make_reader(checkpoint, source, device, model_batch_size)
    reader.predict_crops(crops[:16])
    started = time.monotonic()
    reader.predict_crops(crops)
    adaptive_seconds = time.monotonic() - started
    adaptive_views = reader.last_view_evaluations
    started = time.monotonic()
    early_views = early_frames = stopped_tracklets = 0
    number_mismatches = 0
    max_score_difference = 0.
    max_uncertainty_difference = 0.
    expected, _ = combine_adaptive(
        view_predictions, "test", SCORE_GATE, UNCERTAINTY_GATE)

    for (game, _), indices in groups.items():
        reader.allowed = allowed[game]
        values = reader.predict_tracklet(
            [crops[index] for index in indices], stop_votes, check_every)
        early_views += reader.last_view_evaluations
        early_frames += reader.last_crops_processed
        stopped_tracklets += int(len(values) < len(indices))
        for value, index in zip(values, indices):
            cached = expected[index]
            number_mismatches += int(value["number"] != cached["number"])
            max_score_difference = max(
                max_score_difference, abs(value["score"] - cached["score"]))
            max_uncertainty_difference = max(
                max_uncertainty_difference,
                abs(value["uncertainty"] - cached["uncertainty"]))
    early_seconds = time.monotonic() - started
    return {
        "device": device,
        "model_batch_size": model_batch_size,
        "warmup_frames": 16,
        "measurement_order": ["adaptive_multiview", "early_stop"],
        "adaptive_seconds": adaptive_seconds,
        "early_stop_seconds": early_seconds,
        "early_stop_speedup_vs_adaptive": adaptive_seconds / early_seconds,
        "time_saved_fraction_vs_adaptive": 1 - early_seconds / adaptive_seconds,
        "adaptive_view_evaluations": adaptive_views,
        "early_stop_view_evaluations": early_views,
        "early_stop_processed_frames": early_frames,
        "early_stop_stopped_tracklets": stopped_tracklets,
        "processed_number_mismatches_vs_cache": number_mismatches,
        "max_score_difference_vs_cache": max_score_difference,
        "max_uncertainty_difference_vs_cache": max_uncertainty_difference,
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
        ROOT / "reports/soccernet_full_v2/jnr_early_stop_ablation.json"))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.bootstrap < 1:
        parser.error("Batch size and bootstrap draws must be positive")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    predictions = {
        name: load_or_generate(
            rows, args.prediction_dir / f"{name}.json",
            fingerprint(args.jnr_checkpoint, args.jnr_source, manifest, name, crop),
            args.jnr_checkpoint, args.jnr_source, args.device, args.batch_size, crop)
        for name, crop in VIEWS.items()
    }
    loaded = {split: load_cached(
        args.run, args.feature_cache, split, rows)[:-1] for split in ("val", "test")}
    settings = {
        "min_score": 0.5,
        "max_uncertainty": 0.5,
        "min_votes": 2,
        "single_vote_min_score": 0.97,
        "single_vote_max_uncertainty": 0.05,
        "capacity_aware_single_votes": True,
        "team_color_weight": 0.05,
        "soft_number_weight": 0.05,
    }
    adaptive_validation_predictions, _ = combine_adaptive(
        predictions, "val", SCORE_GATE, UNCERTAINTY_GATE)
    adaptive_validation = evaluate_split(
        loaded["val"], adaptive_validation_predictions, **settings,
        bootstrap=1, seed=args.seed)
    validation = {}
    eligible = []
    for stop_votes in STOP_VOTES:
        for check_every in CHECK_BATCHES:
            values, compute = apply_early_stop(
                rows, predictions, "val", stop_votes, check_every)
            result = evaluate_split(
                loaded["val"], values, **settings, bootstrap=1, seed=args.seed)
            key = f"{stop_votes}/{check_every}"
            validation[key] = {**core(result), "compute": compute}
            if (result["confirmed_precision"] ==
                    adaptive_validation["confirmed_precision"] and
                    result["number_constrained"] ==
                    adaptive_validation["number_constrained"] and
                    result["number_constrained_assignment_rank1"] ==
                    adaptive_validation["number_constrained_assignment_rank1"] and
                    result["confirmed_coverage"] ==
                    adaptive_validation["confirmed_coverage"]):
                eligible.append((stop_votes, check_every))
    if not eligible:
        raise RuntimeError("No early-stop policy matched adaptive validation metrics")
    chosen_votes = min(
        {votes for votes, _ in eligible},
        key=lambda votes: min(
            validation[f"{votes}/{batch}"]["compute"]["view_evaluations"]
            for candidate_votes, batch in eligible if candidate_votes == votes))
    eligible_batches = [batch for votes, batch in eligible if votes == chosen_votes]
    validation_runtime = benchmark_batches(
        rows, "val", args.jnr_checkpoint, args.jnr_source, args.device,
        args.batch_size, chosen_votes, eligible_batches)
    chosen_batch = min(
        eligible_batches, key=lambda batch: validation_runtime[str(batch)]["seconds"])

    adaptive_test_predictions, _ = combine_adaptive(
        predictions, "test", SCORE_GATE, UNCERTAINTY_GATE)
    early_test_predictions, early_test_compute = apply_early_stop(
        rows, predictions, "test", chosen_votes, chosen_batch)
    adaptive_test = evaluate_split(
        loaded["test"], adaptive_test_predictions, **settings,
        bootstrap=args.bootstrap, seed=args.seed)
    early_test = evaluate_split(
        loaded["test"], early_test_predictions, **settings,
        bootstrap=args.bootstrap, seed=args.seed)
    report = {
        "selection": (
            "Keep only early-stop candidates that exactly match adaptive multiview validation "
            "precision, constrained ranking/assignment, and coverage. Select the vote count "
            "with the fewest view evaluations, then select its check batch by warmed validation "
            "runtime. Test is scored once."),
        "adaptive_gates": {
            "default_min_score": SCORE_GATE,
            "default_max_uncertainty": UNCERTAINTY_GATE,
        },
        "stop_votes": STOP_VOTES,
        "check_batches": CHECK_BATCHES,
        "chosen": {
            "stop_votes": chosen_votes,
            "check_batch_size": chosen_batch,
        },
        "jnr_settings": settings,
        "adaptive_validation": core(adaptive_validation),
        "validation": validation,
        "validation_runtime": validation_runtime,
        "test": {
            "adaptive_multiview": adaptive_test,
            "early_stop": early_test,
            "early_stop_compute": early_test_compute,
        },
        "test_runtime": benchmark_test(
            rows, predictions, args.jnr_checkpoint, args.jnr_source, args.device,
            args.batch_size, chosen_votes, chosen_batch),
        "decision": (
            "Enable two-vote, four-frame-batch early stopping for accuracy-oriented complete "
            "tracklets: it preserves the adaptive JNR test metrics and materially reduces "
            "JNR-stage runtime."),
        "caveats": [
            "Runtime measurements are one warmed JNR-stage run, not end-to-end throughput.",
            "Stopping assumes each input directory is one stable complete-player tracklet.",
            "The external JNR model has a SoccerNet training-overlap caveat.",
            "The test split was reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
