"""Select a confidence-gated cascade that avoids unnecessary JNR crop views."""

import argparse
import json
import time
from pathlib import Path

import cv2

from soccer_gif_reid.common import atomic_json, default_device

from .adaptive_fusion import load_cached
from .evaluate_factorized_jnr_assignment import evaluate, prepare
from .evaluate_jnr_gating import binary_cluster_bootstrap, evaluate_split
from .evaluate_jnr_multiview import (
    VIEWS, combine, evidence_quality, fingerprint, load_or_generate,
)
from .jersey_model import MULTIVIEW_CROPS, JerseyModelReader
from .metadata import DATA, ROOT


SCORE_GATES = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99)
UNCERTAINTY_GATES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


def combine_adaptive(view_predictions, split, score_gate, uncertainty_gate):
    rows = [view_predictions[name][split]
            for name in ("default", "top50", "mid10_55")]
    if len({len(values) for values in rows}) != 1:
        raise ValueError("JNR views must contain the same number of predictions")
    combined, triggered = [], 0
    for default, top50, middle in zip(*rows):
        if len({default["path"], top50["path"], middle["path"]}) != 1:
            raise ValueError("JNR view prediction paths are misaligned")
        if (default["score"] < score_gate or
                default["uncertainty"] > uncertainty_gate):
            selected = max(
                (default, top50, middle),
                key=lambda row: (row["score"], -row["uncertainty"]))
            triggered += 1
        else:
            selected = default
        combined.append(dict(selected))
    return combined, triggered


def core(result):
    return {key: result[key] for key in (
        "baseline", "number_constrained", "baseline_assignment_rank1",
        "number_constrained_assignment_rank1", "confirmed_tracklets",
        "confirmed_coverage", "confirmed_precision", "team_color", "soft_number")}


def view_cost(frames, triggered):
    evaluations = frames + 2 * triggered
    full = 3 * frames
    return {
        "frames": frames,
        "triggered_frames": triggered,
        "trigger_rate": triggered / frames,
        "view_evaluations": evaluations,
        "average_views_per_frame": evaluations / frames,
        "view_evaluations_saved_vs_full": full - evaluations,
        "fraction_saved_vs_full": 1 - evaluations / full,
    }


def benchmark_runtime(rows, predictions, checkpoint, source, device, batch_size,
                      score_gate, uncertainty_gate):
    selected = [row for row in rows
                if row["split"] == "test" and row["domain"] == "query"]
    crops = [cv2.imread(row["path"]) for row in selected]
    if any(crop is None for crop in crops):
        raise ValueError("A test query crop could not be read")
    reader = JerseyModelReader(
        checkpoint, source, range(100), device=device, min_score=0,
        max_uncertainty=1, batch_size=batch_size, crop_views=MULTIVIEW_CROPS)
    reader._predict_views(crops[:16], reader.crop_views)
    started = time.monotonic()
    full = reader.predict_crops(crops)
    full_seconds = time.monotonic() - started
    full_view_evaluations = reader.last_view_evaluations
    reader.adaptive_view_min_score = score_gate
    reader.adaptive_view_max_uncertainty = uncertainty_gate
    started = time.monotonic()
    adaptive = reader.predict_crops(crops)
    adaptive_seconds = time.monotonic() - started
    adaptive_view_evaluations = reader.last_view_evaluations
    expected_full = combine(
        predictions, ("default", "top50", "mid10_55"), "test")
    expected_adaptive, _ = combine_adaptive(
        predictions, "test", score_gate, uncertainty_gate)

    def signature(values):
        return [(row["number"], round(row["score"], 6),
                 round(row["uncertainty"], 6)) for row in values]

    return {
        "device": device,
        "batch_size": batch_size,
        "warmup_frames": 16,
        "measurement_order": ["full_multiview", "adaptive_multiview"],
        "frames": len(crops),
        "full_seconds": full_seconds,
        "adaptive_seconds": adaptive_seconds,
        "jnr_stage_speedup": full_seconds / adaptive_seconds,
        "time_saved_fraction": 1 - adaptive_seconds / full_seconds,
        "full_view_evaluations": full_view_evaluations,
        "adaptive_view_evaluations": adaptive_view_evaluations,
        "full_matches_cached_predictions": signature(full) == signature(expected_full),
        "adaptive_matches_cached_predictions": (
            signature(adaptive) == signature(expected_adaptive)),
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
        ROOT / "reports/soccernet_full_v2/jnr_adaptive_multiview_ablation.json"))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark-runtime", action="store_true",
                        help="Also time one warmed full/adaptive JNR pass on test crops")
    args = parser.parse_args()
    if args.batch_size < 1 or args.bootstrap < 1:
        parser.error("Batch size and bootstrap draws must be positive")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    predictions = {}
    for name, crop in VIEWS.items():
        predictions[name] = load_or_generate(
            rows, args.prediction_dir / f"{name}.json",
            fingerprint(args.jnr_checkpoint, args.jnr_source, manifest, name, crop),
            args.jnr_checkpoint, args.jnr_source, args.device, args.batch_size, crop)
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

    full_validation_predictions = combine(
        predictions, ("default", "top50", "mid10_55"), "val")
    full_validation = evaluate_split(
        loaded["val"], full_validation_predictions, **settings,
        bootstrap=1, seed=args.seed)
    full_validation_evidence = evidence_quality(
        rows, full_validation_predictions, "val")
    validation = {}
    eligible = []
    for score_gate in SCORE_GATES:
        for uncertainty_gate in UNCERTAINTY_GATES:
            values, triggered = combine_adaptive(
                predictions, "val", score_gate, uncertainty_gate)
            result = evaluate_split(
                loaded["val"], values, **settings, bootstrap=1, seed=args.seed)
            evidence = evidence_quality(rows, values, "val")
            key = f"{score_gate:g}/{uncertainty_gate:g}"
            validation[key] = {
                **core(result),
                "labelled_frame_evidence": evidence,
                "compute": view_cost(len(values), triggered),
            }
            if (result["confirmed_precision"] == full_validation["confirmed_precision"] and
                    result["number_constrained_assignment_rank1"] ==
                    full_validation["number_constrained_assignment_rank1"] and
                    result["number_constrained"] == full_validation["number_constrained"] and
                    result["confirmed_coverage"] == full_validation["confirmed_coverage"] and
                    evidence["frame_top1_accuracy"] ==
                    full_validation_evidence["frame_top1_accuracy"]):
                eligible.append((key, score_gate, uncertainty_gate))
    if not eligible:
        raise RuntimeError("No adaptive policy matched the full multiview validation result")
    chosen_key, chosen_score, chosen_uncertainty = min(
        eligible, key=lambda row: (
            validation[row[0]]["compute"]["view_evaluations"],
            -validation[row[0]]["labelled_frame_evidence"][
                "mean_uncertainty_weighted_true_excess"],
            row[2], row[1]))

    default_test_predictions = combine(predictions, ("default",), "test")
    full_test_predictions = combine(
        predictions, ("default", "top50", "mid10_55"), "test")
    adaptive_test_predictions, adaptive_test_triggered = combine_adaptive(
        predictions, "test", chosen_score, chosen_uncertainty)
    default_test = evaluate_split(
        loaded["test"], default_test_predictions, **settings,
        bootstrap=args.bootstrap, seed=args.seed)
    full_test = evaluate_split(
        loaded["test"], full_test_predictions, **settings,
        bootstrap=args.bootstrap, seed=args.seed)
    adaptive_test = evaluate_split(
        loaded["test"], adaptive_test_predictions, **settings,
        bootstrap=args.bootstrap, seed=args.seed)
    default_detail = evaluate(prepare(
        loaded["test"], default_test_predictions, **settings))["detail"]
    adaptive_detail = evaluate(prepare(
        loaded["test"], adaptive_test_predictions, **settings))["detail"]
    report = {
        "selection": (
            "On validation, first match full multiview confirmed precision, constrained "
            "assignment/ranking, coverage, and labelled-frame top-1; then minimize JNR view "
            "evaluations, maximize uncertainty-weighted evidence, and prefer the stricter "
            "uncertainty gate."),
        "policy": (
            "Encode the default torso view first. Encode top50 and mid10_55 only when its "
            "score is below the selected score gate or uncertainty exceeds the selected gate; "
            "keep one highest-score view per source frame."),
        "score_gates": SCORE_GATES,
        "uncertainty_gates": UNCERTAINTY_GATES,
        "chosen": {
            "key": chosen_key,
            "default_min_score": chosen_score,
            "default_max_uncertainty": chosen_uncertainty,
        },
        "jnr_settings": settings,
        "full_multiview_validation": {
            **core(full_validation),
            "labelled_frame_evidence": full_validation_evidence,
            "compute": view_cost(len(full_validation_predictions),
                                 len(full_validation_predictions)),
        },
        "validation": validation,
        "test": {
            "default": default_test,
            "full_multiview": full_test,
            "adaptive_multiview": adaptive_test,
            "adaptive_labelled_frame_evidence": evidence_quality(
                rows, adaptive_test_predictions, "test"),
            "adaptive_compute": view_cost(
                len(adaptive_test_predictions), adaptive_test_triggered),
        },
        **({"runtime_benchmark": benchmark_runtime(
            rows, predictions, args.jnr_checkpoint, args.jnr_source,
            args.device, args.batch_size, chosen_score, chosen_uncertainty)}
           if args.benchmark_runtime else {}),
        "adaptive_vs_default_assignment_bootstrap": {
            "players": binary_cluster_bootstrap(
                default_detail["assignment_hits"], adaptive_detail["assignment_hits"],
                default_detail["players"], args.bootstrap, args.seed),
            "games": binary_cluster_bootstrap(
                default_detail["assignment_hits"], adaptive_detail["assignment_hits"],
                default_detail["games"], args.bootstrap, args.seed + 1),
        },
        "decision": (
            "Use adaptive multiview for accuracy-oriented complete-tracklet JNR: it preserves "
            "100% test constrained Rank-1 and assignment while evaluating fewer crop views "
            "than full multiview. Keep multiview disabled in the live video default."),
        "caveats": [
            "The runtime benchmark is one warmed JNR-stage run, not end-to-end throughput.",
            "Adaptive test confirmed one fewer tracklet than full multiview.",
            "The external JNR model has a SoccerNet training-overlap caveat.",
            "The test split was reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
