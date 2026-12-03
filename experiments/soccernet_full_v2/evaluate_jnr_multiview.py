"""Select an occlusion-resistant multi-view crop policy for external JNR."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from soccer_gif_reid.common import atomic_json, default_device, digest_file

from .adaptive_fusion import load_cached
from .evaluate_factorized_jnr_assignment import evaluate, prepare
from .evaluate_jnr_gating import binary_cluster_bootstrap, evaluate_split
from .jersey_model import MULTIVIEW_CROPS, JerseyModelReader
from .metadata import DATA, ROOT
from .numbers import label as number_label


VIEWS = {
    name: crop for name, crop in zip(
        ("default", "top50", "mid10_55"), MULTIVIEW_CROPS)
}
CANDIDATES = (
    ("default",),
    ("default", "top50"),
    ("default", "mid10_55"),
    ("top50", "mid10_55"),
    ("default", "top50", "mid10_55"),
)


def fingerprint(checkpoint, source, manifest, name, crop):
    return {
        "checkpoint_sha256": digest_file(checkpoint),
        "source_model_sha256": digest_file(source / "src/uncertainty_jnr/model.py"),
        "manifest_sha256": digest_file(manifest),
        "preprocess": "vertical_region_resize_224_full_probabilities_v1",
        "view": name,
        "crop_start": crop[0],
        "crop_end": crop[1],
    }


def generate(rows, checkpoint, source, device, batch_size, crop):
    reader = JerseyModelReader(
        checkpoint, source, range(100), device=device, min_score=0,
        max_uncertainty=1, batch_size=batch_size,
        crop_start=crop[0], crop_end=crop[1])
    output = {}
    for split in ("val", "test"):
        selected = [row for row in rows
                    if row["split"] == split and row["domain"] == "query"]
        predictions = []
        for start in range(0, len(selected), 128):
            block = selected[start:start + 128]
            crops = [cv2.imread(row["path"]) for row in block]
            if any(crop is None for crop in crops):
                raise ValueError("A query crop could not be read")
            raw = reader.predict_crops(crops)
            predictions.extend({"path": row["path"], **prediction}
                               for row, prediction in zip(block, raw))
        output[split] = predictions
    return output


def load_or_generate(rows, path, expected_fingerprint, checkpoint, source,
                     device, batch_size, crop):
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("fingerprint") != expected_fingerprint:
            raise ValueError(f"JNR view cache fingerprint mismatch: {path}")
        predictions = payload["predictions"]
    else:
        predictions = generate(rows, checkpoint, source, device, batch_size, crop)
        atomic_json(path, {"fingerprint": expected_fingerprint,
                           "predictions": predictions})
    for split in ("val", "test"):
        expected = [row["path"] for row in rows
                    if row["split"] == split and row["domain"] == "query"]
        if [row["path"] for row in predictions[split]] != expected:
            raise ValueError(f"{split} JNR view paths do not match the manifest")
    return predictions


def combine(view_predictions, names, split):
    rows = [view_predictions[name][split] for name in names]
    if len({len(values) for values in rows}) != 1:
        raise ValueError("JNR views must contain the same number of predictions")
    combined = []
    for candidates in zip(*rows):
        paths = {candidate["path"] for candidate in candidates}
        if len(paths) != 1:
            raise ValueError("JNR view prediction paths are misaligned")
        # One vote per source frame: select the most confident view rather than counting
        # correlated crops as independent observations.
        best = max(candidates, key=lambda row: (row["score"], -row["uncertainty"]))
        combined.append(dict(best))
    return combined


def evidence_quality(rows, predictions, split):
    expected = [row for row in rows
                if row["split"] == split and row["domain"] == "query"]
    if len(expected) != len(predictions):
        raise ValueError("Need one JNR prediction per labelled query crop")
    true_probabilities, weighted_excess, hits = [], [], []
    for row, prediction in zip(expected, predictions):
        number = number_label(row.get("number"))
        probabilities = prediction["number_probabilities"]
        probability = float(probabilities[number])
        true_probabilities.append(probability)
        weighted_excess.append(
            (1 - float(prediction["uncertainty"])) * (probability - 1 / len(probabilities)))
        hits.append(prediction["number"] == number)
    return {
        "frame_top1_accuracy": float(np.mean(hits)),
        "mean_true_number_probability": float(np.mean(true_probabilities)),
        "mean_uncertainty_weighted_true_excess": float(np.mean(weighted_excess)),
        "frames": len(expected),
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
        ROOT / "reports/soccernet_full_v2/jnr_multiview_ablation.json"))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.bootstrap < 1:
        parser.error("Batch size and bootstrap draws must be positive")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    args.prediction_dir.mkdir(parents=True, exist_ok=True)
    predictions = {}
    fingerprints = {}
    for name, crop in VIEWS.items():
        fingerprints[name] = fingerprint(
            args.jnr_checkpoint, args.jnr_source, manifest, name, crop)
        predictions[name] = load_or_generate(
            rows, args.prediction_dir / f"{name}.json", fingerprints[name],
            args.jnr_checkpoint, args.jnr_source, args.device, args.batch_size, crop)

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
    loaded = {split: load_cached(
        args.run, args.feature_cache, split, rows)[:-1] for split in ("val", "test")}

    validation = {}
    for names in CANDIDATES:
        key = "+".join(names)
        validation[key] = evaluate_split(
            loaded["val"], combine(predictions, names, "val"), **settings,
            bootstrap=args.bootstrap, seed=args.seed)
        validation[key]["labelled_frame_evidence"] = evidence_quality(
            rows, combine(predictions, names, "val"), "val")

    def selection_key(names):
        result = validation["+".join(names)]
        precision = result["confirmed_precision"]
        safe_precision = -1 if precision is None else precision
        return (
            safe_precision == 1.0,
            result["number_constrained_assignment_rank1"],
            result["number_constrained"]["MRR"],
            result["confirmed_coverage"],
            result["labelled_frame_evidence"]["frame_top1_accuracy"],
            result["labelled_frame_evidence"]["mean_uncertainty_weighted_true_excess"],
            result["labelled_frame_evidence"]["mean_true_number_probability"],
            result["baseline_assignment_rank1"],
            result["baseline"]["MRR"],
            -len(names),
        )

    chosen = max(CANDIDATES, key=selection_key)
    default_test = evaluate_split(
        loaded["test"], combine(predictions, ("default",), "test"), **settings,
        bootstrap=args.bootstrap, seed=args.seed)
    selected_test = evaluate_split(
        loaded["test"], combine(predictions, chosen, "test"), **settings,
        bootstrap=args.bootstrap, seed=args.seed)

    default_prepared = prepare(
        loaded["test"], combine(predictions, ("default",), "test"), **settings)
    selected_prepared = prepare(
        loaded["test"], combine(predictions, chosen, "test"), **settings)
    before, after = evaluate(default_prepared), evaluate(selected_prepared)
    report = {
        "selection": (
            "Policy selected on validation: require 100% confirmed precision, then maximize "
            "constrained assignment, constrained MRR, confirmed coverage, labelled frame-level "
            "number accuracy/evidence, pre-constraint assignment/MRR, and finally prefer fewer "
            "views."),
        "views": {name: {"crop_start": crop[0], "crop_end": crop[1]}
                  for name, crop in VIEWS.items()},
        "per_frame_fusion": "Keep one view with highest score, then lowest uncertainty.",
        "prediction_fingerprints": fingerprints,
        "jnr_settings": settings,
        "candidates": ["+".join(names) for names in CANDIDATES],
        "chosen": "+".join(chosen),
        "validation": validation,
        "test": {"default": default_test, "selected": selected_test},
        "selected_vs_default_assignment_bootstrap": {
            "players": binary_cluster_bootstrap(
                before["detail"]["assignment_hits"], after["detail"]["assignment_hits"],
                before["detail"]["players"], args.bootstrap, args.seed),
            "games": binary_cluster_bootstrap(
                before["detail"]["assignment_hits"], after["detail"]["assignment_hits"],
                before["detail"]["games"], args.bootstrap, args.seed + 1),
        },
        "caveats": [
            "The test split was reused during project development.",
            "The external JNR model has a SoccerNet training-overlap caveat.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
            "Multiple crop views increase external-JNR encoding cost linearly.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
