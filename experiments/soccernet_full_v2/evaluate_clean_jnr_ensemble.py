"""Fuse two independently trained split-clean jersey-number heads."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from soccer_gif_reid.common import atomic_json, default_device, digest_file

from .adaptive_fusion import load_cached
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .train_clean_factorized_jnr import (
    FactorizedNumberHead, aggregate_tracklets, apply_threshold, choose_threshold, summary,
)
from .train_clean_image_jnr import ImageNumberModel, evaluate as evaluate_image


WEIGHTS = tuple(float(value) for value in np.round(np.arange(0, 1.01, 0.1), 1))
PRIOR_STRENGTHS = (0., 0.05, 0.1, 0.2, 0.3, 0.5)
MIN_CONFIRMATION_FRAMES = 2


def standardize(values):
    values = np.asarray(values, dtype=np.float64)
    return (values - values.mean()) / max(values.std(), 1e-8)


def fuse(image_items, feature_items, rows, image_weight, log_prior, prior_strength):
    feature_by_key = {(item["game"], item["pid"]): item for item in feature_items}
    roster = defaultdict(set)
    for row in rows:
        roster[row["game"]].add(number_label(row.get("number")))
    output = []
    for image in image_items:
        feature = feature_by_key[(image["game"], image["pid"])]
        if image["truth"] != feature["truth"]:
            raise ValueError("Image and feature heads disagree on the tracklet label")
        scores = (image_weight * standardize(image["number_scores"]) +
                  (1 - image_weight) * standardize(feature["number_scores"]) -
                  prior_strength * log_prior)
        truth = image["truth"]
        raw_order = np.argsort(-scores, kind="stable") + 1
        allowed = np.asarray(sorted(roster[image["game"]]))
        order = np.argsort(-scores[allowed - 1], kind="stable")
        ranked = allowed[order]
        top = scores[ranked[:2] - 1]
        prediction = int(ranked[0])
        heads_agree = (
            image["prediction"] == feature["prediction"] == prediction)
        output.append({
            "game": image["game"],
            "pid": image["pid"],
            "truth": truth,
            "prediction": prediction,
            "correct": prediction == truth,
            "margin": float(top[0] - top[1]) if len(top) > 1 else float("inf"),
            "raw_rank": 1 + int(np.flatnonzero(raw_order == truth)[0]),
            "roster_rank": 1 + int(np.flatnonzero(ranked == truth)[0]),
            "frames": image["frames"],
            "image_prediction": image["prediction"],
            "feature_prediction": feature["prediction"],
            "heads_agree": heads_agree,
            "number_scores": scores.tolist(),
        })
    return output


def load_feature_items(args, rows, split, payload, device):
    global_loaded = load_cached(args.run, args.feature_cache, split, rows)
    local = torch.load(
        args.local_feature_cache / f"{split}_query.pt", map_location="cpu",
        weights_only=True)["features"].float()
    features = torch.cat((global_loaded[0], torch.nn.functional.normalize(local, dim=1)), dim=1)
    model = FactorizedNumberHead(
        payload["input_dim"], payload["config"]["hidden_dim"],
        payload["config"]["dropout"])
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return aggregate_tracklets(
        model, features, global_loaded[3], device, include_scores=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--feature-checkpoint", type=Path, default=(
        ROOT / "runs/soccernet_full_v8/clean_factorized_jnr.pt"))
    parser.add_argument("--image-checkpoint", type=Path, default=(
        ROOT / "runs/soccernet_full_v8/clean_image_jnr_final.pt"))
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/clean_jnr_ensemble.json"))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    feature_payload = torch.load(
        args.feature_checkpoint, map_location="cpu", weights_only=True)
    image_payload = torch.load(args.image_checkpoint, map_location="cpu", weights_only=True)
    if (feature_payload.get("manifest_sha256") != manifest_hash or
            image_payload.get("manifest_sha256") != manifest_hash):
        raise ValueError("JNR checkpoints do not match the manifest")
    image_model = ImageNumberModel(pretrained=False)
    image_model.load_state_dict(image_payload["state_dict"])
    image_model.to(args.device).eval()

    heads = {}
    for split in ("val", "test"):
        split_rows = [row for row in rows
                      if row["split"] == split and row["domain"] == "query"]
        image_items = evaluate_image(
            image_model, split_rows, torch.device(args.device), args.batch_size, 0,
            include_scores=True)
        feature_items = load_feature_items(
            args, rows, split, feature_payload, torch.device(args.device))
        heads[split] = (split_rows, image_items, feature_items)

    train_tracklets = {}
    for row in rows:
        if row["split"] == "train" and row["domain"] == "query":
            train_tracklets.setdefault(
                (row["game"], row["pid"]), number_label(row.get("number")))
    counts = np.bincount(list(train_tracklets.values()), minlength=100)[1:]
    log_prior = standardize(np.log(counts + 1.))

    validation = {
        (weight, strength): fuse(
            heads["val"][1], heads["val"][2], heads["val"][0], weight,
            log_prior, strength)
        for weight in WEIGHTS for strength in PRIOR_STRENGTHS
    }
    chosen = max(validation, key=lambda candidate: (
        summary(validation[candidate])["roster_rank1"],
        summary(validation[candidate])["roster_mrr"],
        summary(validation[candidate])["raw_rank1"],
        summary(validation[candidate])["raw_mrr"],
        -candidate[1],
        -abs(candidate[0] - 1.),
    ))
    validation_items = validation[chosen]
    validation_repeated = [
        item for item in validation_items
        if item["frames"] >= MIN_CONFIRMATION_FRAMES and item["heads_agree"]]
    threshold = choose_threshold(validation_repeated)
    threshold["eligible_tracklets"] = len(validation_repeated)
    threshold["overall_coverage"] = threshold["confirmed"] / len(validation_items)
    confirmed_validation = [
        {key: item[key] for key in (
            "game", "pid", "truth", "prediction", "correct", "margin", "frames",
            "image_prediction", "feature_prediction", "heads_agree")}
        for item in validation_repeated if item["margin"] >= threshold["threshold"]
    ]
    test_items = fuse(
        heads["test"][1], heads["test"][2], heads["test"][0], chosen[0],
        log_prior, chosen[1])
    test_repeated = [item for item in test_items
                     if item["frames"] >= MIN_CONFIRMATION_FRAMES and item["heads_agree"]]
    test_confirmation = apply_threshold(test_repeated, threshold["threshold"])
    test_confirmation["errors"] = [
        {key: item[key] for key in (
            "game", "pid", "truth", "prediction", "margin", "frames",
            "image_prediction", "feature_prediction", "heads_agree")}
        for item in test_confirmation["errors"]
    ]
    test_confirmation["eligible_tracklets"] = len(test_repeated)
    test_confirmation["overall_coverage"] = (
        test_confirmation["confirmed"] / len(test_items))
    confirmed_test = [
        {key: item[key] for key in (
            "game", "pid", "truth", "prediction", "correct", "margin", "frames",
            "image_prediction", "feature_prediction", "heads_agree")}
        for item in test_repeated if item["margin"] >= threshold["threshold"]
    ]
    report = {
        "protocol": (
            "Both heads trained on train only; image/feature mixture and zero-observed-error "
            "threshold selected on validation; test scored after choices were frozen."),
        "manifest_sha256": manifest_hash,
        "feature_checkpoint_sha256": digest_file(args.feature_checkpoint),
        "image_checkpoint_sha256": digest_file(args.image_checkpoint),
        "weights": WEIGHTS,
        "prior_strengths": PRIOR_STRENGTHS,
        "train_tracklet_number_counts": counts.tolist(),
        "chosen_image_weight": chosen[0],
        "chosen_prior_strength": chosen[1],
        "minimum_confirmation_frames": MIN_CONFIRMATION_FRAMES,
        "confirmation_requires_head_agreement": True,
        "validation_sweep": {
            f"image={weight:g},prior={strength:g}": summary(items)
            for (weight, strength), items in validation.items()
        },
        "validation": {
            "metrics": summary(validation_items),
            "confirmation": threshold,
            "confirmed": confirmed_validation,
        },
        "test": {
            "metrics": summary(test_items),
            "confirmation": test_confirmation,
            "confirmed": confirmed_test,
            "errors": [
                {key: item[key] for key in (
                    "game", "pid", "truth", "prediction", "margin", "frames",
                    "raw_rank", "roster_rank")}
                for item in test_items if not item["correct"]
            ],
        },
        "accepted_for_constraints": test_confirmation["precision"] == 1.,
        "decision": (
            "Retain the ensemble as a jersey-number accuracy candidate, but reject hard "
            "constraints because validation calibration did not preserve perfect test precision."
            if chosen != (1., 0.) and test_confirmation["precision"] != 1. else
            ("Retain the ensemble for downstream constraint testing."
             if chosen != (1., 0.) else
             "Reject the feature-head addition because validation retained the image head alone.")),
        "caveats": [
            "The test split has been reused during project development.",
            "Roster masking assumes match rosters are known.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "chosen_image_weight": chosen[0],
        "chosen_prior_strength": chosen[1],
        "validation": report["validation"],
        "test": {"metrics": report["test"]["metrics"],
                 "confirmation": report["test"]["confirmation"],
                 "error_count": len(report["test"]["errors"])},
        "decision": report["decision"],
    }, indent=2))


if __name__ == "__main__":
    main()
