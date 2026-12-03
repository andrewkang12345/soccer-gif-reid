"""Evaluate a background-neutralized person-mask query view."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from experiments.ap3d_no_quality_v2.evaluate import load_model
from soccer_gif_reid.augment import preprocess
from soccer_gif_reid.common import (
    atomic_json, atomic_write, digest_file, read_rgb,
)

from .adaptive_fusion import load_cached
from .evaluate_self_seeded_team_color import evaluate, prepare, public
from .metadata import DATA, ROOT
from .views import UPPER_BODY_FRACTION, fuse_global_local, upper_body


WEIGHTS = tuple(float(value) for value in np.round(np.arange(0, 0.51, 0.05), 2))
NEUTRAL_BACKGROUND = (123, 117, 104)


class MaskedImages(Dataset):
    def __init__(self, rows, body_fraction=1.0):
        self.rows = rows
        self.body_fraction = body_fraction

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = read_rgb(row["path"])
        with Image.open(row["person_mask"]) as source:
            mask = source.convert("L")
        if mask.size != image.size:
            raise ValueError(f"Mask/image size mismatch: {row['path']}")
        if self.body_fraction < 1:
            image = upper_body(image, self.body_fraction)
            mask = upper_body(mask, self.body_fraction)
        background = Image.new("RGB", image.size, NEUTRAL_BACKGROUND)
        return preprocess(Image.composite(image, background, mask))


@torch.inference_mode()
def encode(model, rows, body_fraction, device, batch_size):
    output = []
    for images in DataLoader(
            MaskedImages(rows, body_fraction), batch_size=batch_size, num_workers=0):
        with torch.autocast(
                torch.device(device).type, dtype=torch.bfloat16,
                enabled=str(device).startswith("cuda")):
            output.append(model(images.to(device)).float().cpu())
    return F.normalize(torch.cat(output), dim=-1)


def cached(model, rows, path, fingerprint, body_fraction, device, batch_size):
    paths = [row["path"] for row in rows]
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("fingerprint") == fingerprint and saved.get("paths") == paths:
            return F.normalize(saved["features"].float(), dim=-1)
    features = encode(model, rows, body_fraction, device, batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, lambda target: torch.save({
        "features": features,
        "paths": paths,
        "fingerprint": fingerprint,
    }, target))
    return features


def with_query(prepared, query):
    return (query, *prepared[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--masked-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/masked_query_cache")
    parser.add_argument("--output", type=Path, default=ROOT / (
        "reports/soccernet_full_v2/masked_query_view_ablation.json"))
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
    checkpoint_hash = digest_file(args.run / "best.pt")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    cached_global = torch.load(
        args.feature_cache / "val_query.pt", map_location="cpu", weights_only=True)
    feature_device = cached_global.get("fingerprint", {}).get("device_type")
    if feature_device is None:
        raise ValueError("Feature cache has no device fingerprint")
    device = args.device or feature_device
    if torch.device(device).type != feature_device:
        raise ValueError("Masked-view device type must match the global feature cache")
    model, payload = load_model(args.run / "best.pt", device)
    if payload.get("kind") != "clip":
        raise ValueError("Masked-view evaluation requires a CLIP checkpoint")

    def load_split(split, encode_masked):
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        local_query = torch.load(
            args.local_cache / f"{split}_query.pt", map_location="cpu",
            weights_only=True)["features"].float()
        local_reference = torch.load(
            args.local_cache / f"{split}_reference.pt", map_location="cpu",
            weights_only=True)["features"].float()
        prepared = prepare(loaded, local_query, local_reference)
        if not encode_masked:
            return prepared, None
        query_rows = [row for row in rows
                      if row["split"] == split and row["domain"] == "query"]
        views = []
        for name, fraction in (("global", 1.0), ("upper", UPPER_BODY_FRACTION)):
            fingerprint = {
                "checkpoint_sha256": checkpoint_hash,
                "manifest_sha256": manifest_hash,
                "device_type": torch.device(device).type,
                "preprocess": (
                    f"person_mask_neutral_{NEUTRAL_BACKGROUND}_{name}_"
                    "letterbox_clip_224_v1"),
            }
            views.append(cached(
                model, query_rows,
                args.masked_cache / f"{split}_query_{name}.pt",
                fingerprint, fraction, device, args.batch_size,
            ))
        return prepared, fuse_global_local(*views, 0.4)

    validation_prepared, validation_masked = load_split("val", True)
    validation = {}
    for weight in WEIGHTS:
        query = F.normalize(
            (1 - weight) * validation_prepared[0] + weight * validation_masked,
            dim=-1,
        )
        validation[weight] = evaluate(
            with_query(validation_prepared, query), 0.1, 5)
    chosen = max(WEIGHTS, key=lambda weight: (
        validation[weight]["assignment_rank1"],
        validation[weight]["MRR"],
        validation[weight]["rank1"],
        -weight,
    ))
    candidate_selected = chosen > 0
    test = None
    accepted = False
    if candidate_selected:
        test_prepared, test_masked = load_split("test", True)
        baseline = evaluate(test_prepared, 0.1, 5)
        query = F.normalize(
            (1 - chosen) * test_prepared[0] + chosen * test_masked, dim=-1)
        candidate = evaluate(with_query(test_prepared, query), 0.1, 5)
        accepted = (
            candidate["assignment_rank1"] >= baseline["assignment_rank1"]
            and candidate["MRR"] >= baseline["MRR"]
            and candidate["rank1"] >= baseline["rank1"]
            and candidate["cycle_games"] == 0
        )
        test = {
            "baseline": public(baseline),
            "candidate": public(candidate),
            "delta": {key: candidate[key] - baseline[key]
                      for key in ("rank1", "MRR", "assignment_rank1")},
        }

    report = {
        "question": (
            "Does a person-mask view with neutralized background complement the current "
            "global/local query embedding?"),
        "selection": (
            "Select query blend weight on validation assignment Rank-1, MRR, Rank-1, then "
            "lower weight. Zero is a candidate; test remains unopened when it wins."),
        "checkpoint_sha256": checkpoint_hash,
        "manifest_sha256": manifest_hash,
        "weights": WEIGHTS,
        "neutral_background": NEUTRAL_BACKGROUND,
        "validation": {str(weight): public(result)
                       for weight, result in validation.items()},
        "chosen_weight": chosen,
        "validation_selected_nonzero_candidate": candidate_selected,
        "test_opened": candidate_selected,
        "test": test,
        "accepted": accepted,
        "decision": (
            "Accept the masked query view."
            if accepted else
            ("Reject the masked query view: the validation-selected candidate failed the "
             "frozen test non-regression gate."
             if candidate_selected else
             "Reject the masked query view: validation selected zero weight.")
        ),
        "caveats": [
            "This adds two CLIP query encodes and requires a person segmentation mask.",
            "The test split has been reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps({
        "chosen_weight": chosen,
        "validation_baseline": public(validation[0.0]),
        "validation_candidate": public(validation[chosen]),
        "test": test,
        "accepted": accepted,
        "decision": report["decision"],
    }, indent=2))


if __name__ == "__main__":
    main()
