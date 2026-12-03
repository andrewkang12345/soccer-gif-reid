"""Compare frozen DINOv2-S and CLIP-L with matched, soccer-trained projection heads."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import torch
from pytorch_metric_learning.losses import CircleLoss
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiments.ap3d_no_quality_v2.evaluate import load_model
from scripts.relocate_data import local_image_path
from soccer_gif_reid.augment import CLIP_MEAN, CLIP_STD
from soccer_gif_reid.common import atomic_json, atomic_write, digest_file, seed_everything, seed_for
from soccer_gif_reid.metrics import retrieval_metrics
from soccer_gif_reid.model import ProjectionModel, build_model
from soccer_gif_reid.train import cross_domain_circle

from .compare_runs import per_query
from .metadata import DATA, ROOT
from .report import per_match
from .train import Images
from .train_v2 import MatchPairs

DINO_REPO = "facebook/dinov2-small"
DINO_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
V8_MANIFEST_SHA256 = "4f9de598127cd103783728c1127ab00db84ec23193c85ce6284f04ab6cca1ab6"
V8 = ROOT / "runs/soccernet_full_v8"
SEED = 42


def dinov2_encoder(device):
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(DINO_REPO, revision=DINO_REVISION)
    model = AutoModel.from_pretrained(
        DINO_REPO, revision=DINO_REVISION, use_safetensors=True
    ).eval().to(device)
    mean = torch.tensor(processor.image_mean, device=device)[:, None, None]
    std = torch.tensor(processor.image_std, device=device)[:, None, None]
    # Use the same letterbox geometry as CLIP, with DINOv2's channel normalization.
    scale = CLIP_STD.to(device) / std
    shift = (CLIP_MEAN.to(device) - mean) / std

    def encode(images):
        return model(pixel_values=images * scale + shift).last_hidden_state[:, 0].float()

    return encode


@torch.inference_mode()
def extract(encode, split, device, workers, dataset=Images):
    result = {}
    for domain, key in (("query", "query"), ("reference", "gallery")):
        rows = split[domain]
        image_rows = [{"path": local_image_path(row["path"], ROOT)} for row in rows]
        batches = DataLoader(dataset(image_rows), batch_size=16, num_workers=workers, pin_memory=True)
        features = []
        for batch in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = encode(batch.to(device, non_blocking=True))
            features.append(F.normalize(output.float(), dim=-1).cpu())
        result[key] = torch.cat(features)
        result[f"{key}_ids"] = [row["pid"] for row in rows]
        result[f"{key}_paths"] = [row["path"] for row in rows]
    return result


def whole_split(features):
    return retrieval_metrics(features["query"], features["gallery"],
                             features["query_ids"], features["gallery_ids"])


@torch.inference_mode()
def project(head, features, device):
    head.eval()
    return {
        **features,
        **{key: F.normalize(head(features[key].to(device)), dim=-1).cpu()
           for key in ("query", "gallery")},
    }


def training_batches(split, epochs, steps):
    sampler = MatchPairs(split["query"], split["reference"], steps=steps, batch=16)
    positions = {}
    for domain in ("query", "reference"):
        positions[domain] = defaultdict(list)
        for index, row in enumerate(split[domain]):
            positions[domain][row["pid"]].append(index)
    batches = []
    for epoch in range(epochs):
        ids, queries, refs = [], [], []
        for step in range(steps):
            rng = np.random.default_rng(seed_for(SEED, epoch, step))
            players = sampler.identities(rng)
            ids.append([sampler.index[pid] for pid in players])
            queries.append([rng.choice(positions["query"][pid]) for pid in players])
            refs.append([rng.choice(positions["reference"][pid]) for pid in players])
        batches.append(torch.tensor([queries, refs, ids], dtype=torch.long))
    return batches


def train_head(features, batches, device):
    seed_everything(SEED)
    query, gallery = (features["train"][key].to(device) for key in ("query", "gallery"))
    head = ProjectionModel(input_dim=query.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = CircleLoss(m=0.4, gamma=80)
    best_score = -1.0
    history = []
    for epoch, batch_indices in enumerate(batches):
        head.train()
        losses = []
        steps = batch_indices.shape[1]
        for step, (q_idx, g_idx, labels) in enumerate(batch_indices.to(device).unbind(dim=1)):
            step_count = epoch * steps + step + 1
            warmup = min(1.0, step_count / (2 * steps))
            cosine = math.cos(math.pi * step_count / (len(batches) * steps))
            optimizer.param_groups[0]["lr"] = 0.001 * warmup * (0.1 + 0.45 * (1 + cosine))
            optimizer.zero_grad(set_to_none=True)
            vectors = F.normalize(head(torch.cat([query[q_idx], gallery[g_idx]])), dim=-1)
            loss = cross_domain_circle(loss_fn, *vectors.chunk(2), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        validation = whole_split(project(head, features["val"], device))
        history.append({"epoch": epoch + 1, "loss": float(torch.stack(losses).mean()),
                        "rank1": validation["rank1"], "mAP": validation["mAP"]})
        if validation["mAP"] > best_score:
            best_score = validation["mAP"]
            best_state = deepcopy(head.state_dict())
            best_epoch = epoch + 1
        print(f"Epoch {epoch + 1:2d} validation mAP {validation['mAP']:.4f}", flush=True)
    head.load_state_dict(best_state)
    return head, {"best_epoch": best_epoch, "history": history}


def paired_difference(first, second, draws):
    assert first.keys() == second.keys()
    clusters = defaultdict(list)
    for path, row in first.items():
        other = second[path]
        assert row["player"] == other["player"] and row["match"] == other["match"]
        clusters[row["player"]].append([row["hit"] - other["hit"], row["ap"] - other["ap"]])
    arrays = [np.array(clusters[pid]) for pid in sorted(clusters)]
    counts = np.array([len(array) for array in arrays])
    sums = np.array([array.sum(axis=0) for array in arrays])
    sampled = np.random.default_rng(4).integers(0, len(arrays), size=(draws, len(arrays)))
    distribution = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1, keepdims=True)
    deltas = sums.sum(axis=0) / counts.sum()
    bounds = np.quantile(distribution, [0.025, 0.975], axis=0)
    return {metric: {"difference": float(deltas[index]), "ci95": bounds[:, index].tolist()}
            for index, metric in enumerate(("rank1", "mAP"))}


def save_features(path, features):
    atomic_write(path, lambda tmp: torch.save(features, tmp))
    return path


def baseline_artifact(cached, checkpoint, output, split, device, workers):
    if cached.is_file():
        return cached
    print(f"Extracting baseline embeddings from {checkpoint}", flush=True)
    model, _ = load_model(checkpoint, device)
    return save_features(output, extract(model, split, device, workers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/soccernet_dinov2_comparison")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.steps < 1 or args.workers < 0:
        parser.error("Epochs and steps must be positive; workers must be nonnegative")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    seed_everything(SEED)

    manifest = DATA / "manifest.jsonl"
    manifest_hash = digest_file(manifest)
    audit = json.loads((DATA / "final_audit.json").read_text())
    if not audit["review_passed"] or not manifest_hash == audit["manifest_sha256"] == V8_MANIFEST_SHA256:
        raise ValueError("Expected the original audited v8 manifest from the data archive")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    splits = {
        split: {domain: [r for r in rows if r["split"] == split and r["domain"] == domain]
                for domain in ("query", "reference")}
        for split in ("train", "val", "test")
    }
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    artifacts = {}
    history = {}
    batches = training_batches(splits["train"], args.epochs, args.steps)
    for name in ("dinov2", "clip"):
        print(f"Extracting {name} embeddings", flush=True)
        encoder = (dinov2_encoder(device) if name == "dinov2"
                   else build_model(device, ROOT / "weights").eval().encode_base)
        features = {}
        for split in ("test", "val", "train"):
            features[split] = extract(encoder, splits[split], device, args.workers)
            print(f"Encoded {name} {split}", flush=True)
        if name == "dinov2":
            artifacts["frozen_dinov2"] = save_features(out / "frozen_dinov2_test.pt", features["test"])
        else:
            extracted = save_features(out / "clip_reextracted_test.pt", features["test"])
            cached = V8 / "frozen_clip_test_features.pt"
            artifacts["frozen_clip"] = cached if cached.is_file() else extracted
        del encoder

        head, history[name] = train_head(features, batches, device)
        artifacts[f"{name}_soccer_head"] = save_features(
            out / f"{name}_head_test.pt", project(head, features["test"], device))
        atomic_write(out / f"{name}_head.pt", lambda path: torch.save({
            "state_dict": {key: value.cpu() for key, value in head.state_dict().items()},
            "input_dim": features["train"]["query"].shape[1],
            "manifest_sha256": manifest_hash, "encoder": name,
            "encoder_revision": DINO_REVISION if name == "dinov2" else None,
            "selected_epoch": history[name]["best_epoch"],
        }, path))
        del head

    for name, cached, checkpoint in (
        ("nba_projection", V8 / "nba_test_features.pt", ROOT / "runs/ap3d_no_quality_v2/clip/best.pt"),
        ("soccer_v8", V8 / "test_features.pt", V8 / "best.pt"),
    ):
        artifacts[name] = baseline_artifact(
            cached, checkpoint, out / f"{name}_test.pt", splits["test"], device, args.workers)

    metrics = {}
    cases = {}
    for name, path in artifacts.items():
        features = torch.load(path, map_location="cpu", weights_only=True)
        for domain, key in (("query", "query"), ("reference", "gallery")):
            expected = splits["test"][domain]
            assert features[f"{key}_paths"] == [r["path"] for r in expected], name
            assert features[f"{key}_ids"] == [r["pid"] for r in expected], name
        metrics[name] = {"whole_split": whole_split(features), "within_match": per_match(path)}
        cases[name] = per_query(path)

    pairs = (("frozen_dinov2", "frozen_clip"), ("dinov2_soccer_head", "clip_soccer_head"),
             ("dinov2_soccer_head", "frozen_dinov2"), ("soccer_v8", "dinov2_soccer_head"))
    atomic_json(out / "comparison.json", {
        "manifest_sha256": manifest_hash, "dinov2_revision": DINO_REVISION, "seed": SEED,
        "epochs": args.epochs, "steps_per_epoch": args.steps, "identities_per_batch": 16,
        "training_views": "Cached unaugmented train images; identical match-balanced batches",
        "checkpoint_selection": "Whole-split photo mAP on validation",
        "metrics": metrics, "training": history, "bootstrap_draws": 5000,
        "within_match_paired_player_bootstrap": {
            f"{a}_minus_{b}": paired_difference(cases[a], cases[b], 5000) for a, b in pairs
        },
    })


if __name__ == "__main__":
    main()
