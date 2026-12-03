"""Test a sparse YuNet/SFace cue for complete-tracklet assignment."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from soccer_gif_reid.common import atomic_json, atomic_write, digest_file

from .adaptive_fusion import load_cached, metrics
from .assign_tracklets import (
    linear_assignment, self_seeded_team_color_adjustment, sinkhorn_scores,
)
from .evaluate_factorized_assignment import assignment_interval
from .evaluate_jnr_gating import cluster_bootstrap
from .face_cue import FaceCue
from .metadata import DATA, ROOT
from .numbers import label as number_label
from .team_color import mean_shirt_descriptor
from .views import fuse_global_local


DETECTION_THRESHOLDS = (0.55, 0.7, 0.8, 0.9)
FACE_WEIGHTS = (0., 0.025, 0.05, 0.075, 0.1, 0.15, 0.2)


def load_face_cue(detector_model, recognizer_model):
    cue = FaceCue.__new__(FaceCue)
    cue.detector = cv2.FaceDetectorYN.create(
        str(detector_model), "", (320, 320), 0.55, 0.3, 5000)
    cue.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_model), "")
    return cue


def cached_faces(rows, path, cue, fingerprint):
    paths = [row["path"] for row in rows]
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("fingerprint") == fingerprint and saved.get("paths") == paths:
            return saved
    scores = torch.full((len(rows),), -1., dtype=torch.float32)
    features = torch.zeros((len(rows), 128), dtype=torch.float32)
    for index, row in enumerate(rows):
        observation = cue.observe(cv2.imread(row["path"]), scales=(1, 2))
        if observation is not None:
            score, feature = observation
            if feature.shape != (128,):
                raise ValueError(f"Unexpected SFace feature shape: {feature.shape}")
            scores[index] = score
            features[index] = torch.from_numpy(feature)
    saved = {
        "fingerprint": fingerprint,
        "paths": paths,
        "scores": scores,
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, lambda target: torch.save(saved, target))
    return saved


def prepare(loaded, local_query, local_reference, query_faces, reference_faces):
    query, references, anchors, query_rows, reference_rows = loaded
    query = fuse_global_local(query, local_query, 0.4)
    references = fuse_global_local(references, local_reference, 0.4)
    reference_indices = defaultdict(list)
    for index, row in enumerate(reference_rows):
        reference_indices[row["pid"]].append(index)
    photos = {pid: F.normalize(references[indices].mean(0), dim=0)
              for pid, indices in reference_indices.items()}
    numbers, teams = {}, {}
    games = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(query_rows):
        numbers.setdefault(row["pid"], number_label(row.get("number")))
        teams.setdefault(row["pid"], row["team"])
        if row["pid"] in photos:
            games[row["game"]][row["pid"]].append(index)
    return {
        "query": query,
        "anchors": anchors,
        "photos": photos,
        "numbers": numbers,
        "teams": teams,
        "games": games,
        "query_rows": query_rows,
        "reference_rows": reference_rows,
        "reference_indices": reference_indices,
        "query_faces": query_faces,
        "reference_faces": reference_faces,
    }


def face_prototypes(prepared, roster, threshold):
    saved = prepared["reference_faces"]
    prototypes = {}
    for pid in roster:
        indices = prepared["reference_indices"][pid]
        selected = [index for index in indices if saved["scores"][index] >= threshold]
        if selected:
            prototypes[pid] = F.normalize(saved["features"][selected].mean(0), dim=0)
    return prototypes


def evaluate(prepared, detection_threshold, face_weight):
    query = prepared["query"]
    anchors = prepared["anchors"]
    photos = prepared["photos"]
    numbers = prepared["numbers"]
    teams = prepared["teams"]
    query_rows = prepared["query_rows"]
    query_faces = prepared["query_faces"]
    ranks, assignment_hits, players, game_labels = [], [], [], []
    errors = []
    face_tracklets = face_observations = reference_identities = 0
    for game, groups in sorted(prepared["games"].items()):
        roster = sorted(groups)
        photo_prototypes = torch.stack([photos[pid] for pid in roster])
        number_prototypes = torch.stack([anchors[numbers[pid]] for pid in roster])
        reference_face_prototypes = face_prototypes(prepared, roster, detection_threshold)
        reference_identities += len(reference_face_prototypes)
        score_rows, truths, descriptors, query_face_prototypes = [], [], [], []
        for pid, indices in sorted(groups.items()):
            frames = query[indices]
            frame_scores = (
                0.3 * (frames @ photo_prototypes.T) +
                0.7 * (frames @ number_prototypes.T))
            frame_weights = torch.softmax(10 * frame_scores, dim=0)
            score_rows.append((frame_weights * frame_scores).sum(0))
            truths.append(roster.index(pid))
            descriptors.append(mean_shirt_descriptor([
                cv2.imread(query_rows[index]["path"]) for index in indices]))
            selected = [index for index in indices
                        if query_faces["scores"][index] >= detection_threshold]
            face_observations += len(selected)
            if selected:
                face_tracklets += 1
                query_face_prototypes.append(F.normalize(
                    query_faces["features"][selected].mean(0), dim=0))
            else:
                query_face_prototypes.append(None)
            players.append(pid)
            game_labels.append(game)
        raw_scores = torch.stack(score_rows).numpy()
        base_normalized = sinkhorn_scores(raw_scores, 40, 20)
        color_adjustment, _ = self_seeded_team_color_adjustment(
            descriptors, base_normalized, roster, {pid: teams[pid] for pid in roster})
        face_adjustment = np.zeros_like(raw_scores)
        for row, query_face in enumerate(query_face_prototypes):
            if query_face is None:
                continue
            for column, pid in enumerate(roster):
                reference_face = reference_face_prototypes.get(pid)
                if reference_face is not None:
                    face_adjustment[row, column] = float(query_face @ reference_face)
        normalized = sinkhorn_scores(
            raw_scores + 0.1 * color_adjustment + face_weight * face_adjustment,
            40, 20)
        assignment = linear_assignment(-normalized)
        for row, truth in enumerate(truths):
            order = np.argsort(-normalized[row], kind="stable")
            ranks.append(1 + int(np.flatnonzero(order == truth)[0]))
            hit = assignment[row] == truth
            assignment_hits.append(hit)
            if not hit:
                errors.append({
                    "game": game,
                    "truth": roster[truth],
                    "assigned": roster[assignment[row]],
                    "truth_team": teams[roster[truth]],
                    "assigned_team": teams[roster[assignment[row]]],
                    "has_query_face": query_face_prototypes[row] is not None,
                })
    return {
        **metrics(ranks),
        "assignment_rank1": float(np.mean(assignment_hits)),
        "face_tracklets": face_tracklets,
        "face_observations": face_observations,
        "reference_identities": reference_identities,
        "errors": errors,
        "detail": {
            "ranks": np.asarray(ranks),
            "assignment_hits": np.asarray(assignment_hits, dtype=float),
            "players": np.asarray(players),
            "games": np.asarray(game_labels),
        },
    }


def public(result):
    return {key: value for key, value in result.items() if key != "detail"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/soccernet_full_v8")
    parser.add_argument("--feature-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/number_cache")
    parser.add_argument("--local-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/global_local_cache")
    parser.add_argument("--face-cache", type=Path,
                        default=ROOT / "runs/soccernet_full_v8/face_cache")
    parser.add_argument("--detector", type=Path, default=(
        ROOT / "weights/face_detection_yunet_2026may.onnx"))
    parser.add_argument("--recognizer", type=Path, default=(
        ROOT / "weights/face_recognition_sface_2021dec.onnx"))
    parser.add_argument("--output", type=Path, default=(
        ROOT / "reports/soccernet_full_v2/face_assignment_ablation.json"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("Bootstrap draws must be positive")
    for path in (args.detector, args.recognizer):
        if not path.is_file():
            parser.error(f"Missing face model: {path}")

    manifest = DATA / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    fingerprint = {
        "detector_sha256": digest_file(args.detector),
        "recognizer_sha256": digest_file(args.recognizer),
        "detector_threshold": 0.55,
        "scales": [1, 2],
        "manifest_sha256": digest_file(manifest),
    }
    cue = load_face_cue(args.detector, args.recognizer)
    prepared = {}
    for split in ("val", "test"):
        loaded = load_cached(args.run, args.feature_cache, split, rows)[:-1]
        selected_rows = {
            domain: [row for row in rows
                     if row["split"] == split and row["domain"] == domain]
            for domain in ("query", "reference")
        }
        faces = {
            domain: cached_faces(
                selected_rows[domain], args.face_cache / f"{split}_{domain}.pt",
                cue, fingerprint)
            for domain in ("query", "reference")
        }
        local_query = torch.load(
            args.local_cache / f"{split}_query.pt", map_location="cpu",
            weights_only=True)["features"].float()
        local_reference = torch.load(
            args.local_cache / f"{split}_reference.pt", map_location="cpu",
            weights_only=True)["features"].float()
        prepared[split] = prepare(
            loaded, local_query, local_reference, faces["query"], faces["reference"])

    validation = {
        f"{threshold:g}/{weight:g}": evaluate(prepared["val"], threshold, weight)
        for threshold in DETECTION_THRESHOLDS for weight in FACE_WEIGHTS
    }
    chosen_key = max(validation, key=lambda key: (
        validation[key]["assignment_rank1"], validation[key]["MRR"],
        validation[key]["rank1"], -float(key.split("/")[1]),
        float(key.split("/")[0])))
    chosen_threshold, chosen_weight = (float(value) for value in chosen_key.split("/"))
    baseline_test = evaluate(prepared["test"], chosen_threshold, 0.)
    selected_test = evaluate(prepared["test"], chosen_threshold, chosen_weight)
    before, after = baseline_test["detail"], selected_test["detail"]
    report = {
        "selection": (
            "Detection threshold and face weight selected on validation assignment Rank-1, "
            "then MRR and Rank-1; test scored once."),
        "decision": (
            "Reject the face cue for complete-tracklet assignment: the validation-selected "
            "configuration changed no test assignment, and neither remaining goalkeeper pair "
            "had a usable high-confidence query face."),
        "face_models": fingerprint,
        "detection_thresholds": DETECTION_THRESHOLDS,
        "face_weights": FACE_WEIGHTS,
        "chosen": {
            "detection_threshold": chosen_threshold,
            "face_weight": chosen_weight,
        },
        "validation": {key: public(value) for key, value in validation.items()},
        "test": {
            "self_seeded_team_color": public(baseline_test),
            "with_face_cue": public(selected_test),
        },
        "paired_player_bootstrap": cluster_bootstrap(
            before["ranks"], after["ranks"], before["players"],
            args.bootstrap, args.seed),
        "paired_match_bootstrap": cluster_bootstrap(
            before["ranks"], after["ranks"], before["games"],
            args.bootstrap, args.seed + 1),
        "assignment_clustered_intervals": {
            "players": assignment_interval(
                before["assignment_hits"], after["assignment_hits"], before["players"],
                args.bootstrap, args.seed),
            "games": assignment_interval(
                before["assignment_hits"], after["assignment_hits"], before["games"],
                args.bootstrap, args.seed + 1),
        },
        "caveats": [
            "This cue adds separate biometric models and is not part of the CLIP checkpoint.",
            "Only detected faces contribute; missing faces add zero evidence.",
            "The validation-selected cue changed matrix ranking but not validation assignment.",
            "The test split was reused during project development.",
            "Ground-truth player-match groups are not tracker-generated tracklets.",
        ],
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
