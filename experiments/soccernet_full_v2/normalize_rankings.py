"""Apply CSLS roster-hub correction to a compatible batch of ranking JSON files.

Unlike complete-tracklet assignment, this allows any number of observations and repeated players.
Every input must contain the full roster and the same scoring fingerprint.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from soccer_gif_reid.common import atomic_json
from .assign_tracklets import csls_scores, load_score_matrix


def normalize_ranking_batch(paths, neighbors):
    loaded = load_score_matrix(paths)
    normalized = csls_scores(loaded["scores"], neighbors)
    identities = loaded["identities"]
    observations = []
    for index, path in enumerate(loaded["paths"]):
        order = np.argsort(-normalized[index], kind="stable")
        observations.append({
            "observation": path.stem,
            "source": str(path.resolve()),
            "raw_identity": loaded["independent"][index],
            "normalized_identity": identities[order[0]],
            "changed_by_normalization": identities[order[0]] != loaded["independent"][index],
            "normalized_ranking": [
                {"identity": identities[column],
                 "normalized_score": float(normalized[index, column]),
                 "similarity": float(loaded["scores"][index, column])}
                for column in order
            ],
        })
    return {
        "method": "CSLS",
        "neighbors": neighbors,
        "checkpoint": loaded["checkpoint"],
        "scoring_fingerprint": loaded["scoring_fingerprint"],
        "scoring_config": loaded["payloads"][0].get("scoring_config"),
        "observations": observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings-dir", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, required=True,
                        help="Validation-selected CSLS neighbors (10 for crops, 2 for tracklets)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.neighbors < 1:
        parser.error("--neighbors must be positive")
    atomic_json(args.output, normalize_ranking_batch(
        sorted(args.rankings_dir.glob("*.json")), args.neighbors))


if __name__ == "__main__":
    main()
