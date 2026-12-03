"""Assign complete tracklets to roster identities with a one-to-one constraint.

This is only valid when each input JSON represents a different complete player tracklet and no
player occurs in more than one input. It must not be used on fragmented tracker IDs or edited
video shots, where the same player legitimately appears in several tracks.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from soccer_gif_reid.common import atomic_json


def linear_assignment(cost):
    """Minimum-cost rectangular assignment for rows <= columns (Hungarian algorithm)."""
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or not cost.shape[0] or cost.shape[0] > cost.shape[1]:
        raise ValueError("Assignment needs a nonempty matrix with tracks <= identities")
    if not np.isfinite(cost).all():
        raise ValueError("Assignment scores must be finite")
    rows, columns = cost.shape
    u = np.zeros(rows + 1)
    v = np.zeros(columns + 1)
    matched_row = np.zeros(columns + 1, dtype=int)
    previous = np.zeros(columns + 1, dtype=int)
    for row in range(1, rows + 1):
        matched_row[0] = row
        column = 0
        minimum = np.full(columns + 1, np.inf)
        used = np.zeros(columns + 1, dtype=bool)
        while True:
            used[column] = True
            active_row = matched_row[column]
            delta = np.inf
            next_column = 0
            for candidate in range(1, columns + 1):
                if used[candidate]:
                    continue
                reduced = cost[active_row - 1, candidate - 1] - u[active_row] - v[candidate]
                if reduced < minimum[candidate]:
                    minimum[candidate] = reduced
                    previous[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            for candidate in range(columns + 1):
                if used[candidate]:
                    u[matched_row[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if matched_row[column] == 0:
                break
        while True:
            prior = previous[column]
            matched_row[column] = matched_row[prior]
            column = prior
            if column == 0:
                break
    assignment = np.full(rows, -1, dtype=int)
    for column in range(1, columns + 1):
        if matched_row[column]:
            assignment[matched_row[column] - 1] = column - 1
    return assignment


def csls_scores(scores, neighbors=2):
    """Reduce roster-identity hubs using cross-domain local scaling."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not scores.shape[0] or not scores.shape[1]:
        raise ValueError("CSLS needs a nonempty tracklet-by-identity score matrix")
    if neighbors < 1:
        raise ValueError("CSLS neighbors must be positive")
    row_k = min(neighbors, scores.shape[1])
    column_k = min(neighbors, scores.shape[0])
    row_neighborhood = np.sort(scores, axis=1)[:, -row_k:].mean(axis=1, keepdims=True)
    column_neighborhood = np.sort(scores, axis=0)[-column_k:].mean(axis=0, keepdims=True)
    return 2 * scores - row_neighborhood - column_neighborhood


def inverted_softmax_scores(scores, inverse_temperature=20):
    """Penalize identities that score highly for many tracklets.

    This is the column-wise log of an inverted softmax.  The log-space form is
    numerically stable and preserves each row's ranking after the hub penalty.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not scores.shape[0] or not scores.shape[1]:
        raise ValueError("Inverted softmax needs a nonempty tracklet-by-identity score matrix")
    if inverse_temperature <= 0:
        raise ValueError("Inverted-softmax inverse temperature must be positive")
    scaled = inverse_temperature * scores
    maximum = scaled.max(axis=0, keepdims=True)
    log_partition = maximum + np.log(np.exp(scaled - maximum).sum(axis=0, keepdims=True))
    return scaled - log_partition


def sinkhorn_scores(scores, inverse_temperature=40, iterations=20):
    """Alternately remove tracklet and identity popularity in log space."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not scores.shape[0] or not scores.shape[1]:
        raise ValueError("Sinkhorn needs a nonempty tracklet-by-identity score matrix")
    if not np.isfinite(scores).all():
        raise ValueError("Sinkhorn scores must be finite")
    if inverse_temperature <= 0:
        raise ValueError("Sinkhorn inverse temperature must be positive")
    if iterations < 1:
        raise ValueError("Sinkhorn iterations must be positive")
    normalized = inverse_temperature * scores
    for _ in range(iterations):
        row_maximum = normalized.max(axis=1, keepdims=True)
        normalized -= row_maximum + np.log(
            np.exp(normalized - row_maximum).sum(axis=1, keepdims=True))
        column_maximum = normalized.max(axis=0, keepdims=True)
        normalized -= column_maximum + np.log(
            np.exp(normalized - column_maximum).sum(axis=0, keepdims=True))
    return normalized


def normalize_scores(scores, method):
    if method == "none":
        return np.asarray(scores, dtype=np.float64)
    if method == "csls2":
        return csls_scores(scores, 2)
    if method == "inverted20":
        return inverted_softmax_scores(scores, 20)
    if method == "sinkhorn40x10":
        return sinkhorn_scores(scores, 40, 10)
    if method == "sinkhorn40x20":
        return sinkhorn_scores(scores, 40, 20)
    raise ValueError(f"Unsupported score normalization: {method}")


def resolve_score_normalization(requested, tracklets, roster_identities, scoring_config):
    """Route only validated, sufficiently complete score batches to Sinkhorn."""
    if requested != "auto":
        return requested, "explicitly requested"
    coverage = tracklets / roster_identities
    score_pool_temperature = (scoring_config or {}).get("score_pool_temperature")
    if coverage >= 0.75 and score_pool_temperature == 10:
        return "sinkhorn40x20", "identity score pooling with at least 75% roster coverage"
    return "csls2", "sparse-batch-safe fallback"


def resolve_number_constraints(evidence_rows, identity_numbers,
                               capacity_aware_single_votes=False):
    """Keep repeated confirmations, then fit single votes into roster-number capacity."""
    confirmed = [evidence.get("confirmed_number") for evidence in evidence_rows]
    if not capacity_aware_single_votes:
        return confirmed, [False] * len(confirmed)
    if identity_numbers is None:
        if any(number is not None for number in confirmed):
            raise ValueError("Confirmed jersey numbers require roster numbers in every ranking")
        return confirmed, [False] * len(confirmed)
    capacity = Counter(identity_numbers.values())
    resolved = [None] * len(confirmed)
    occupied = Counter()
    candidates = defaultdict(list)
    for index, (number, evidence) in enumerate(zip(confirmed, evidence_rows)):
        if number is None:
            continue
        if evidence.get("used_single_vote"):
            candidate = evidence.get("single_vote_candidate") or {}
            candidates[number].append((
                index, float(candidate.get("score", 0)),
                float(candidate.get("uncertainty", 1))))
        else:
            resolved[index] = number
            occupied[number] += 1
    if any(number not in capacity or count > capacity[number]
           for number, count in occupied.items()):
        raise ValueError("Repeated jersey-number confirmations conflict with the complete roster")
    accepted_single_votes = [False] * len(confirmed)
    for number, rows in candidates.items():
        slots = max(0, capacity[number] - occupied[number])
        rows.sort(key=lambda row: (row[1], -row[2]), reverse=True)
        for index, _, _ in rows[:slots]:
            resolved[index] = number
            accepted_single_votes[index] = True
    return resolved, accepted_single_votes


def soft_team_color_adjustment(descriptors, confirmed_numbers, identity_numbers,
                               identity_teams):
    """Score roster teams from JNR-seeded tracklet colors without hard filtering.

    Only a number belonging to one team in the supplied roster may seed that team's color.
    Missing or ambiguous evidence contributes zero, so this remains a weak tie-breaker.
    """
    if identity_numbers is None or identity_teams is None:
        raise ValueError("Soft team color needs roster numbers and roster teams")
    if len(descriptors) != len(confirmed_numbers):
        raise ValueError("Need one team-color descriptor per tracklet")
    number_teams = defaultdict(set)
    for identity, number in identity_numbers.items():
        number_teams[number].add(identity_teams[identity])
    seeds = defaultdict(list)
    valid_descriptors = []
    descriptor_dimension = None
    for descriptor in descriptors:
        if descriptor is None:
            valid_descriptors.append(None)
            continue
        value = np.asarray(descriptor, dtype=np.float64)
        if value.ndim != 1 or not len(value) or not np.isfinite(value).all():
            raise ValueError("Team-color descriptors must be finite nonempty vectors")
        if descriptor_dimension is None:
            descriptor_dimension = len(value)
        elif len(value) != descriptor_dimension:
            raise ValueError("Team-color descriptors must share one dimension")
        norm = np.linalg.norm(value)
        if norm <= 0:
            raise ValueError("Team-color descriptors must have positive norm")
        valid_descriptors.append(value / norm)
    for number, descriptor in zip(confirmed_numbers, valid_descriptors):
        if (number is not None and descriptor is not None and
                len(number_teams.get(number, ())) == 1):
            seeds[next(iter(number_teams[number]))].append(descriptor)
    prototypes = {}
    for team, values in seeds.items():
        mean = np.mean(values, axis=0)
        prototypes[team] = mean / max(float(np.linalg.norm(mean)), 1e-8)
    identities = sorted(identity_numbers)
    adjustment = np.zeros((len(descriptors), len(identities)), dtype=np.float64)
    if len(prototypes) >= 2:
        for row, descriptor in enumerate(valid_descriptors):
            if descriptor is None:
                continue
            for column, identity in enumerate(identities):
                prototype = prototypes.get(identity_teams[identity])
                if prototype is not None:
                    adjustment[row, column] = descriptor @ prototype
    return adjustment, {
        "seeded_teams": len(prototypes),
        "seeded_tracklets": sum(len(values) for values in seeds.values()),
        "described_tracklets": sum(value is not None for value in valid_descriptors),
    }


def self_seeded_team_color_adjustment(descriptors, normalized_scores, identities,
                                      identity_teams, minimum_similarity=0.):
    """Learn match-kit colors from the batch ranker's own top-1 team predictions.

    Most complete-tracklet assignments are already correct. Averaging every described
    tracklet by its initial predicted team makes the two kit prototypes robust to a small
    number of cross-team errors, then supplies a soft cue for the ambiguous rows.
    """
    if identity_teams is None:
        raise ValueError("Self-seeded team color needs roster teams")
    if (not np.isfinite(minimum_similarity) or
            not 0 <= minimum_similarity <= 1):
        raise ValueError("Team-color minimum similarity must be in [0, 1]")
    scores = np.asarray(normalized_scores, dtype=np.float64)
    if scores.shape != (len(descriptors), len(identities)) or not np.isfinite(scores).all():
        raise ValueError("Self-seeded team color needs one finite score per tracklet and identity")
    valid_descriptors = []
    descriptor_dimension = None
    for descriptor in descriptors:
        if descriptor is None:
            valid_descriptors.append(None)
            continue
        value = np.asarray(descriptor, dtype=np.float64)
        if value.ndim != 1 or not len(value) or not np.isfinite(value).all():
            raise ValueError("Team-color descriptors must be finite nonempty vectors")
        if descriptor_dimension is None:
            descriptor_dimension = len(value)
        elif len(value) != descriptor_dimension:
            raise ValueError("Team-color descriptors must share one dimension")
        norm = np.linalg.norm(value)
        if norm <= 0:
            raise ValueError("Team-color descriptors must have positive norm")
        valid_descriptors.append(value / norm)
    seeds = defaultdict(list)
    for descriptor, column in zip(valid_descriptors, scores.argmax(axis=1)):
        if descriptor is not None:
            seeds[identity_teams[identities[int(column)]]].append(descriptor)
    prototypes = {}
    for team, values in seeds.items():
        mean = np.mean(values, axis=0)
        prototypes[team] = mean / max(float(np.linalg.norm(mean)), 1e-8)
    adjustment = np.zeros_like(scores)
    gated_tracklets = 0
    if len(prototypes) >= 2:
        for row, descriptor in enumerate(valid_descriptors):
            if descriptor is None:
                continue
            if max(float(descriptor @ prototype)
                   for prototype in prototypes.values()) < minimum_similarity:
                gated_tracklets += 1
                continue
            for column, identity in enumerate(identities):
                prototype = prototypes.get(identity_teams[identity])
                if prototype is not None:
                    adjustment[row, column] = descriptor @ prototype
    return adjustment, {
        "seeded_teams": len(prototypes),
        "seeded_tracklets": sum(len(values) for values in seeds.values()),
        "described_tracklets": sum(value is not None for value in valid_descriptors),
        **({"gated_tracklets": gated_tracklets} if minimum_similarity else {}),
    }


def refine_self_seeded_team_colors(descriptors, scores, identities, identity_teams,
                                   weight, normalization="sinkhorn40x20",
                                   max_iterations=1, minimum_similarity=0.):
    """Repeat self-seeding until top-1 team labels stabilize.

    Each round starts from the original appearance/number score matrix.  Only the
    kit-color prototypes are refreshed, so color evidence cannot accumulate merely
    because more refinement rounds were requested.
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("Self-seeded team-color iterations must be a positive integer")
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Self-seeded team-color weight must be nonnegative")
    if (not np.isfinite(minimum_similarity) or
            not 0 <= minimum_similarity <= 1):
        raise ValueError("Team-color minimum similarity must be in [0, 1]")
    base = np.asarray(scores, dtype=np.float64)
    normalized = normalize_scores(base, normalization)
    adjusted = base.copy()
    seen = set()
    diagnostic = {
        "seeded_teams": 0, "seeded_tracklets": 0,
        "described_tracklets": 0,
    }
    converged = False
    cycle_detected = False
    iterations_run = 0
    for _ in range(max_iterations):
        labels = tuple(normalized.argmax(axis=1).tolist())
        if labels in seen:
            cycle_detected = True
            break
        seen.add(labels)
        adjustment, diagnostic = self_seeded_team_color_adjustment(
            descriptors, normalized, identities, identity_teams,
            minimum_similarity)
        adjusted = base + weight * adjustment
        refined = normalize_scores(adjusted, normalization)
        iterations_run += 1
        if tuple(refined.argmax(axis=1).tolist()) == labels:
            normalized = refined
            converged = True
            break
        normalized = refined
    return adjusted, {
        **diagnostic,
        "iterations_run": iterations_run,
        "max_iterations": max_iterations,
        "converged": converged,
        "cycle_detected": cycle_detected,
    }


def soft_number_adjustment(evidence_rows, identity_numbers):
    """Map uncertainty-weighted JNR probability evidence onto roster identities."""
    if identity_numbers is None:
        raise ValueError("Soft number evidence needs roster numbers")
    identities = sorted(identity_numbers)
    adjustment = np.zeros((len(evidence_rows), len(identities)), dtype=np.float64)
    described = 0
    for row, evidence in enumerate(evidence_rows):
        if "soft_number_evidence" not in evidence:
            raise ValueError("Soft number weight needs probability evidence in every ranking")
        values = evidence["soft_number_evidence"]
        if not isinstance(values, dict):
            raise ValueError("Soft number evidence must map jersey numbers to scores")
        described += 1
        for column, identity in enumerate(identities):
            key = str(identity_numbers[identity])
            if key not in values:
                raise ValueError(f"Soft number evidence is missing roster number {key}")
            value = float(values[key])
            if not np.isfinite(value):
                raise ValueError("Soft number evidence must be finite")
            adjustment[row, column] = value
    return adjustment, {"described_tracklets": described}


def load_score_matrix(paths):
    paths = [Path(path) for path in paths]
    if not paths:
        raise ValueError("Provide at least one ranking JSON")
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    fingerprints = {payload.get("scoring_fingerprint") for payload in payloads}
    if None in fingerprints:
        raise ValueError("Ranking JSON has no scoring fingerprint; regenerate it with infer.py")
    if len(fingerprints) != 1:
        raise ValueError("All rankings must use the same roster and scoring configuration")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError("Ranking filenames must have unique stems")
    identities = sorted(row["identity"] for row in payloads[0]["ranked_identities"])
    expected_count = payloads[0]["identities"]
    if len(identities) != expected_count:
        raise ValueError("Each ranking must include every roster identity; run infer with top-k >= identities")
    checkpoints = {payload["checkpoint"] for payload in payloads}
    if len(checkpoints) != 1:
        raise ValueError("All rankings must use the same checkpoint")
    scores = np.empty((len(paths), len(identities)), dtype=np.float64)
    factorized_scores = np.empty_like(scores)
    factorized_presence = []
    independent = []
    number_maps = []
    team_maps = []
    number_evidence = []
    team_descriptors = []
    team_descriptor_presence = []
    for index, payload in enumerate(payloads):
        ranked = payload["ranked_identities"]
        mapping = {row["identity"]: float(row["similarity"]) for row in ranked}
        if len(mapping) != expected_count or sorted(mapping) != identities:
            raise ValueError("All rankings must contain the same complete roster")
        scores[index] = [mapping[identity] for identity in identities]
        factorized = ({row["identity"]: float(row["factorized_assignment_similarity"])
                       for row in ranked}
                      if all("factorized_assignment_similarity" in row for row in ranked)
                      else None)
        if factorized is None and any(
                "factorized_assignment_similarity" in row for row in ranked):
            raise ValueError("Factorized assignment scores must cover every roster identity")
        factorized_presence.append(factorized is not None)
        if factorized is not None:
            factorized_scores[index] = [factorized[identity] for identity in identities]
        independent.append(max(mapping, key=mapping.get))
        numbers = ({row["identity"]: int(row["number"]) for row in ranked}
                   if all("number" in row for row in ranked) else None)
        number_maps.append(numbers)
        teams = ({row["identity"]: str(row["team"]) for row in ranked}
                 if all("team" in row for row in ranked) else None)
        team_maps.append(teams)
        evidence = payload.get("jersey_number_evidence") or {}
        number_evidence.append(evidence)
        team_descriptors.append(payload.get("team_color_descriptor"))
        team_descriptor_presence.append("team_color_descriptor" in payload)
    if any(numbers is None for numbers in number_maps) and not all(
            numbers is None for numbers in number_maps):
        raise ValueError("All rankings must either include or omit roster jersey numbers")
    if number_maps and any(numbers != number_maps[0] for numbers in number_maps[1:]):
        raise ValueError("All rankings must contain the same roster jersey numbers")
    identity_numbers = number_maps[0] if number_maps else None
    if any(teams is None for teams in team_maps) and not all(
            teams is None for teams in team_maps):
        raise ValueError("All rankings must either include or omit roster teams")
    if team_maps and any(teams != team_maps[0] for teams in team_maps[1:]):
        raise ValueError("All rankings must contain the same roster teams")
    identity_teams = team_maps[0] if team_maps else None
    if any(factorized_presence) and not all(factorized_presence):
        raise ValueError("All rankings must either include or omit factorized assignment scores")
    return {
        "paths": paths,
        "payloads": payloads,
        "identities": identities,
        "scores": scores,
        "factorized_scores": factorized_scores if all(factorized_presence) else None,
        "independent": independent,
        "identity_numbers": identity_numbers,
        "identity_teams": identity_teams,
        "number_evidence": number_evidence,
        "team_color_descriptors": team_descriptors,
        "team_color_descriptor_presence": team_descriptor_presence,
        "checkpoint": next(iter(checkpoints)),
        "scoring_fingerprint": next(iter(fingerprints)),
    }


def assign_complete_tracklets(paths, score_normalization="auto",
                              capacity_aware_single_votes=False,
                              team_color_weight=0., soft_number_weight=0.,
                              factorized_scores=False,
                              self_seeded_team_color_weight=0.,
                              self_seeded_team_color_iterations=1,
                              self_seeded_team_color_min_similarity=0.):
    if not np.isfinite(team_color_weight) or team_color_weight < 0:
        raise ValueError("Team-color weight must be nonnegative")
    if not np.isfinite(soft_number_weight) or soft_number_weight < 0:
        raise ValueError("Soft-number weight must be nonnegative")
    if (not np.isfinite(self_seeded_team_color_weight) or
            self_seeded_team_color_weight < 0):
        raise ValueError("Self-seeded team-color weight must be nonnegative")
    if (isinstance(self_seeded_team_color_iterations, bool) or
            not isinstance(self_seeded_team_color_iterations, int) or
            self_seeded_team_color_iterations < 1):
        raise ValueError("Self-seeded team-color iterations must be a positive integer")
    if (not np.isfinite(self_seeded_team_color_min_similarity) or
            not 0 <= self_seeded_team_color_min_similarity <= 1):
        raise ValueError("Team-color minimum similarity must be in [0, 1]")
    loaded = load_score_matrix(paths)
    paths = loaded["paths"]
    payloads = loaded["payloads"]
    identities = loaded["identities"]
    ranking_scores = loaded["scores"]
    if factorized_scores and loaded["factorized_scores"] is None:
        raise ValueError("Factorized assignment scores are missing; regenerate rankings with infer.py")
    scores = loaded["factorized_scores"] if factorized_scores else ranking_scores
    independent = loaded["independent"]
    identity_numbers = loaded["identity_numbers"]
    identity_teams = loaded["identity_teams"]
    number_evidence = loaded["number_evidence"]
    team_color_descriptors = loaded["team_color_descriptors"]
    if len(paths) > len(identities):
        raise ValueError("There are more tracklets than identities; the one-track-per-player assumption is false")
    confirmed_numbers, capacity_accepted = resolve_number_constraints(
        number_evidence, identity_numbers, capacity_aware_single_votes)
    resolved_normalization, normalization_reason = resolve_score_normalization(
        score_normalization, len(paths), len(identities), payloads[0].get("scoring_config"))
    if self_seeded_team_color_weight:
        if not factorized_scores:
            raise ValueError("Self-seeded team color requires factorized assignment scores")
        if resolved_normalization != "sinkhorn40x20":
            raise ValueError("Self-seeded team color requires sinkhorn40x20 normalization")
        if team_color_weight or soft_number_weight or any(number_evidence):
            raise ValueError("Self-seeded team color is only validated without external JNR cues")
        if not all(loaded["team_color_descriptor_presence"]):
            raise ValueError("Self-seeded team color needs a descriptor field in every ranking")
    team_color_diagnostic = {
        "seeded_teams": 0, "seeded_tracklets": 0,
        "described_tracklets": 0,
    }
    adjusted_scores = scores
    soft_number_diagnostic = {"described_tracklets": 0}
    self_seeded_team_color_diagnostic = {
        "seeded_teams": 0, "seeded_tracklets": 0,
        "described_tracklets": 0,
    }
    if self_seeded_team_color_weight:
        adjusted_scores, iterative_diagnostic = refine_self_seeded_team_colors(
            team_color_descriptors, scores, identities, identity_teams,
            self_seeded_team_color_weight, resolved_normalization,
            self_seeded_team_color_iterations,
            self_seeded_team_color_min_similarity)
        diagnostic_keys = (
            "seeded_teams", "seeded_tracklets", "described_tracklets")
        if self_seeded_team_color_min_similarity:
            diagnostic_keys += ("gated_tracklets",)
        self_seeded_team_color_diagnostic = (
            {key: iterative_diagnostic[key] for key in diagnostic_keys}
            if self_seeded_team_color_iterations == 1 else iterative_diagnostic)
    if soft_number_weight:
        adjustment, soft_number_diagnostic = soft_number_adjustment(
            number_evidence, identity_numbers)
        adjusted_scores = adjusted_scores + soft_number_weight * adjustment
    if team_color_weight:
        if not all(loaded["team_color_descriptor_presence"]):
            raise ValueError("Soft team color needs a descriptor field in every ranking")
        adjustment, team_color_diagnostic = soft_team_color_adjustment(
            team_color_descriptors, confirmed_numbers, identity_numbers, identity_teams)
        adjusted_scores = adjusted_scores + team_color_weight * adjustment
    normalized = normalize_scores(adjusted_scores, resolved_normalization)
    constrained = normalized.copy()
    applied_constraints = [number is not None for number in confirmed_numbers]
    if any(applied_constraints):
        if identity_numbers is None:
            raise ValueError("Confirmed jersey numbers require roster numbers in every ranking")
        roster_number_counts = {number: list(identity_numbers.values()).count(number)
                                for number in set(identity_numbers.values())}
        confirmed_counts = {number: confirmed_numbers.count(number)
                            for number in set(confirmed_numbers) if number is not None}
        if any(number not in roster_number_counts or count > roster_number_counts[number]
               for number, count in confirmed_counts.items()):
            raise ValueError("Confirmed jersey numbers conflict with the complete roster")
        identity_number_array = np.asarray([identity_numbers[identity] for identity in identities])
        for index, number in enumerate(confirmed_numbers):
            if number is not None:
                constrained[index, identity_number_array != number] = -1e9
    before_constraints = normalized.argmax(axis=1)
    after_constraints = constrained.argmax(axis=1)
    normalized_independent = [identities[index] for index in after_constraints]
    assignment = linear_assignment(-constrained)
    assigned = []
    for index, column in enumerate(assignment):
        identity = identities[column]
        assigned.append({
            "tracklet": paths[index].stem,
            "source": str(paths[index].resolve()),
            "identity": identity,
            "similarity": float(scores[index, column]),
            **({"independent_ranking_similarity": float(ranking_scores[index, column])}
               if factorized_scores else {}),
            **({"cue_adjusted_similarity": float(adjusted_scores[index, column])}
               if team_color_weight or soft_number_weight or self_seeded_team_color_weight else {}),
            "normalized_score": float(normalized[index, column]),
            "confirmed_number": confirmed_numbers[index],
            "single_vote_accepted_by_capacity": capacity_accepted[index],
            "number_constraint_applied": applied_constraints[index],
            "number_constraint_satisfied": (confirmed_numbers[index] is None or
                                             identity_numbers[identity] == confirmed_numbers[index]),
            "changed_by_number_constraint": bool(
                after_constraints[index] != before_constraints[index]),
            "independent_identity": independent[index],
            "pre_constraint_normalized_identity": identities[before_constraints[index]],
            "normalized_independent_identity": normalized_independent[index],
            "changed_by_normalization": identities[before_constraints[index]] != independent[index],
            "changed_by_assignment": identity != normalized_independent[index],
        })
    return {
        "assumption": "Each input is one complete player tracklet; each roster identity appears at most once.",
        "warning": "Do not use this on fragmented tracker IDs, edited shots, or repeated appearances.",
        "checkpoint": loaded["checkpoint"],
        "scoring_fingerprint": loaded["scoring_fingerprint"],
        "scoring_config": payloads[0].get("scoring_config"),
        "score_normalization_requested": score_normalization,
        "score_normalization": resolved_normalization,
        "score_normalization_reason": normalization_reason,
        "tracklets": len(paths),
        "roster_identities": len(identities),
        "tracklet_coverage": len(paths) / len(identities),
        "number_constraints_applied": sum(applied_constraints),
        "capacity_aware_single_votes": capacity_aware_single_votes,
        "factorized_assignment_scores": factorized_scores,
        "capacity_accepted_single_votes": sum(capacity_accepted),
        **({"team_color_weight": team_color_weight,
            "team_color": team_color_diagnostic} if team_color_weight else {}),
        **({"soft_number_weight": soft_number_weight,
            "soft_number": soft_number_diagnostic} if soft_number_weight else {}),
        **({"self_seeded_team_color_weight": self_seeded_team_color_weight,
            **({"self_seeded_team_color_iterations": self_seeded_team_color_iterations}
               if self_seeded_team_color_iterations > 1 else {}),
            **({"self_seeded_team_color_min_similarity":
                self_seeded_team_color_min_similarity}
               if self_seeded_team_color_min_similarity else {}),
            "self_seeded_team_color": self_seeded_team_color_diagnostic}
           if self_seeded_team_color_weight else {}),
        "assignments": assigned,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--complete-tracklets", action="store_true",
                        help="Confirm one complete, non-fragmented tracklet per player")
    parser.add_argument("--score-normalization",
                        choices=("auto", "csls2", "inverted20", "sinkhorn40x10",
                                 "sinkhorn40x20", "none"),
                        default="auto", help=(
                            "Auto uses Sinkhorn only for validated identity-pooled batches with at "
                            "least 75%% roster coverage, otherwise CSLS k=2"))
    parser.add_argument("--capacity-aware-single-votes", action="store_true",
                        help="Fit ultra-confident single JNR reads into remaining roster-number slots")
    parser.add_argument("--team-color-weight", type=float, default=0.,
                        help="Soft JNR-seeded team-color tie-breaker; validation setting is 0.05")
    parser.add_argument("--soft-number-weight", type=float, default=0.,
                        help="Use uncertainty-weighted JNR probabilities; validation setting is 0.05")
    parser.add_argument("--factorized-assignment-scores", action="store_true",
                        help="Use separately pooled photo/number scores for joint assignment")
    parser.add_argument("--self-seeded-team-color-weight", type=float, default=0.,
                        help="Learn soft kit-color cues from batch top-1 teams; validation setting is 0.1")
    parser.add_argument("--self-seeded-team-color-iterations", type=int, default=1,
                        help="Refresh self-seeded kit prototypes until stable; validated maximum is 5")
    parser.add_argument("--self-seeded-team-color-min-similarity", type=float, default=0.,
                        help="Ignore kit-color evidence below this prototype similarity; validated setting is 0.6")
    args = parser.parse_args()
    if not args.complete_tracklets:
        parser.error("Pass --complete-tracklets only after verifying the one-track-per-player assumption")
    paths = sorted(args.rankings_dir.glob("*.json"))
    atomic_json(args.output, assign_complete_tracklets(
        paths, args.score_normalization, args.capacity_aware_single_votes,
        args.team_color_weight, args.soft_number_weight,
        args.factorized_assignment_scores, args.self_seeded_team_color_weight,
        args.self_seeded_team_color_iterations,
        args.self_seeded_team_color_min_similarity))


if __name__ == "__main__":
    main()
