"""Role attribution for interviews with one candidate and multiple interviewers."""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

from speech_service.models import ClusteredSegment
from speech_service.roles.weighted_role_model import (
    DEFAULT_SHORT_TURN_THRESHOLD_SEC,
    DEFAULT_TURN_MERGE_GAP_SEC,
    FEATURE_DIRECTIONS,
    RoleFeatures,
    compute_role_features,
    effective_role_weights,
    interviewer_score,
)


def rank_candidate_hypotheses(
    features: Mapping[str, RoleFeatures],
    pair_score: Callable[[str, str], float],
    *,
    recording_context: str = "full",
) -> tuple[dict[str, str], dict[str, float]]:
    """Choose one candidate by averaging the scores of all candidate/interviewer pairs."""
    if len(features) < 2:
        raise ValueError("candidate ranking requires at least two speakers")
    candidate_scores = {}
    for candidate in features:
        scores = [
            pair_score(other, candidate)
            for other in features if other != candidate
        ]
        candidate_scores[candidate] = sum(scores) / len(scores)

    best_score = max(candidate_scores.values())
    tied = [label for label, score in candidate_scores.items() if best_score - score <= 1e-12]
    candidate = (max(tied, key=lambda label: features[label].first_turn_position)
                 if recording_context == "full" else max(tied))
    roles = {label: "candidate" if label == candidate else "interviewer" for label in features}
    return roles, candidate_scores


def assign_panel_roles(
    segments: Sequence[ClusteredSegment],
    weights: Mapping[str, float] | None = None,
    short_turn_threshold_sec: float = DEFAULT_SHORT_TURN_THRESHOLD_SEC,
    turn_merge_gap_sec: float = DEFAULT_TURN_MERGE_GAP_SEC,
    *,
    recording_context: str = "full",
) -> tuple[dict[str, str], dict[str, float], dict[str, RoleFeatures]]:
    """Compare each possible candidate with all other speakers using the pairwise role score."""
    if weights is None:
        # Equal feature weights give the new panel mode an explicit, uncalibrated default.
        weights = {name: 1.0 for name in FEATURE_DIRECTIONS}
    weights = effective_role_weights(weights, recording_context)
    features = compute_role_features(segments, short_turn_threshold_sec, turn_merge_gap_sec)
    if len(features) < 3:
        raise ValueError("panel role attribution requires at least three speakers")
    roles, candidate_scores = rank_candidate_hypotheses(
        features, lambda other, candidate: interviewer_score(features[other], features[candidate], weights),
        recording_context=recording_context,
    )
    return roles, candidate_scores, features
