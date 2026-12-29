from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Mapping, Sequence

from speech_service.models import ClusteredSegment


DEFAULT_SHORT_TURN_THRESHOLD_SEC = 3.0
BENCHMARK_SHORT_TURN_THRESHOLD_SEC = 2.0
DEFAULT_TURN_MERGE_GAP_SEC = 0.25
FIRST_TURN_SCALE_SEC = 3.0
RECORDING_CONTEXTS = ("full", "excerpt")

FEATURE_DIRECTIONS = {
    "speech_share": -1.0,
    "turn_count": +1.0,
    "median_turn_duration": -1.0,
    "short_turn_ratio": +1.0,
    "mean_reaction_time": -1.0,
    "first_turn_position": -1.0,
}


@dataclass(frozen=True)
class RoleFeatures:
    speech_share: float
    turn_count: float
    median_turn_duration: float
    short_turn_ratio: float
    mean_reaction_time: float
    first_turn_position: float

    def as_dict(self) -> dict[str, float]:
        return self.__dict__.copy()


def _merge_adjacent_turns(
    segments: Sequence[ClusteredSegment], max_gap_sec: float = 0.0
) -> list[ClusteredSegment]:
    ordered = sorted((s for s in segments if s.duration > 0), key=lambda s: (s.speaker, s.start, s.end))
    merged: list[ClusteredSegment] = []
    for segment in ordered:
        if merged and merged[-1].speaker == segment.speaker:
            previous = merged[-1]
            gap = segment.start - previous.end
            if gap <= 1e-6 or (
                gap <= max_gap_sec
                and not any(other.speaker != segment.speaker
                            and other.start < segment.start and other.end > previous.end
                            for other in ordered)
            ):
                merged[-1] = ClusteredSegment(previous.start, max(previous.end, segment.end), previous.speaker)
                continue
        merged.append(segment)
    return sorted(merged, key=lambda s: (s.start, s.end, s.speaker))


def compute_role_features(
    segments: Sequence[ClusteredSegment], short_turn_threshold_sec: float = DEFAULT_SHORT_TURN_THRESHOLD_SEC,
    turn_merge_gap_sec: float = DEFAULT_TURN_MERGE_GAP_SEC,
) -> dict[str, RoleFeatures]:
    if not isfinite(short_turn_threshold_sec) or short_turn_threshold_sec < 0:
        raise ValueError("short turn threshold must be finite and non-negative")
    if not isfinite(turn_merge_gap_sec) or turn_merge_gap_sec < 0:
        raise ValueError("turn merge gap must be finite and non-negative")
    speech = _merge_adjacent_turns(segments)
    turns = _merge_adjacent_turns(speech, turn_merge_gap_sec)
    labels = sorted({s.speaker for s in turns})
    if len(labels) < 2:
        raise ValueError("role features require at least two speakers")

    # Turn spans may contain short pauses. Speech share uses actual active
    # intervals, so bridging a pause does not create extra speech.
    total_speech = sum(s.duration for s in speech)
    if total_speech <= 0:
        raise ValueError("session contains no positive-duration speech")

    features: dict[str, RoleFeatures] = {}
    for label in labels:
        own = [s for s in turns if s.speaker == label]
        durations = [s.duration for s in own]

        reaction_times: list[float] = []
        for index, turn in enumerate(turns):
            if turn.speaker != label or index == 0:
                continue
            previous = turns[index - 1]
            if previous.speaker != label:
                reaction_times.append(max(0.0, turn.start - previous.end))

        features[label] = RoleFeatures(
            speech_share=sum(s.duration for s in speech if s.speaker == label) / total_speech,
            turn_count=float(len(own)),
            median_turn_duration=float(median(durations)),
            short_turn_ratio=(
                sum(d < short_turn_threshold_sec for d in durations) / len(durations)
            ),
            mean_reaction_time=(
                sum(reaction_times) / len(reaction_times) if reaction_times else 0.0
            ),
            first_turn_position=min(s.start for s in own),
        )

    return features


def validate_role_weights(weights: Mapping[str, float]) -> dict[str, float]:
    missing = set(FEATURE_DIRECTIONS) - set(weights)
    if missing:
        raise ValueError(f"missing role weights: {sorted(missing)}")
    values = {name: float(weights[name]) for name in FEATURE_DIRECTIONS}
    if any(not isfinite(value) or value < 0 for value in values.values()):
        raise ValueError("role weights must be finite and non-negative")
    return values


def validate_recording_context(recording_context: str) -> str:
    if recording_context not in RECORDING_CONTEXTS:
        raise ValueError("recording_context must be 'full' or 'excerpt'")
    return recording_context


def effective_role_weights(
    weights: Mapping[str, float], recording_context: str = "full",
) -> dict[str, float]:
    """Ignore first entry when the beginning of the interview is unknown."""
    validate_recording_context(recording_context)
    values = validate_role_weights(weights)
    if recording_context == "excerpt":
        values["first_turn_position"] = 0.0
    return values


def normalized_difference(first: float, second: float) -> float:
    denominator = abs(first) + abs(second)
    return (first - second) / denominator if denominator else 0.0


def role_feature_differences(first: RoleFeatures, second: RoleFeatures) -> dict[str, float]:
    """Signed, bounded evidence for the first speaker being the interviewer."""
    a, b = first.as_dict(), second.as_dict()
    differences = {name: direction * normalized_difference(a[name], b[name])
                   for name, direction in FEATURE_DIRECTIONS.items()}
    delay = b["first_turn_position"] - a["first_turn_position"]
    differences["first_turn_position"] = delay / max(FIRST_TURN_SCALE_SEC, abs(delay))
    return differences


def interviewer_score(first: RoleFeatures, second: RoleFeatures, weights: Mapping[str, float]) -> float:
    """Positive scores favor assigning the first speaker the interviewer role."""
    return sum(weights[name] * delta for name, delta in role_feature_differences(first, second).items())


def assign_weighted_roles(
    segments: Sequence[ClusteredSegment],
    weights: Mapping[str, float],
    short_turn_threshold_sec: float = DEFAULT_SHORT_TURN_THRESHOLD_SEC,
    turn_merge_gap_sec: float = DEFAULT_TURN_MERGE_GAP_SEC,
    *,
    recording_context: str = "full",
) -> tuple[dict[str, str], float, dict[str, RoleFeatures]]:
    """Six-feature role scorer with caller-supplied weights.

    The caller supplies the feature weights.
    First-entry evidence is normalized by the relative delay, with a bounded scale.
    Positive total score means C1 is interviewer; negative means C2.
    """
    weights = effective_role_weights(weights, recording_context)
    features = compute_role_features(segments, short_turn_threshold_sec, turn_merge_gap_sec)
    if len(features) != 2:
        raise ValueError("advanced two-party role attribution expects exactly two speakers")
    c1, c2 = sorted(features)
    score = interviewer_score(features[c1], features[c2], weights)

    if abs(score) <= 1e-12:
        interviewer = (min((c1, c2), key=lambda c: features[c].first_turn_position)
                       if recording_context == "full" else c1)
    else:
        interviewer = c1 if score > 0 else c2
    candidate = c2 if interviewer == c1 else c1
    return {interviewer: "interviewer", candidate: "candidate"}, score, features
