from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Mapping, Sequence

import numpy as np

from speech_service.diarization.interview_pipeline import annotation_segments, TransverseInterviewPipeline
from speech_service.metrics.benchmark import Session, load_reference
from speech_service.metrics.der import score_roles
from speech_service.roles.weighted_role_model import (
    DEFAULT_SHORT_TURN_THRESHOLD_SEC, DEFAULT_TURN_MERGE_GAP_SEC,
    FEATURE_DIRECTIONS, compute_role_features, role_feature_differences,
    validate_recording_context,
)


@dataclass(frozen=True)
class RoleCalibrationExample:
    differences: tuple[float, ...]
    first_label_is_interviewer: bool
    first_label_wins_tie: bool


def calibration_example(reference: Any, hypothesis: Any, reference_roles: Mapping[str, str],
                        uem: Any = None,
                        short_turn_threshold_sec: float = DEFAULT_SHORT_TURN_THRESHOLD_SEC,
                        turn_merge_gap_sec: float = DEFAULT_TURN_MERGE_GAP_SEC,
                        *, recording_context: str = "full") -> RoleCalibrationExample | None:
    validate_recording_context(recording_context)
    segments = annotation_segments(hypothesis)
    if len({s.speaker for s in segments}) != 2:
        return None
    features = compute_role_features(segments, short_turn_threshold_sec, turn_merge_gap_sec)
    c1, c2 = sorted(features)
    forward = score_roles(reference, hypothesis, reference_roles,
                          {c1: "interviewer", c2: "candidate"}, uem)["role_mapping_correct"]
    backward = score_roles(reference, hypothesis, reference_roles,
                           {c2: "interviewer", c1: "candidate"}, uem)["role_mapping_correct"]
    if not (forward or backward):
        return None
    delta = role_feature_differences(features[c1], features[c2])
    if recording_context == "excerpt":
        delta["first_turn_position"] = 0.0
    return RoleCalibrationExample(tuple(delta[key] for key in FEATURE_DIRECTIONS), forward,
                                  recording_context == "excerpt" or
                                  features[c1].first_turn_position <= features[c2].first_turn_position)


def select_role_weights(examples: Sequence[RoleCalibrationExample],
                        weight_values: Sequence[float] = (0.0, 1.0, 2.0, 3.0)) -> dict[str, float]:
    """Grid-search weights on labeled role-attribution examples."""
    if not examples:
        raise ValueError("development data has no evaluable two-speaker sessions")
    if not weight_values or any(not np.isfinite(w) or w < 0 for w in weight_values) or not any(weight_values):
        raise ValueError("weight grid must be finite and nonnegative, with at least one positive value")
    candidates = np.asarray([w for w in product(weight_values, repeat=len(FEATURE_DIRECTIONS)) if any(w)])
    differences = [example.differences for example in examples]
    expected = [example.first_label_is_interviewer for example in examples]
    ties = [example.first_label_wins_tie for example in examples]
    scores = np.asarray(differences) @ candidates.T
    predicts_c1 = np.where(abs(scores) <= 1e-12, np.asarray(ties)[:, None], scores > 0)
    correct = (predicts_c1 == np.asarray(expected)[:, None]).sum(axis=0)
    # Resolve equal scores deterministically by preferring a smaller total weight.
    best = np.flatnonzero(correct == correct.max())
    chosen = candidates[best[np.argmin(candidates[best].sum(axis=1))]]
    return dict(zip(FEATURE_DIRECTIONS, map(float, chosen)))


def tune_weights(sessions: Sequence[Session], pipeline: TransverseInterviewPipeline,
                 short_turn_threshold_sec: float = DEFAULT_SHORT_TURN_THRESHOLD_SEC,
                 turn_merge_gap_sec: float = DEFAULT_TURN_MERGE_GAP_SEC) -> dict[str, float]:
    """Grid-search nonnegative weights on labeled development sessions only."""
    examples = []
    for session in sessions:
        ref, uem = load_reference(session)
        hypothesis = pipeline.compare(str(session.audio)).transverse
        example = calibration_example(ref, hypothesis, session.reference_roles, uem,
                                      short_turn_threshold_sec, turn_merge_gap_sec,
                                      recording_context=session.recording_context)
        if example is not None:
            examples.append(example)
    return select_role_weights(examples)
