#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from speech_service.models import ClusteredSegment
from speech_service.roles.first_speaker import assign_first_speaker_roles
from speech_service.roles.panel_role_model import assign_panel_roles
from speech_service.roles.weighted_role_model import (
    DEFAULT_SHORT_TURN_THRESHOLD_SEC, DEFAULT_TURN_MERGE_GAP_SEC, assign_weighted_roles,
    FEATURE_DIRECTIONS, RECORDING_CONTEXTS, effective_role_weights, validate_recording_context,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("segments_json", type=Path)
    parser.add_argument("--weights-json", type=Path)
    parser.add_argument("--recording-context", choices=RECORDING_CONTEXTS,
                        help="override the input JSON recording_context (defaults to full)")
    parser.add_argument("--short-turn-threshold", type=float, default=DEFAULT_SHORT_TURN_THRESHOLD_SEC)
    parser.add_argument("--turn-merge-gap", type=float, default=DEFAULT_TURN_MERGE_GAP_SEC)
    parser.add_argument("--transcript-json", type=Path, help="Whisper output with word timestamps for BART role scoring")
    parser.add_argument("--semantic-weight", type=float, default=1.0)
    args = parser.parse_args()

    payload = json.loads(args.segments_json.read_text())
    recording_context = validate_recording_context(
        args.recording_context or payload.get("recording_context", "full")
    )
    segments = [ClusteredSegment(**item) for item in payload["segments"]]
    if args.transcript_json:
        from speech_service.roles.semantic_role_model import assign_semantic_roles

        transcript = json.loads(args.transcript_json.read_text())
        weights = json.loads(args.weights_json.read_text()) if args.weights_json else None
        print(json.dumps(assign_semantic_roles(
            segments, transcript, weights, args.semantic_weight,
            short_turn_threshold_sec=args.short_turn_threshold,
            turn_merge_gap_sec=args.turn_merge_gap,
            recording_context=recording_context,
        ), indent=2))
        return
    if len({segment.speaker for segment in segments}) > 2:
        weights = json.loads(args.weights_json.read_text()) if args.weights_json else None
        roles, candidate_scores, features = assign_panel_roles(
            segments, weights, args.short_turn_threshold, args.turn_merge_gap,
            recording_context=recording_context,
        )
        print(json.dumps({
            "roles": roles,
            "candidate_scores": candidate_scores,
            "recording_context": recording_context,
            "effective_role_weights": effective_role_weights(
                weights if weights is not None else dict.fromkeys(FEATURE_DIRECTIONS, 1.0), recording_context),
            "short_turn_threshold_sec": args.short_turn_threshold,
            "turn_merge_gap_sec": args.turn_merge_gap,
            "features": {key: value.as_dict() for key, value in features.items()},
        }, indent=2))
        return
    if args.weights_json is None:
        print(json.dumps(assign_first_speaker_roles(
            segments, first_speaker=payload.get("first_supported_speaker"),
        ), indent=2))
        return

    weights = json.loads(args.weights_json.read_text())
    roles, score, features = assign_weighted_roles(
        segments, weights, args.short_turn_threshold, args.turn_merge_gap, recording_context=recording_context)
    print(json.dumps({
        "roles": roles,
        "score": score,
        "recording_context": recording_context,
        "effective_role_weights": effective_role_weights(weights, recording_context),
        "short_turn_threshold_sec": args.short_turn_threshold,
        "turn_merge_gap_sec": args.turn_merge_gap,
        "features": {key: value.as_dict() for key, value in features.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
