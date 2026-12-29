#!/usr/bin/env python3
"""Calibrate all six structural weights on cached development diarization."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from pyannote.core import Segment, Timeline
from pyannote.database.util import load_rttm

from speech_service.diarization.interview_pipeline import annotation_segments, role_mapping
from speech_service.metrics.benchmark import load_manifest, load_reference, pooled
from speech_service.metrics.der import score_der, score_roles
from speech_service.roles.tuning import RoleCalibrationExample, calibration_example, select_role_weights
from speech_service.roles.weighted_role_model import (
    DEFAULT_SHORT_TURN_THRESHOLD_SEC, DEFAULT_TURN_MERGE_GAP_SEC, FEATURE_DIRECTIONS,
    validate_role_weights,
)


POSITIVE_WEIGHT_GRID = (1.0, 2.0, 3.0)


def cached_hypothesis(manifest, session, entry, name):
    annotations = load_rttm(manifest.parent / entry["hypotheses"][name])
    return next(iter(annotations.values())) if len(annotations) == 1 else annotations[session.id]


def correct(example: RoleCalibrationExample, weights):
    score = sum(value * weights[key] for key, value in zip(FEATURE_DIRECTIONS, example.differences))
    prediction = example.first_label_wins_tie if abs(score) <= 1e-12 else score > 0
    return prediction == example.first_label_is_interviewer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development_manifest", type=Path)
    parser.add_argument("evaluation_manifest", type=Path)
    parser.add_argument("--baseline-weights", type=Path, required=True)
    parser.add_argument("--short-turn-threshold", type=float, default=DEFAULT_SHORT_TURN_THRESHOLD_SEC)
    parser.add_argument("--turn-merge-gap", type=float, default=DEFAULT_TURN_MERGE_GAP_SEC)
    parser.add_argument("--augment-guest-start", action="store_true",
                        help="also score each development recording from its first sustained guest turn")
    parser.add_argument("--weights-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    development = load_manifest(args.development_manifest)
    evaluation = load_manifest(args.evaluation_manifest)
    if {s.id for s in development} & {s.id for s in evaluation} or {s.audio for s in development} & {s.audio for s in evaluation}:
        parser.error("development and evaluation recordings must be disjoint")
    dev_entries = {entry["id"]: entry for entry in json.loads(args.development_manifest.read_text())["sessions"]}
    eval_entries = {entry["id"]: entry for entry in json.loads(args.evaluation_manifest.read_text())["sessions"]}
    baseline = validate_role_weights(json.loads(args.baseline_weights.read_text()))

    examples = defaultdict(list)
    for session in development:
        entry = dev_entries[session.id]
        reference, uem = load_reference(session)
        hypothesis = cached_hypothesis(args.development_manifest, session, entry, "transverse")
        group = entry.get("calibration_group", session.id)

        def add_example(kind, ref, hyp, extent, recording_context):
            example = calibration_example(ref, hyp, session.reference_roles, extent,
                                          args.short_turn_threshold, args.turn_merge_gap,
                                          recording_context=recording_context)
            if example is None:
                raise ValueError(f"{session.id}: no unambiguous two-speaker role mapping for {kind}")
            examples[group].append((session.id, kind, example))

        add_example(session.recording_context, reference, hypothesis, uem, session.recording_context)
        if args.augment_guest_start:
            guest = next(speaker for speaker, role in session.reference_roles.items() if role == "candidate")
            guest_turns = [turn for turn in annotation_segments(reference)
                           if turn.speaker == guest and not turn.overlap and turn.duration > 1.0]
            if guest_turns:
                start = guest_turns[0].start + 0.25
                end = session.duration_sec or reference.get_timeline().extent().end
                extent = Segment(start, end)
                ref_crop = reference.crop(extent)
                hyp_crop = hypothesis.crop(extent)
                if set(ref_crop.labels()) == set(reference.labels()) and len(hyp_crop.labels()) == 2:
                    add_example("guest_start", ref_crop, hyp_crop, Timeline([extent]), "excerpt")

    weights = select_role_weights([example for rows in examples.values() for _, _, example in rows],
                                  POSITIVE_WEIGHT_GRID)

    cv_weights = {}
    if len(examples) > 1:
        for omitted in examples:
            training = [example for group, rows in examples.items() if group != omitted
                        for _, _, example in rows]
            cv_weights[omitted] = select_role_weights(training, POSITIVE_WEIGHT_GRID)
    development_rows = [
        {"session": session_id, "group": group, "variant": kind, **asdict(example),
         "demo_correct": correct(example, baseline), "calibrated_correct": correct(example, weights),
         "out_of_group_correct": correct(example, cv_weights[group]) if group in cv_weights else None}
        for group, rows in examples.items() for session_id, kind, example in rows
    ]

    evaluation_rows = defaultdict(list)
    for session in evaluation:
        reference, uem = load_reference(session)
        entry = eval_entries[session.id]
        for name in ("pyannote", "transverse"):
            hypothesis = cached_hypothesis(args.evaluation_manifest, session, entry, name)
            segments = annotation_segments(hypothesis)
            der = score_der(reference, hypothesis, uem)
            for method, role_weights in (("heuristic", None), ("demo", baseline), ("calibrated", weights)):
                roles = role_mapping(segments, role_weights, args.short_turn_threshold, args.turn_merge_gap,
                                     first_speaker=entry.get("first_supported_speakers", {}).get(name),
                                     recording_context=session.recording_context)
                score = score_roles(reference, hypothesis, session.reference_roles, roles, uem)
                evaluation_rows[f"{name}+{method}"].append({
                    "session": session.id, **der, **score, "roles": roles,
                    "recording_context": session.recording_context,
                })

    output_weights = {
        "_description": "Calibrated on the supplied development diarization with all six weights positive.",
        "_short_turn_threshold_sec": args.short_turn_threshold,
        "_turn_merge_gap_sec": args.turn_merge_gap,
        "_development_sessions": [session.id for session in development],
        **weights,
    }
    args.weights_output.write_text(json.dumps(output_weights, indent=2) + "\n")
    report = {
        "weights": output_weights,
        "demo_weights": baseline,
        "weight_values": POSITIVE_WEIGHT_GRID,
        "feature_order": list(FEATURE_DIRECTIONS),
        "short_turn_threshold_sec": args.short_turn_threshold,
        "turn_merge_gap_sec": args.turn_merge_gap,
        "development_manifest": str(args.development_manifest),
        "evaluation_manifest": str(args.evaluation_manifest),
        "guest_start_augmentation": args.augment_guest_start,
        "development": development_rows,
        "cross_validation_weights": cv_weights,
        "evaluation": {"summary": {name: pooled(rows) for name, rows in evaluation_rows.items()},
                       "sessions": evaluation_rows},
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output_weights, indent=2))
    for name, summary in report["evaluation"]["summary"].items():
        print(name, f'CondRoleAcc={summary["conditional_role_accuracy"]:.2%}',
              f'correct={summary["role_mapping_correct_sessions"]}/{summary["files"]}')
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
