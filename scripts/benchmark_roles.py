#!/usr/bin/env python3
"""Compare role attribution methods on cached diarization and transcription."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from pyannote.database.util import load_rttm

from speech_service.diarization.interview_pipeline import annotation_segments, role_mapping
from speech_service.metrics.benchmark import load_manifest, load_reference, pooled
from speech_service.metrics.der import score_der, score_roles
from speech_service.roles.semantic_role_model import BartDialogueClassifier, assign_semantic_roles
from speech_service.roles.weighted_role_model import DEFAULT_SHORT_TURN_THRESHOLD_SEC, DEFAULT_TURN_MERGE_GAP_SEC


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--weights-json", type=Path, required=True)
    parser.add_argument("--short-turn-threshold", type=float, default=DEFAULT_SHORT_TURN_THRESHOLD_SEC)
    parser.add_argument("--turn-merge-gap", type=float, default=DEFAULT_TURN_MERGE_GAP_SEC)
    parser.add_argument("--semantic-weight", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sessions = load_manifest(args.manifest)
    entries = json.loads(args.manifest.read_text())["sessions"]
    weights = json.loads(args.weights_json.read_text())
    base = args.manifest.parent
    hypothesis_names = set(entries[0]["hypotheses"])
    if not hypothesis_names or any(set(entry["hypotheses"]) != hypothesis_names for entry in entries):
        parser.error("every session needs the same named cached hypotheses")

    classifier = BartDialogueClassifier()
    rows = {}
    for session, entry in zip(sessions, entries):
        reference, uem = load_reference(session)
        transcript = json.loads((base / entry["transcript_json"]).read_text())
        for name, path in entry["hypotheses"].items():
            annotations = load_rttm(base / path)
            hypothesis = next(iter(annotations.values())) if len(annotations) == 1 else annotations[session.id]
            segments = annotation_segments(hypothesis)
            der = score_der(reference, hypothesis, uem)
            for method in ("heuristic", "structural", "semantic"):
                start = perf_counter()
                analysis = None
                if method == "semantic" and len(hypothesis.labels()) >= 2:
                    analysis = assign_semantic_roles(
                        segments, transcript, weights, args.semantic_weight, classifier,
                        args.short_turn_threshold, args.turn_merge_gap,
                        recording_context=session.recording_context,
                    )
                    roles = analysis["roles"]
                else:
                    roles = role_mapping(
                        segments, None if method == "heuristic" else weights,
                        args.short_turn_threshold, args.turn_merge_gap,
                        first_speaker=entry.get("first_supported_speakers", {}).get(name),
                        recording_context=session.recording_context,
                    )
                elapsed_ms = (perf_counter() - start) * 1000
                score = score_roles(reference, hypothesis, session.reference_roles, roles, uem)
                rows.setdefault(f"{name}+{method}", []).append({
                    "session": session.id, **der, **score, "roles": roles,
                    "recording_context": session.recording_context,
                    "role_assignment_elapsed_ms": elapsed_ms,
                    "semantic_analysis": analysis,
                })
                print(session.id, name, method, "correct:", score["role_mapping_correct"], flush=True)

    report = {
        "role_weights": weights,
        "short_turn_threshold_sec": args.short_turn_threshold,
        "turn_merge_gap_sec": args.turn_merge_gap,
        "semantic_weight": args.semantic_weight,
        "summary": {name: pooled(values) for name, values in rows.items()},
        "sessions": rows,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
