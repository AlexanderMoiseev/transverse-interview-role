#!/usr/bin/env python3
"""Compare first-speaker and weighted structural roles on the same hypotheses."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

from pyannote.database.util import load_rttm

from speech_service.diarization.interview_pipeline import annotation_segments, role_mapping
from speech_service.metrics.benchmark import load_manifest, load_reference, paired_diagnostics, pooled
from speech_service.metrics.der import score_der, score_roles
from speech_service.roles.weighted_role_model import RECORDING_CONTEXTS, effective_role_weights

CONFIG = Path(__file__).resolve().parents[1] / "config"
METRICS = ("der", "false_alarm", "missed_detection", "speaker_confusion",
           "conditional_role_accuracy", "role_macro_f1")


def assignments(hypothesis, path, first, profiles, *, recording_context="full", allow_incomplete=False):
    """Only predictions enter role assignment. Never pass in reference roles."""
    segments = annotation_segments(hypothesis)
    simple = role_mapping(segments, first_speaker=first)
    if len(simple) != 2 and not (allow_incomplete and len(simple) < 2):
        raise ValueError(f"expected two estimated speakers in {path}, got {len(simple)}")
    yield "first", simple, "first_speaker"
    for name, profile in profiles.items():
        roles = role_mapping(segments, profile, profile["_short_turn_threshold_sec"],
                             profile["_turn_merge_gap_sec"], recording_context=recording_context)
        yield name, roles, "weighted_score"


def score_branch(session, ref, uem, hyp, path, metadata, profiles, *, allow_incomplete=False):
    der = score_der(ref, hyp, uem)
    expected_sec = der["reference_speech_sec"] - der["missed_detection_sec"] - der["speaker_confusion_sec"]
    for method, roles, decision in assignments(
        hyp, path, metadata.get("first_speaker"), profiles, recording_context=session.recording_context,
        allow_incomplete=allow_incomplete,
    ):
        score = score_roles(ref, hyp, session.reference_roles, roles, uem)
        if abs(score["role_eval_sec"] - expected_sec) > 1e-6:
            raise RuntimeError(f"invalid role denominator for {session.id}")
        yield method, {"session": session.id, **der, **score, "roles": roles,
                       "decision": decision,
                       "recording_context": session.recording_context,
                       "first_in_excerpt": session.reference_roles[annotation_segments(ref)[0].speaker],
                       "fallback_reason": metadata.get("fallback_reason"),
                       "v2_fallback_reason": metadata.get("v2_fallback_reason")}


def evaluate(manifest, predictions, *, raw_only=False, recording_context=None):
    profiles = {f"six_{n}s": json.loads((CONFIG / f"role_weights_voxconverse_{n}s.json").read_text())
                for n in (2, 3)}
    rows = {}
    for session in load_manifest(manifest):
        if recording_context is not None:
            session = replace(session, recording_context=recording_context)
        ref, uem = load_reference(session)
        directory = predictions / session.id
        for mode in (("raw",) if raw_only else ("raw", "dfn3")):
            folder = directory / mode
            metadata = json.loads((folder / "metadata.json").read_text())
            for cluster in ("pyannote", "v1", "v2"):
                path = folder / f"{cluster}.rttm"
                hyp = load_rttm(path)[session.id]
                for method, row in score_branch(session, ref, uem, hyp, path, metadata[cluster], profiles):
                    rows.setdefault(f"{mode}/{cluster}/{method}", []).append(row)
        # Upper-bound input quality control, excluded from automatic pipeline comparisons.
        for method, row in score_branch(session, ref, uem, ref, session.reference_rttm, {}, profiles):
            rows.setdefault(f"raw/reference/{method}", []).append(row)
    return build_report(rows, profiles)


def build_report(rows, profiles):
    summary, comparisons = {}, {}
    for key, items in rows.items():
        base, method = key.rsplit("/", 1)
        summary[key] = stats = pooled(items)
        stats["v2_fallback_sessions"] = sum(bool(r["v2_fallback_reason"]) for r in items)
        for role in ("interviewer", "candidate"):
            group = [r for r in items if r["first_in_excerpt"] == role]
            stats[role + "_first"] = [sum(r["role_mapping_correct"] for r in group), len(group)]
        if method != "first":
            comparisons[key + "_vs_first"] = paired_diagnostics(rows[base + "/first"], items)
        if key.startswith("dfn3/"):
            comparisons[key + "_vs_raw"] = paired_diagnostics(rows[key.replace("dfn3/", "raw/")], items)
    return {"num_speakers": 2, "collar_sec": 0.25, "skip_overlap": False, "weights": profiles,
            "effective_weights_by_context": {
                context: {name: effective_role_weights(profile, context) for name, profile in profiles.items()}
                for context in RECORDING_CONTEXTS
            },
            "summary": summary, "comparisons": comparisons, "sessions": rows}


def write_report(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (directory / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["audio", "clustering", "role_method", "correct", "files",
                         *(key + "_pct" for key in METRICS)])
        for key, row in report["summary"].items():
            writer.writerow([*key.split("/"), row["role_mapping_correct_sessions"], row["files"],
                             *(round(row[k] * 100, 6) if row[k] is not None else "" for k in METRICS)])
    with (directory / "sessions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        fields = ("session", "recording_context", "first_in_excerpt", "decision", "role_mapping_correct", "role_correct_sec",
                  "role_eval_sec", "der", "false_alarm", "missed_detection", "speaker_confusion",
                  "v2_fallback_reason", "fallback_reason")
        writer.writerow(["audio", "clustering", "role_method", *fields, "roles"])
        for key, rows in report["sessions"].items():
            for row in rows:
                writer.writerow([*key.split("/"), *(row[k] for k in fields),
                                 json.dumps(row["roles"], sort_keys=True)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-only", action="store_true")
    parser.add_argument("--recording-context", choices=RECORDING_CONTEXTS,
                        help="override the manifest context for every recording")
    args = parser.parse_args()
    report = evaluate(args.manifest, args.predictions, raw_only=args.raw_only,
                      recording_context=args.recording_context)
    write_report(report, args.output)


if __name__ == "__main__":
    main()
