"""Compare four role assignments on fixed, two-speaker diarization predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyannote.core import Annotation
from pyannote.database.util import load_rttm

from scripts.benchmark_interview_roles import CONFIG, assignments, build_report, write_report
from speech_service.diarization.interview_pipeline import annotation_segments, role_mapping
from speech_service.metrics.benchmark import load_manifest, load_reference, paired_diagnostics
from speech_service.metrics.der import score_der, score_roles
from speech_service.roles.weighted_role_model import FEATURE_DIRECTIONS


def less_speech_roles(hypothesis, first_roles):
    if len(first_roles) != 2:
        return {}
    durations = {label: hypothesis.label_timeline(label).support().duration()
                 for label in first_roles}
    interviewer = min(durations, key=lambda label: (durations[label], first_roles[label] != "interviewer"))
    return {label: "interviewer" if label == interviewer else "candidate" for label in durations}


def compare_roles(hypothesis, path, first, tuned, equal, recording_context):
    first_pair, tuned_pair = assignments(
        hypothesis, path, first, {"transverse": tuned},
        recording_context=recording_context, allow_incomplete=True,
    )
    yield first_pair
    yield tuned_pair
    first_roles = first_pair[1]
    yield "less_speech", less_speech_roles(hypothesis, first_roles), "less_active_speech"
    segments = annotation_segments(hypothesis)
    for name, context in (("equal_six", "full"), ("equal_context", recording_context)):
        if name == "equal_context" and context == "full":
            continue
        roles = role_mapping(segments, equal, equal["_short_turn_threshold_sec"],
                             equal["_turn_merge_gap_sec"], recording_context=context)
        yield name, roles, name


def evaluate(manifest, predictions, sortformer=None):
    tuned = json.loads((CONFIG / "role_weights_voxconverse_3s.json").read_text())
    equal = {
        "_short_turn_threshold_sec": tuned["_short_turn_threshold_sec"],
        "_turn_merge_gap_sec": tuned["_turn_merge_gap_sec"],
        **dict.fromkeys(FEATURE_DIRECTIONS, 1.0),
    }
    rows, external = {}, []
    for session in load_manifest(manifest):
        ref, uem = load_reference(session)
        folder = predictions / session.id / "raw"
        metadata = json.loads((folder / "metadata.json").read_text())
        paths = {cluster: folder / f"{cluster}.rttm" for cluster in ("pyannote", "v2")}
        if sortformer is not None:
            paths["sortformer_top2"] = sortformer / f"{session.id}.rttm"
        for cluster, path in paths.items():
            diarization = load_rttm(path)
            if cluster == "sortformer_top2":
                native = diarization[session.id] if diarization else Annotation(uri=session.id)
                labels = sorted(native.labels(), key=lambda label: (
                    -native.label_timeline(label).support().duration(), label))
                external.append({"session": session.id, "estimated_speakers": len(labels),
                                 **score_der(ref, native, uem)})
                hypothesis = native.subset(labels[:2])
            else:
                hypothesis = diarization[session.id]
            der = score_der(ref, hypothesis, uem)
            meta = metadata.get(cluster, {})
            expected_sec = der["reference_speech_sec"] - der["missed_detection_sec"] - der["speaker_confusion_sec"]
            for method, roles, decision in compare_roles(
                hypothesis, path, meta.get("first_speaker"), tuned, equal, session.recording_context,
            ):
                score = score_roles(ref, hypothesis, session.reference_roles, roles, uem)
                if abs(score["role_eval_sec"] - expected_sec) > 1e-6:
                    raise RuntimeError(f"invalid role denominator for {session.id}/{cluster}/{method}")
                rows.setdefault(f"raw/{cluster}/{method}", []).append({
                    "session": session.id, **der, **score, "roles": roles,
                    "decision": decision, "recording_context": session.recording_context,
                    "first_in_excerpt": session.reference_roles[annotation_segments(ref)[0].speaker],
                    "fallback_reason": meta.get("fallback_reason"),
                    "v2_fallback_reason": meta.get("v2_fallback_reason"),
                })
    report = build_report(rows, {"transverse": tuned, "equal_context": equal})
    report["equal_six_weights"] = dict.fromkeys(FEATURE_DIRECTIONS, 1.0)
    for base in {key.rsplit("/", 1)[0] for key in rows}:
        for baseline in ("less_speech", "equal_six", "equal_context"):
            candidate = f"{base}/{baseline}"
            if candidate in rows:
                report["comparisons"][f"{base}/transverse_vs_{baseline}"] = paired_diagnostics(
                    rows[candidate], rows[f"{base}/transverse"],
                )
    if external:
        report["sortformer_native_sessions"] = external
        total = sum(row["reference_speech_sec"] for row in external)
        report["sortformer_native_summary"] = {
            key.removesuffix("_sec"): sum(row[key] for row in external) / total
            for key in ("false_alarm_sec", "missed_detection_sec", "speaker_confusion_sec")
        }
        report["sortformer_native_summary"]["der"] = sum(
            row["der"] * row["reference_speech_sec"] for row in external) / total
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sortformer", type=Path, help="directory of native RTTMs named by session")
    args = parser.parse_args()
    write_report(evaluate(args.manifest, args.predictions, args.sortformer), args.output)


if __name__ == "__main__":
    main()
