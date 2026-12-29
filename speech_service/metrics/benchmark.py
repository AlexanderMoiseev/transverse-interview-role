from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence
import json
import tempfile

import numpy as np

from speech_service.audio.deepfilternet import enhance_with_dfn3
from speech_service.diarization.interview_pipeline import TransverseInterviewPipeline, annotation_segments, role_mapping
from speech_service.metrics.der import score_der, score_roles
from speech_service.roles.weighted_role_model import (
    BENCHMARK_SHORT_TURN_THRESHOLD_SEC, DEFAULT_TURN_MERGE_GAP_SEC, validate_recording_context,
)

PIPELINES = {
    "A": "pyannote 3.1 + heuristic",
    "B": "DFN3 → pyannote + heuristic",
    "C": "Transverse clustering + heuristic",
    "D": "Transverse clustering + Transverse roles",
}


@dataclass(frozen=True)
class Session:
    id: str
    condition: str
    audio: Path
    reference_rttm: Path
    reference_roles: dict[str, str]
    reference_uri: str | None = None
    duration_sec: float | None = None
    recording_context: str = "full"


def load_manifest(path: Path) -> list[Session]:
    payload = json.loads(path.read_text())
    sessions = []
    for row in payload["sessions"]:
        recording_context = row.get("recording_context")
        if recording_context is None:
            recording_context = "excerpt" if (row.get("source_offset_sec") or 0) > 0 else "full"
        validate_recording_context(recording_context)
        item = Session(str(row["id"]), str(row["condition"]), (path.parent / row["audio"]).resolve(),
                       (path.parent / row["reference_rttm"]).resolve(), row["reference_roles"],
                       row.get("reference_uri"), row.get("duration_sec"), recording_context)
        for source in (item.audio, item.reference_rttm):
            if not source.is_file():
                raise FileNotFoundError(source)
        sessions.append(item)
    if not sessions or len({s.id for s in sessions}) != len(sessions) or len({s.audio for s in sessions}) != len(sessions):
        raise ValueError("manifest needs nonempty, unique session IDs and audio files")
    return sessions


def load_reference(session: Session):
    from pyannote.database.util import load_rttm
    from pyannote.core import Segment, Timeline

    refs = load_rttm(session.reference_rttm)
    uri = session.reference_uri or (next(iter(refs)) if len(refs) == 1 else session.id)
    reference = refs[uri]
    if set(reference.labels()) != set(session.reference_roles) or sorted(session.reference_roles.values()) != ["candidate", "interviewer"]:
        raise ValueError(f"invalid reference roles for {session.id}")
    uem = Timeline([Segment(0, session.duration_sec)]) if session.duration_sec is not None else None
    return reference, uem


def _evaluate(session: Session, reference: Any, uem: Any, hypothesis: Any,
              weights: Mapping[str, float] | None, inference_ms: float, clustering_ms: float,
              preprocessing_ms: float = 0.0, fallback_reason: str | None = None,
              short_turn_threshold_sec: float = BENCHMARK_SHORT_TURN_THRESHOLD_SEC,
              turn_merge_gap_sec: float = DEFAULT_TURN_MERGE_GAP_SEC,
              first_speaker: str | None = None) -> dict[str, Any]:
    start = perf_counter()
    roles = role_mapping(annotation_segments(hypothesis), weights, short_turn_threshold_sec, turn_merge_gap_sec,
                         first_speaker=first_speaker, recording_context=session.recording_context)
    role_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    result = score_der(reference, hypothesis, uem)
    result.update(score_roles(reference, hypothesis, session.reference_roles, roles, uem))
    attributed_sec = result["reference_speech_sec"] - result["missed_detection_sec"] - result["speaker_confusion_sec"]
    if not np.isclose(result["role_eval_sec"], attributed_sec, atol=1e-7, rtol=0):
        raise RuntimeError(f"conditional role denominator differs from DER attribution for {session.id}")
    scoring_ms = (perf_counter() - start) * 1000
    return {"session": session.id, "condition": session.condition, **result,
            "recording_context": session.recording_context,
            "fallback_reason": fallback_reason, "roles": roles,
            "preprocessing_elapsed_ms": preprocessing_ms,
            "segmentation_embeddings_elapsed_ms": inference_ms,
            "clustering_elapsed_ms": clustering_ms, "role_assignment_elapsed_ms": role_ms,
            "pipeline_runtime_ms": preprocessing_ms + inference_ms + clustering_ms + role_ms,
            "scoring_elapsed_ms": scoring_ms}


def evaluate_sessions(sessions: Sequence[Session], pipeline: TransverseInterviewPipeline,
                      weights: Mapping[str, float],
                      short_turn_threshold_sec: float = BENCHMARK_SHORT_TURN_THRESHOLD_SEC,
                      turn_merge_gap_sec: float = DEFAULT_TURN_MERGE_GAP_SEC) -> dict[str, list[dict[str, Any]]]:
    rows = {key: [] for key in PIPELINES}
    for session in sessions:
        reference, uem = load_reference(session)
        raw = pipeline.compare(str(session.audio))
        rows["A"].append(_evaluate(session, reference, uem, raw.baseline, None,
                                  raw.shared_inference_ms, raw.baseline_clustering_ms))
        rows["C"].append(_evaluate(session, reference, uem, raw.transverse, None,
                                  raw.shared_inference_ms, raw.transverse_clustering_ms,
                                  fallback_reason=raw.fallback_reason, first_speaker=raw.transverse_first_speaker))
        rows["D"].append(_evaluate(session, reference, uem, raw.transverse, weights,
                                  raw.shared_inference_ms, raw.transverse_clustering_ms,
                                  fallback_reason=raw.fallback_reason, short_turn_threshold_sec=short_turn_threshold_sec,
                                  turn_merge_gap_sec=turn_merge_gap_sec))
        with tempfile.TemporaryDirectory(prefix="transverse-dfn3-") as directory:
            enhanced = Path(directory) / "enhanced.wav"
            start = perf_counter()
            enhance_with_dfn3(session.audio, enhanced)
            preprocess_ms = (perf_counter() - start) * 1000
            clean, _, shared_ms, baseline_ms = pipeline.capture_baseline(str(enhanced))
            rows["B"].append(_evaluate(session, reference, uem, clean, None,
                                      shared_ms, baseline_ms, preprocess_ms))
        for key in ("C", "D"):
            rows[key][-1]["v2_fallback_reason"] = raw.v2_fallback_reason
            for field in ("false_alarm_sec", "missed_detection_sec", "reference_speech_sec"):
                if not np.isclose(rows["A"][-1][field], rows[key][-1][field], atol=1e-7, rtol=0):
                    raise RuntimeError(f"shared segmentation invariant failed for {session.id}: {field}")
        for field in ("der", "false_alarm", "missed_detection", "speaker_confusion"):
            if rows["C"][-1][field] != rows["D"][-1][field]:
                raise RuntimeError(f"role assignment changed {field} for {session.id}")
    return rows


def pooled(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = sum(row["reference_speech_sec"] for row in rows)
    fa, miss, confusion = (sum(row[key] for row in rows) for key in
                            ("false_alarm_sec", "missed_detection_sec", "speaker_confusion_sec"))
    role_eval = sum(row["role_eval_sec"] for row in rows)
    f1 = []
    for role in ("interviewer", "candidate"):
        tp, fp, fn = (sum(row["role_identity_counts"][role][key] for row in rows) for key in ("tp", "fp", "fn"))
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    correct_sessions = sum(row["role_mapping_correct"] for row in rows)
    from scipy.stats import binomtest
    interval = binomtest(correct_sessions, len(rows)).proportion_ci(method="exact")
    return {"files": len(rows), "der": (fa + miss + confusion) / total,
            "macro_file_der": float(np.mean([row["der"] for row in rows])),
            "false_alarm": fa / total, "missed_detection": miss / total, "speaker_confusion": confusion / total,
            "conditional_role_accuracy": sum(row["role_correct_sec"] for row in rows) / role_eval if role_eval else None,
            "role_macro_f1": float(np.mean(f1)), "role_mapping_correct_sessions": correct_sessions,
            "role_session_accuracy_ci95": [float(interval.low), float(interval.high)],
            "fallback_sessions": sum(bool(row.get("fallback_reason")) for row in rows)}


def paired_diagnostics(before: Sequence[Mapping[str, Any]], after: Sequence[Mapping[str, Any]],
                       iterations: int = 12000, seed: int = 2023, near_equal_pp: float = 0.05) -> dict[str, Any]:
    from scipy.stats import binomtest, wilcoxon, t

    if [row["session"] for row in before] != [row["session"] for row in after]:
        raise ValueError("paired sessions must be identical and in the same order")
    if iterations < 1 or near_equal_pp < 0:
        raise ValueError("bootstrap iterations must be positive and tolerance nonnegative")
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(before), size=(iterations, len(before)))
    output = {}
    for label, numerator, denominator in (("der", None, "reference_speech_sec"),
                                          ("confusion", "speaker_confusion_sec", "reference_speech_sec"),
                                          ("role_accuracy", "role_correct_sec", "role_eval_sec")):
        den_a = np.asarray([r[denominator] for r in before]); den_b = np.asarray([r[denominator] for r in after])
        if numerator is None:
            num_a = np.asarray([r["der"] * d for r, d in zip(before, den_a)])
            num_b = np.asarray([r["der"] * d for r, d in zip(after, den_b)])
        else:
            num_a = np.asarray([r[numerator] for r in before]); num_b = np.asarray([r[numerator] for r in after])
        da, db = den_a[sample].sum(axis=1), den_b[sample].sum(axis=1)
        valid = (da > 0) & (db > 0)
        if den_a.sum() and den_b.sum() and valid.any():
            difference = 100 * (num_b[sample][valid].sum(axis=1) / db[valid] - num_a[sample][valid].sum(axis=1) / da[valid])
            output[label] = {"delta_pp": float(100 * (num_b.sum() / den_b.sum() - num_a.sum() / den_a.sum())),
                             "ci95_pp": np.percentile(difference, [2.5, 97.5]).tolist()}
    delta = 100 * np.asarray([b["der"] - a["der"] for a, b in zip(before, after)])
    confusion_delta = 100 * np.asarray([b["speaker_confusion"] - a["speaker_confusion"] for a, b in zip(before, after)])
    output["confusion_file_counts"] = {"better": int((confusion_delta < -near_equal_pp).sum()),
                                        "near_equal": int((abs(confusion_delta) <= near_equal_pp).sum()),
                                        "worse": int((confusion_delta > near_equal_pp).sum()),
                                        "near_equal_threshold_pp": near_equal_pp}
    nonzero = delta[abs(delta) > 1e-10]
    output["wilcoxon_der_p"] = float(wilcoxon(delta).pvalue) if len(nonzero) else 1.0
    output["sign_der_p"] = float(binomtest(int((nonzero < 0).sum()), len(nonzero)).pvalue) if len(nonzero) else 1.0
    wins = sum(not a["role_mapping_correct"] and b["role_mapping_correct"] for a, b in zip(before, after))
    losses = sum(a["role_mapping_correct"] and not b["role_mapping_correct"] for a, b in zip(before, after))
    output["role_discordant"] = {"wins": wins, "losses": losses,
                                  "mcnemar_exact_p": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0}
    if len(delta) > 1:
        std = float(delta.std(ddof=1))
        output["cohen_dz_der"] = float(delta.mean() / std) if std else None
        output["tost_der"] = {}
        if std:
            se = std / np.sqrt(len(delta))
            for margin in (0.5, 0.75, 1.0):
                p = max(t.sf((delta.mean() + margin) / se, len(delta) - 1),
                        t.cdf((delta.mean() - margin) / se, len(delta) - 1))
                output["tost_der"][str(margin)] = float(p)
    return output


def build_report(rows: dict[str, list[dict[str, Any]]], targets: Mapping[str, Any] | None = None,
                 iterations: int = 12000,
                 near_equal_pp: float = 0.05) -> dict[str, Any]:
    summary = {key: pooled(values) for key, values in rows.items()}
    by_condition = {key: {condition: pooled([r for r in values if r["condition"] == condition])
                          for condition in sorted({r["condition"] for r in values})} for key, values in rows.items()}
    pairs = {f"{a}_to_{b}": paired_diagnostics(rows[a], rows[b], iterations, near_equal_pp=near_equal_pp)
             for a, b in (("A", "B"), ("A", "C"), ("C", "D"), ("A", "D"))}
    # Holm correction for the four planned primary tests; role comparison uses McNemar.
    p_values = {name: (entry["role_discordant"]["mcnemar_exact_p"] if name == "C_to_D" else entry["wilcoxon_der_p"])
                for name, entry in pairs.items()}
    adjusted = {}; running = 0.0
    for i, name in enumerate(sorted(p_values, key=p_values.get)):
        running = max(running, min(1.0, (len(p_values) - i) * p_values[name]))
        adjusted[name] = running
    report = {"pipeline_names": PIPELINES, "summary": summary, "by_condition": by_condition, "paired": pairs,
              "holm_adjusted_p": adjusted, "sessions": rows}
    if targets is None:
        return report
    gaps = {key: {metric: (100 * summary[key][metric] - value if summary[key][metric] is not None else None)
                  for metric, value in target.items()} for key, target in targets["pooled_percent"].items()}
    condition_gaps = {condition: 100 * by_condition["C"][condition]["speaker_confusion"] - value
                      for condition, value in targets["transverse_confusion_by_condition_percent"].items()
                      if condition in by_condition["C"]}
    observed_counts = pairs["A_to_C"]["confusion_file_counts"]
    desired_counts = targets["desired_confusion_file_counts"]
    count_gaps = {name: observed_counts[name] - value for name, value in desired_counts.items()} \
        if len(rows["A"]) == targets["reference_sessions"] else None
    report.update({"targets": targets, "target_gap_percentage_points": gaps,
                   "target_condition_confusion_gap_pp": condition_gaps,
                   "target_confusion_file_count_gap": count_gaps})
    return report
