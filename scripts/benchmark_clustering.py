#!/usr/bin/env python3
"""Compare clustering on shared pyannote inputs. No roles, ASR or denoising."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from speech_service.diarization.interview_pipeline import TransverseInterviewPipeline
from speech_service.diarization.transverse_v2 import CLUSTERING_VARIANTS
from speech_service.metrics.benchmark import load_manifest, load_reference
from speech_service.metrics.der import score_der


def evaluate(sessions, pipeline):
    if pipeline.num_speakers != 2:
        raise ValueError("clustering comparisons require num_speakers=2")
    settings = CLUSTERING_VARIANTS
    models = {key: TransverseInterviewPipeline(num_speakers=2, diarizer=pipeline.diarizer, v2=option,
                                               min_seed_duration_sec=pipeline.min_seed_duration_sec,
                                               max_iterations=pipeline.max_iterations)
              for key, option in settings.items()}
    rows = {key: [] for key in ["pyannote", *settings]}
    for session in sessions:
        captured = pipeline.capture_baseline(str(session.audio))
        ref, uem = load_reference(session)
        baseline = score_der(ref, captured[0], uem)
        rows["pyannote"].append({"session": session.id, **baseline})
        for name, model in models.items():
            result = model.cluster_captured(*captured)
            metrics = score_der(ref, result.transverse, uem)
            for key in ("false_alarm_sec", "missed_detection_sec", "reference_speech_sec"):
                if not np.isclose(metrics[key], baseline[key], atol=1e-7, rtol=0):
                    raise RuntimeError(f"shared segmentation changed {key} for {session.id} in {name}")
            rows[name].append({"session": session.id, **metrics, "iterations": result.iterations,
                               "v2_fallback_reason": result.v2_fallback_reason,
                               "baseline_fallback_reason": result.fallback_reason})
    return {"num_speakers": 2, "collar_sec": 0.25, "skip_overlap": False,
            "min_seed_duration_sec": pipeline.min_seed_duration_sec,
            "max_iterations": pipeline.max_iterations,
            "configurations": {k: asdict(v) if v else None for k, v in settings.items()},
            "summary": {key: summarize(records, rows["v1"]) for key, records in rows.items()},
            "sessions": rows}


def summarize(rows, v1):
    if not rows or [r["session"] for r in rows] != [r["session"] for r in v1]:
        raise ValueError("expected paired nonempty sessions")
    total = np.array([r["reference_speech_sec"] for r in rows])
    diff = np.array([r["speaker_confusion_sec"] - b["speaker_confusion_sec"] for r, b in zip(rows, v1)])
    # Resample whole paired sessions, using pooled reference time in each draw.
    samples = np.random.default_rng(2023).integers(len(rows), size=(12000, len(rows)))
    deltas = 100 * diff[samples].sum(axis=1) / total[samples].sum(axis=1)
    summary = {key: sum(r[key + "_sec"] for r in rows) / total.sum()
               for key in ("false_alarm", "missed_detection", "speaker_confusion")}
    return {**summary, "der": sum(summary.values()), "files": len(rows),
            "v1_fallbacks": sum(bool(r.get("v2_fallback_reason")) for r in rows),
            "baseline_fallbacks": sum(bool(r.get("baseline_fallback_reason")) for r in rows),
            "delta_der_vs_v1_pp": 100 * diff.sum() / total.sum(),
            "paired_ci95_pp": np.percentile(deltas, [2.5, 97.5]).tolist(),
            "better": int((diff < -1e-7).sum()), "equal": int((abs(diff) <= 1e-7).sum()),
            "worse": int((diff > 1e-7).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sessions = load_manifest(args.manifest)
    pipeline = TransverseInterviewPipeline(num_speakers=2)
    report = evaluate(sessions, pipeline)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, row in report["summary"].items():
        print(f"{name:14s} DER {row['der']:.4%}   Confusion {row['speaker_confusion']:.4%}")


if __name__ == "__main__":
    main()
