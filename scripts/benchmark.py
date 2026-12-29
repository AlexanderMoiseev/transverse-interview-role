#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from speech_service.diarization.interview_pipeline import TransverseInterviewPipeline
from speech_service.diarization.transverse_v2 import CLUSTERING_VARIANTS
from speech_service.metrics.benchmark import PIPELINES, build_report, evaluate_sessions, load_manifest
from speech_service.roles.tuning import tune_weights
from speech_service.roles.weighted_role_model import BENCHMARK_SHORT_TURN_THRESHOLD_SEC, DEFAULT_TURN_MERGE_GAP_SEC


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate actual audio against RTTM and reference roles (A–D)")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--clustering", choices=CLUSTERING_VARIANTS, default="v1")
    weight_source = parser.add_mutually_exclusive_group(required=True)
    weight_source.add_argument("--weights-json", type=Path)
    weight_source.add_argument("--tune-manifest", type=Path, help="separate labeled development corpus")
    parser.add_argument("--targets", type=Path, help="optional comparison profile of desired metric values")
    parser.add_argument("--bootstrap-iterations", type=int, default=12000)
    parser.add_argument("--near-equal-pp", type=float, default=0.05, help="per-file confusion tolerance in percentage points")
    parser.add_argument("--min-seed-duration", type=float, default=1.0)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--short-turn-threshold", type=float, default=BENCHMARK_SHORT_TURN_THRESHOLD_SEC,
                        help="short-turn threshold in seconds (default: 2)")
    parser.add_argument("--turn-merge-gap", type=float, default=DEFAULT_TURN_MERGE_GAP_SEC)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sessions = load_manifest(args.manifest)
    development = load_manifest(args.tune_manifest) if args.tune_manifest else []
    if {s.id for s in development} & {s.id for s in sessions} or {s.audio for s in development} & {s.audio for s in sessions}:
        parser.error("tuning and evaluation sessions must be disjoint")
    pipeline = TransverseInterviewPipeline(num_speakers=2, min_seed_duration_sec=args.min_seed_duration,
                                           max_iterations=args.max_iterations,
                                           v2=CLUSTERING_VARIANTS[args.clustering])
    weights = (tune_weights(development, pipeline, args.short_turn_threshold, args.turn_merge_gap)
               if development else json.loads(args.weights_json.read_text()))
    rows = evaluate_sessions(sessions, pipeline, weights, args.short_turn_threshold, args.turn_merge_gap)
    targets = json.loads(args.targets.read_text()) if args.targets else None
    report = build_report(rows, targets, args.bootstrap_iterations, args.near_equal_pp)
    report["role_weights"] = weights
    report["short_turn_threshold_sec"] = args.short_turn_threshold
    report["turn_merge_gap_sec"] = args.turn_merge_gap
    report["weight_source"] = str(args.tune_manifest or args.weights_json)
    report["development_sessions"] = len(development)
    report["clustering_parameters"] = {"num_speakers": 2, "version": args.clustering,
                                       "v2": asdict(pipeline.v2) if pipeline.v2 else None,
                                       "min_seed_duration_sec": args.min_seed_duration,
                                       "max_iterations": args.max_iterations}
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print("Pipeline | DER | FA | Miss | Confusion | CondRoleAcc | Role Macro-F1")
    metrics = ("der", "false_alarm", "missed_detection", "speaker_confusion", "conditional_role_accuracy", "role_macro_f1")
    for key, row in report["summary"].items():
        values = [f"{100 * row[name]:.3f}%" if row[name] is not None else "N/A" for name in metrics]
        print(" | ".join([PIPELINES[key], *values]))
    print(f"Full report: {args.output}")


if __name__ == "__main__":
    main()
