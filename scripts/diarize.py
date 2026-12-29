#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from speech_service.diarization.interview_pipeline import TransverseInterviewPipeline
from speech_service.diarization.transverse_v2 import CLUSTERING_VARIANTS
from speech_service.roles.weighted_role_model import (
    DEFAULT_SHORT_TURN_THRESHOLD_SEC, DEFAULT_TURN_MERGE_GAP_SEC, RECORDING_CONTEXTS,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transverse diarization with shared pyannote 3.1.1 artifacts")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--clustering", choices=CLUSTERING_VARIANTS, default="v1",
                        help="V2 requires --num-speakers 2")
    parser.add_argument("--num-speakers", type=int, help="fixed number of speakers; omit for automatic pyannote estimation")
    parser.add_argument("--min-seed-duration", type=float, default=1.0)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--weights-json", type=Path, help="explicit weights for the six-feature role model")
    parser.add_argument("--recording-context", choices=RECORDING_CONTEXTS, default="full",
                        help="excerpt disables first-entry evidence in weighted role attribution")
    parser.add_argument("--short-turn-threshold", type=float, default=DEFAULT_SHORT_TURN_THRESHOLD_SEC)
    parser.add_argument("--turn-merge-gap", type=float, default=DEFAULT_TURN_MERGE_GAP_SEC)
    parser.add_argument("--semantic-roles", action="store_true", help="include BART MNLI question/answer statistics")
    parser.add_argument("--transcript-json", type=Path, help="reuse Whisper output with word timestamps")
    parser.add_argument("--semantic-weight", type=float, default=1.0, help="weight of each semantic feature")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.clustering != "v1" and args.num_speakers != 2:
        parser.error("V2 requires --num-speakers 2")
    weights = json.loads(args.weights_json.read_text()) if args.weights_json else None
    transcript = json.loads(args.transcript_json.read_text()) if args.transcript_json else None
    pipeline = TransverseInterviewPipeline(args.num_speakers, args.min_seed_duration, args.max_iterations,
                                           v2=CLUSTERING_VARIANTS[args.clustering])
    result = pipeline.diarize(
        str(args.audio), weights, semantic_roles=args.semantic_roles or transcript is not None,
        transcript=transcript, semantic_weight=args.semantic_weight,
        short_turn_threshold_sec=args.short_turn_threshold,
        turn_merge_gap_sec=args.turn_merge_gap,
        recording_context=args.recording_context,
    )
    result["clustering_variant"] = args.clustering
    rendered = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
