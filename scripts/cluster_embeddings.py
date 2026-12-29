#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from speech_service.diarization.transverse_clustering import TwoSpeakerTransverseClusterer
from speech_service.models import SegmentEmbedding


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-seed-duration", type=float, default=1.0)
    parser.add_argument("--max-iterations", type=int, default=10)
    args = parser.parse_args()

    payload = json.loads(args.input_json.read_text())
    segments = [
        SegmentEmbedding(
            start=float(item["start"]),
            end=float(item["end"]),
            embedding=np.asarray(item["embedding"], dtype=np.float64),
            local_track=item.get("local_track"),
            overlap=bool(item.get("overlap", False)),
        )
        for item in payload["segments"]
    ]

    clusterer = TwoSpeakerTransverseClusterer(
        min_seed_duration_sec=args.min_seed_duration,
        max_iterations=args.max_iterations,
    )
    result = clusterer.fit(segments)
    clustered = result.as_segments(segments)
    output = {
        "iterations": result.iterations,
        "segments": [s.__dict__ for s in clustered],
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
