#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from speech_service.diarization.pyannote_pipeline import Pyannote31Diarizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--num-speakers", type=int, help="omit to estimate the number of speakers automatically")
    args = parser.parse_args()

    diarization = Pyannote31Diarizer(num_speakers=args.num_speakers)(args.audio)
    rows = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        rows.append({"start": turn.start, "end": turn.end, "speaker": speaker})
    print(json.dumps({"segments": rows}, indent=2))


if __name__ == "__main__":
    main()
