#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from speech_service.asr.whisper import WhisperLargeV2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--language", default="en")
    parser.add_argument("--device")
    parser.add_argument("--word-timestamps", action="store_true")
    args = parser.parse_args()

    result = WhisperLargeV2(device=args.device).transcribe(
        args.audio, language=args.language, word_timestamps=args.word_timestamps
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
