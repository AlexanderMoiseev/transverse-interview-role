#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from speech_service.metrics.wer import score_wer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("hypothesis", type=Path)
    args = parser.parse_args()
    result = score_wer(args.reference.read_text(), args.hypothesis.read_text())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
