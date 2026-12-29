#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from speech_service.audio.deepfilternet import enhance_with_dfn3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    enhance_with_dfn3(args.input, args.output)


if __name__ == "__main__":
    main()
