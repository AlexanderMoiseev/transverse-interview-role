#!/usr/bin/env python3
"""Optional entry point for an external adaptive chunking and LID implementation."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an externally supplied chunking/LID implementation")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--provider", required=True, help="installed Python module and callable, module:function")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    module_name, separator, function_name = args.provider.partition(":")
    if not separator or not module_name or not function_name:
        parser.error("--provider must have the form module:function")
    if not args.audio.is_file():
        parser.error(f"audio file not found: {args.audio}")

    module = import_module(module_name)
    analyze_audio = getattr(module, function_name)
    if not callable(analyze_audio):
        parser.error(f"provider is not callable: {args.provider}")
    result = analyze_audio(str(args.audio))
    if not isinstance(result, dict) or not all(
        isinstance(result.get(key), list) for key in ("adaptive_chunks", "language_segments")
    ):
        raise ValueError("provider must return a dictionary with adaptive_chunks and language_segments lists")

    rendered = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
