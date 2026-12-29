"""Prepare shared inputs for the two-speaker comparison on raw and DFN3 audio."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle

from speech_service.audio.deepfilternet import enhance_with_dfn3
from speech_service.diarization.interview_pipeline import TransverseInterviewPipeline
from speech_service.diarization.transverse_v2 import V2Options
from speech_service.metrics.benchmark import load_manifest


def save_predictions(destination, session_id, captured, v1, v2):
    """Save the three hypotheses from a single inference, with no reference input."""
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {"pyannote": (captured[0], {})}
    for name, model in (("v1", v1), ("v2", v2)):
        result = model.cluster_captured(*captured)
        outputs[name] = (result.transverse, {
            "first_speaker": result.transverse_first_speaker,
            "fallback_reason": result.fallback_reason,
            "v2_fallback_reason": result.v2_fallback_reason,
        })
    for name, (annotation, metadata) in outputs.items():
        annotation = annotation.copy()
        annotation.uri = session_id
        (destination / f"{name}.rttm").write_text(annotation.to_rttm())
    (destination / "metadata.json").write_text(json.dumps(
        {name: meta for name, (_, meta) in outputs.items()}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-cache", type=Path,
                        help="save materialized Pyannote artifacts for external clustering experiments")
    args = parser.parse_args()
    sessions = load_manifest(args.manifest)
    v1 = TransverseInterviewPipeline(num_speakers=2)
    v2 = TransverseInterviewPipeline(num_speakers=2, diarizer=v1.diarizer, v2=V2Options())
    for session in sessions:
        for mode in ("raw", "dfn3"):
            folder = args.output / session.id / mode
            folder.mkdir(parents=True, exist_ok=True)
            audio = session.audio
            if mode == "dfn3":
                audio = folder / "enhanced.wav"
                enhance_with_dfn3(session.audio, audio)
            captured = v1.capture_baseline(str(audio))
            save_predictions(folder, session.id, captured, v1, v2)
            if args.artifact_cache is not None:
                cache = args.artifact_cache / mode / f"{session.id}.pkl"
                cache.parent.mkdir(parents=True, exist_ok=True)
                with cache.with_suffix(".tmp").open("wb") as handle:
                    pickle.dump(captured, handle)
                cache.with_suffix(".tmp").replace(cache)


if __name__ == "__main__":
    main()
