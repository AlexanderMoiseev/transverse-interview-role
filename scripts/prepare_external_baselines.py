#!/usr/bin/env python3
"""Run external spectral/VBx baselines against trusted cached Pyannote artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
from time import perf_counter

import numpy as np

from speech_service.diarization.interview_pipeline import _activity_profile
from speech_service.diarization.spectral_clustering import spectral_diarization
from speech_service.diarization.vbx_baseline import VBxBaseline, restore_overlap
from speech_service.metrics.benchmark import load_manifest


def save_prediction(folder, method, prediction, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{method}.rttm").write_text(prediction.to_rttm())
    (folder / f"{method}.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--raw-cache", required=True, type=Path, help="trusted pickle artifacts from the original evaluation")
    parser.add_argument("--dfn3-cache", required=True, type=Path)
    parser.add_argument("--dfn3-audio", required=True, type=Path,
                        help="directory with enhanced WAVs or the prepare_interview_benchmark predictions directory")
    parser.add_argument("--vbx-root", type=Path, help="checkout of BUTSpeechFIT/VBx at 7dfa3fab81c36b144cde9647fc80d96c0261a772")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", choices=("spectral", "vbx", "both"), default="both")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards or args.threads < 1 or args.batch_size < 1:
        parser.error("invalid shard or thread count")
    vbx = None
    if args.method != "spectral":
        if args.vbx_root is None:
            parser.error("VBx requires --vbx-root")
        sys.path.insert(0, str(args.vbx_root.resolve()))
        vbx = VBxBaseline(args.vbx_root / "VBx/models/ResNet101_16kHz", args.threads, args.device, args.batch_size)
    sessions = load_manifest(args.manifest)
    for index, session in enumerate(sessions):
        if index % args.shards != args.shard:
            continue
        enhanced = args.dfn3_audio / f"{session.id}.wav"
        if not enhanced.is_file():
            enhanced = args.dfn3_audio / session.id / "dfn3/enhanced.wav"
        for mode, cache, audio in (
            ("raw", args.raw_cache, session.audio),
            ("dfn3", args.dfn3_cache, enhanced),
        ):
            folder = args.output / session.id / mode
            folder.mkdir(parents=True, exist_ok=True)
            with (cache / f"{session.id}.pkl").open("rb") as handle:
                baseline, collector, *_ = pickle.load(handle)
            baseline.uri = session.id
            if args.method != "vbx" and not (folder / "spectral.json").exists():
                started = perf_counter()
                prediction, first = spectral_diarization(baseline, collector)
                save_prediction(folder, "spectral", prediction, {
                    "first_speaker": first, "clustering_ms": (perf_counter() - started) * 1000,
                })
                print(session.id, mode, "spectral", flush=True)
            if vbx is not None and not (folder / "vbx_overlap.json").exists():
                started = perf_counter()
                cache_path = folder / "vbx_embeddings.npz"
                if cache_path.exists():
                    with np.load(cache_path, allow_pickle=False) as cached:
                        vectors, times = cached["vectors"], cached["times"]
                        device = str(cached["device"]) if "device" in cached else "cpu"
                else:
                    vectors, times = vbx.extract(audio, baseline.get_timeline().support())
                    device = args.device
                    with cache_path.with_suffix(".tmp").open("wb") as handle:
                        np.savez(handle, vectors=vectors, times=times, device=device)
                    cache_path.with_suffix(".tmp").replace(cache_path)
                extracted = perf_counter()
                prediction, metadata = vbx.diarize(vectors, times, session.id)
                metadata.update({"embedding_ms": (extracted - started) * 1000,
                                 "clustering_ms": (perf_counter() - extracted) * 1000,
                                 "embedding_device": device,
                                 "detected_speakers": len(prediction.labels())})
                save_prediction(folder, "vbx", prediction, metadata)
                overlap = restore_overlap(prediction, collector.artifacts["discrete_diarization"])
                if _activity_profile(overlap) != _activity_profile(baseline):
                    raise RuntimeError(f"VBx reconstruction changed frame activity for {session.id}")
                save_prediction(folder, "vbx_overlap", overlap, {
                    **metadata, "detected_speakers": len(overlap.labels()),
                })
                print(session.id, mode, "VBx", len(vectors), f"{perf_counter()-started:.1f}s", flush=True)
            if vbx is not None and not (folder / "vbx_fixed_overlap.json").exists():
                # The fixed-count control reuses the same original x-vectors.
                with np.load(folder / "vbx_embeddings.npz", allow_pickle=False) as cached:
                    vectors, times = cached["vectors"], cached["times"]
                    device = str(cached["device"]) if "device" in cached else "cpu"
                started = perf_counter()
                prediction, metadata = vbx.diarize(vectors, times, session.id, fixed_count=True)
                metadata.update({"embedding_device": device, "clustering_ms": (perf_counter() - started) * 1000,
                                 "detected_speakers": len(prediction.labels())})
                save_prediction(folder, "vbx_fixed", prediction, metadata)
                overlap = restore_overlap(prediction, collector.artifacts["discrete_diarization"])
                if _activity_profile(overlap) != _activity_profile(baseline):
                    raise RuntimeError(f"fixed-count VBx reconstruction changed activity for {session.id}")
                save_prediction(folder, "vbx_fixed_overlap", overlap, {
                    **metadata, "detected_speakers": len(overlap.labels()),
                })


if __name__ == "__main__":
    main()
