#!/usr/bin/env python3
"""Score shared Pyannote/Transverse, spectral and official VBx predictions."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from pyannote.database.util import load_rttm

from scripts.benchmark_interview_roles import CONFIG, build_report, score_branch, write_report
from speech_service.metrics.benchmark import load_manifest, load_reference, paired_diagnostics
from speech_service.roles.weighted_role_model import RECORDING_CONTEXTS


def evaluate(manifest, shared_predictions, external_predictions, *, recording_context=None):
    profiles = {"six_3s": json.loads((CONFIG / "role_weights_voxconverse_3s.json").read_text())}
    modes = ("raw", "dfn3")
    clusters = ("pyannote", "v1", "v2", "spectral", "vbx", "vbx_overlap", "vbx_fixed", "vbx_fixed_overlap")
    rows = {}
    diagnostics = []
    for session in load_manifest(manifest):
        if recording_context is not None:
            session = replace(session, recording_context=recording_context)
        ref, uem = load_reference(session)
        for mode in modes:
            shared = shared_predictions / session.id / mode
            external = external_predictions / session.id / mode
            metadata = json.loads((shared / "metadata.json").read_text())
            baseline_hyp = load_rttm(shared / "pyannote.rttm")[session.id]
            for cluster in clusters:
                if cluster in metadata:
                    folder, config = shared, metadata[cluster]
                else:
                    folder = external
                    config = json.loads((folder / f"{cluster}.json").read_text())
                path = folder / f"{cluster}.rttm"
                hyp = load_rttm(path)[session.id]
                diagnostics.append({"session": session.id, "audio": mode, "clustering": cluster,
                                    "detected_speakers": len(hyp.labels()), **config})
                for method, row in score_branch(session, ref, uem, hyp, path, config, profiles,
                                                allow_incomplete=cluster.startswith("vbx")):
                    row["detected_speakers"] = len(hyp.labels())
                    rows.setdefault(f"{mode}/{cluster}/{method}", []).append(row)
                    if cluster in ("spectral", "vbx_overlap", "vbx_fixed_overlap"):
                        baseline = rows[f"{mode}/pyannote/{method}"][-1]
                        # RTTM stores starts and durations rounded to 1 ms.
                        # Repartitioned turns can thus differ by a few ms even
                        # when their unrounded frame activity is identical.
                        tolerance = 0.002 * (len(baseline_hyp) + len(hyp))
                        for field in ("false_alarm_sec", "missed_detection_sec", "reference_speech_sec"):
                            if abs(row[field] - baseline[field]) > tolerance:
                                raise RuntimeError(f"{cluster} changed {field} for {session.id}")
    result = build_report(rows, profiles)
    for mode in modes:
        for cluster in clusters:
            for method in ("first", "six_3s"):
                key = f"{mode}/{cluster}/{method}"
                for baseline in ("pyannote", "v2"):
                    if cluster == baseline:
                        continue
                    result["comparisons"][f"{key}_vs_{baseline}"] = paired_diagnostics(
                        rows[f"{mode}/{baseline}/{method}"], rows[key])
    result["diagnostics"] = diagnostics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--external-predictions", type=Path, required=True)
    parser.add_argument("--recording-context", choices=RECORDING_CONTEXTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.manifest, args.predictions, args.external_predictions,
                      recording_context=args.recording_context)
    write_report(result, args.output)


if __name__ == "__main__":
    main()
