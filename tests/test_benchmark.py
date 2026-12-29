import numpy as np

from speech_service.metrics.der import annotation_from_segments, score_der, score_roles
from speech_service.metrics.benchmark import pooled, paired_diagnostics
from speech_service.models import ClusteredSegment as S


def test_role_scoring_conditions_on_correct_speaker_time():
    ref = annotation_from_segments([S(0, 4, "A"), S(3, 6, "B")])
    hyp = annotation_from_segments([S(0, 4, "X"), S(3, 6, "Y")])
    ground = {"A": "interviewer", "B": "candidate"}
    good = score_roles(ref, hyp, ground, {"X": "interviewer", "Y": "candidate"})
    bad = score_roles(ref, hyp, ground, {"X": "candidate", "Y": "interviewer"})
    der = score_der(ref, hyp)
    assert der["der"] == 0
    assert np.isclose(good["role_eval_sec"], der["reference_speech_sec"])
    assert good["conditional_role_accuracy"] == 1
    assert bad["conditional_role_accuracy"] == 0
    before = [{**der, **bad, "session": "a"}]
    after = [{**der, **good, "session": "a"}]
    assert pooled(after)["role_macro_f1"] == 1
    assert pooled(before)["role_macro_f1"] == 0
    changes = paired_diagnostics(before, after, iterations=20)
    assert changes["der"]["delta_pp"] == 0
    assert changes["role_accuracy"]["delta_pp"] == 100
    assert changes["role_discordant"]["wins"] == 1


def test_der_components_and_conditional_denominator_with_missed_speech():
    ref = annotation_from_segments([S(0, 4, "A"), S(3, 6, "B")])
    hyp = annotation_from_segments([S(0, 4, "X"), S(4, 5, "Y")])
    metrics = score_der(ref, hyp)
    roles = score_roles(ref, hyp, {"A": "interviewer", "B": "candidate"},
                        {"X": "interviewer", "Y": "candidate"})
    assert metrics["missed_detection"] > 0
    assert np.isclose(roles["role_eval_sec"], metrics["reference_speech_sec"] - metrics["missed_detection_sec"] - metrics["speaker_confusion_sec"])
    assert roles["conditional_role_accuracy"] == 1


def test_full_benchmark_report_uses_real_annotation_metrics(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    import json

    from speech_service.metrics.benchmark import Session, build_report, evaluate_sessions
    from speech_service.diarization.interview_pipeline import DiarizationComparison

    ref = annotation_from_segments([S(0, 2, "A"), S(2, 7, "B"), S(7, 8, "A")], uri="ref")
    baseline = annotation_from_segments([S(0, 2, "X"), S(2, 6, "Y"), S(6, 8, "X")])
    custom = annotation_from_segments([S(0, 2, "X"), S(2, 7, "Y"), S(7, 8, "X")])
    rttm = tmp_path / "ref.rttm"
    with rttm.open("w") as stream:
        ref.write_rttm(stream)
    audio = tmp_path / "audio.wav"
    audio.touch()
    session = Session("s1", "office", audio, rttm, {"A": "interviewer", "B": "candidate"}, duration_sec=8)
    pipeline = SimpleNamespace(compare=lambda path: DiarizationComparison(baseline, custom, 4., 1., 2., 3),
                               capture_baseline=lambda path: (baseline, None, 5., 1.))
    monkeypatch.setattr("speech_service.metrics.benchmark.enhance_with_dfn3", lambda source, dest: dest.touch())
    root = Path(__file__).resolve().parents[1]
    weights = json.loads((root / "examples/demo_role_weights.json").read_text())
    targets = json.loads((root / "config/benchmark_reference_2023.json").read_text())
    rows = evaluate_sessions([session], pipeline, weights)
    report = build_report(rows, iterations=20)
    assert report["summary"]["C"]["der"] < report["summary"]["A"]["der"]
    assert report["summary"]["C"]["der"] == report["summary"]["D"]["der"] == 0
    assert rows["C"][0]["pipeline_runtime_ms"] >= 6
    assert rows["C"][0]["scoring_elapsed_ms"] >= 0
    assert "targets" not in report
    with_targets = build_report(rows, targets, iterations=20)
    assert with_targets["targets"]["pooled_percent"]["C"]["der"] == 10.618
    assert with_targets["summary"] == report["summary"]
    assert with_targets["target_gap_percentage_points"]["C"]["der"] == -10.618
    json.dumps(report, allow_nan=False)
