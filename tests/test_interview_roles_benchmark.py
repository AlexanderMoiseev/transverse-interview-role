import json

from scripts.benchmark_interview_roles import evaluate, write_report


def test_compare_structural_roles_without_transcripts(tmp_path):
    waveform = tmp_path / "a.wav"
    waveform.touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sessions": [{
        "id": "a", "condition": "test", "duration_sec": 21, "audio": "a.wav", "source_offset_sec": 90,
        "reference_rttm": "ref.rttm", "reference_roles": {"i": "interviewer", "c": "candidate"},
    }]}))

    def rttm(labels):
        return "".join(
            f"SPEAKER a 1 {start} {duration} <NA> <NA> {speaker} <NA> <NA>\n"
            for (start, duration), speaker in zip([(0, 8), (9, 1), (11, 8), (20, 1)], labels)
        )

    (tmp_path / "ref.rttm").write_text(rttm("cici"))
    for mode in ("raw", "dfn3"):
        folder = tmp_path / "predictions" / "a" / mode
        folder.mkdir(parents=True)
        methods = ["pyannote", "v1", "v2"]
        for method in methods:
            (folder / f"{method}.rttm").write_text(rttm("XYXY"))
        (folder / "metadata.json").write_text(json.dumps({m: {} for m in methods}))
    report = evaluate(manifest, tmp_path / "predictions")
    write_report(report, tmp_path / "results")
    summary = report["summary"]
    assert len(summary) == 21
    assert all(row["der"] == 0 for row in summary.values())
    for mode in ("raw", "dfn3"):
        for cluster in ("pyannote", "v1", "v2"):
            assert summary[f"{mode}/{cluster}/first"]["conditional_role_accuracy"] == 0
            for method in ("six_2s", "six_3s"):
                assert summary[f"{mode}/{cluster}/{method}"]["conditional_role_accuracy"] == 1
    assert report["comparisons"]["raw/v1/six_3s_vs_first"]["role_discordant"]["wins"] == 1
    assert report["sessions"]["raw/pyannote/six_2s"][0]["recording_context"] == "excerpt"
    original = evaluate(manifest, tmp_path / "predictions", raw_only=True, recording_context="full")
    assert original["sessions"]["raw/pyannote/six_2s"][0]["recording_context"] == "full"
    assert set(row.rsplit("/", 1)[-1] for row in summary) == {"first", "six_2s", "six_3s"}
