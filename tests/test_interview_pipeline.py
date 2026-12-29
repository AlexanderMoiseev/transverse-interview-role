from types import SimpleNamespace

import numpy as np
from pyannote.core import Annotation, Segment, SlidingWindow, SlidingWindowFeature

from speech_service.diarization.interview_pipeline import (
    DiarizationComparison, TransverseInterviewPipeline, _first_supported_speaker, _resolve_local_tracks,
    annotation_segments, assign_local_tracks, role_mapping,
)


def fake_annotation(discrete):
    annotation = Annotation(uri="fake")
    for frame, values in enumerate(discrete.data):
        for label in np.flatnonzero(values):
            annotation[Segment(frame, frame + 1), str(label)] = int(label)
    return annotation.support()


class FakeDiarizer:
    def __init__(self):
        self.segmentation = SlidingWindowFeature(np.array([[[1., 0.], [1., 1.], [1., 1.], [0., 1.]],
                                                           [[1., 1.], [1., 1.], [1., 0.], [0., 1.]]]),
                                                  SlidingWindow(start=0, duration=4, step=4))
        self.embeddings = np.array([[[1., 0.], [.99, .1]], [[1., 0.], [0., 1.]]])
        self.count = SlidingWindowFeature(np.array([[1], [2], [2], [1], [2], [2], [1], [1]]),
                                          SlidingWindow(start=0, duration=1, step=1))
        self.discrete = SlidingWindowFeature(np.array([[1, 0], [1, 1], [1, 1], [0, 1], [1, 1], [1, 1], [1, 0], [0, 1]]),
                                             self.count.sliding_window)
        self.calls = 0
        self.pipeline = SimpleNamespace(
            segmentation=SimpleNamespace(min_duration_off=0.),
            _segmentation=SimpleNamespace(model=SimpleNamespace(specifications=SimpleNamespace(powerset=True))),
            _frames=SimpleNamespace(step=1.), reconstruct=self.reconstruct,
            to_annotation=lambda discrete, **kwargs: fake_annotation(discrete),
        )

    def __call__(self, audio, hook):
        self.calls += 1
        hook("segmentation", self.segmentation)
        hook("speaker_counting", self.count)
        hook("embeddings", self.embeddings[0], completed=1, total=2)
        hook("embeddings", self.embeddings)
        hook("discrete_diarization", self.discrete)
        return fake_annotation(self.discrete)

    def reconstruct(self, segmentation, hard, count):
        assert segmentation is self.segmentation
        assert np.array_equal(count.data, self.count.data)
        assert np.all(hard[:, 0] != hard[:, 1])
        frames = np.zeros((8, 2))
        for chunk in range(2):
            for frame in range(4):
                for track in np.flatnonzero(segmentation.data[chunk, frame]):
                    frames[chunk * 4 + frame, hard[chunk, track]] = 1
        return SlidingWindowFeature(frames, self.count.sliding_window)


def test_shared_artifacts_and_overlap():
    diarizer = FakeDiarizer()
    result = TransverseInterviewPipeline(diarizer=diarizer).compare("fake.wav")
    assert diarizer.calls == 1
    assert result.fallback_reason is None
    assert len(result.transverse.labels()) == 2
    assert result.iterations <= 10
    overlap = [s for s in annotation_segments(result.transverse) if s.overlap]
    assert len({s.speaker for s in overlap}) == 2
    assert sum(s.duration for s in overlap) == 8


def test_nonoverlapping_local_tracks_can_share_the_same_global_speaker():
    embeddings = np.array([[[1., 0.], [1., 0.], [0., 1.]]])
    mask = np.array([[[1., 0., 1.], [1., 0., 1.], [1., 0., 0.],
                      [0., 1., 0.], [0., 1., 0.], [0., 1., 0.], [0., 1., 0.]]])
    hard = assign_local_tracks(embeddings, mask.sum(axis=1), np.eye(2), activity_mask=mask)
    assert hard.tolist() == [[0, 0, 1]]


def test_invalid_active_embedding_keeps_its_local_track():
    embeddings = np.array([[[1., 0.], [np.nan, np.nan], [0., 0.]]])
    hard = assign_local_tracks(embeddings, np.array([[3., 2., 0.]]), np.eye(2))
    assert hard.tolist() == [[0, 1, -2]]


def test_invalid_embedding_uses_valid_voice_from_overlapping_chunk():
    mask = np.array([
        [[1, 0], [1, 0], [0, 0], [0, 1], [0, 1], [1, 1]],
        [[1, 0], [1, 0], [1, 1], [0, 1], [0, 1], [0, 1]],
    ])
    embeddings = np.array([[[1., 0.], [np.nan, np.nan]], [[0., 1.], [1., 0.]]])
    centroids = np.eye(2)
    for order in ([0, 1], [1, 0]):
        hard, confirmed = _resolve_local_tracks(
            embeddings, mask.sum(axis=1), centroids[order], None, mask, 3,
        )
        assert np.asarray(order)[hard].tolist() == [[0, 1], [1, 0]]
        assert confirmed.all()


def test_unsupported_greeting_cannot_choose_the_interviewer():
    mask = np.array([[[1, 0], [0, 0]], [[1, 0], [0, 1]]])
    embeddings = np.array([[[np.nan, np.nan], [0., 0.]], [[1., 0.], [0., 1.]]])
    chunks = SlidingWindowFeature(mask, SlidingWindow(start=0, duration=2, step=2))
    grid = SlidingWindow(start=0, duration=1, step=1)
    centroids = np.eye(2)
    for order in ([0, 1], [1, 0]):
        hard, confirmed = _resolve_local_tracks(
            embeddings, mask.sum(axis=1), centroids[order], None, mask, 2,
        )
        assert order[hard[0, 0]] == 1 and not confirmed[0, 0]
        data = np.zeros((4, 2))
        data[[0, 2, 3], [hard[0, 0], hard[1, 0], hard[1, 1]]] = 1
        discrete = SlidingWindowFeature(data, grid)
        first = _first_supported_speaker(discrete, chunks, hard, confirmed)
        annotation = fake_annotation(discrete).rename_labels({i: f"SPEAKER_{i:02d}" for i in range(2)})
        segments = annotation_segments(annotation)
        assert first == f"SPEAKER_{order.index(0):02d}"
        assert role_mapping(segments, first_speaker=first)[first] == "interviewer"
        assert role_mapping(segments)[first] == "candidate"


def test_panel_roles_are_returned_by_the_diarization_entry_point(monkeypatch):
    annotation = Annotation(uri="panel")
    for start, end, speaker in [(0, 1, "SPEAKER_00"), (1, 9, "SPEAKER_02"),
                                (9, 10, "SPEAKER_01"), (10, 20, "SPEAKER_02")]:
        annotation[Segment(start, end)] = speaker
    pipeline = TransverseInterviewPipeline(num_speakers=3, diarizer=FakeDiarizer())
    monkeypatch.setattr(pipeline, "compare", lambda path: DiarizationComparison(annotation, annotation, 1., 2., 3., 1))
    weights = {"speech_share": 1., "turn_count": 1., "median_turn_duration": 1.,
               "short_turn_ratio": 1., "mean_reaction_time": 1., "first_turn_position": 1.}
    result = pipeline.diarize("panel.wav", weights)
    assert result["roles"] == {"SPEAKER_00": "interviewer", "SPEAKER_01": "interviewer", "SPEAKER_02": "candidate"}


def test_excerpt_context_reaches_role_model_and_output(monkeypatch):
    from speech_service.roles.weighted_role_model import FEATURE_DIRECTIONS

    annotation = Annotation(uri="excerpt")
    annotation[Segment(0, 8)] = "guest"
    annotation[Segment(9, 10)] = "host"
    annotation[Segment(11, 19)] = "guest"
    annotation[Segment(20, 21)] = "host"
    pipeline = TransverseInterviewPipeline(num_speakers=2, diarizer=FakeDiarizer())
    monkeypatch.setattr(pipeline, "compare", lambda path: DiarizationComparison(annotation, annotation, 1., 2., 3., 1))
    weights = dict.fromkeys(FEATURE_DIRECTIONS, 1.0)
    weights["first_turn_position"] = 10.0
    result = pipeline.diarize("excerpt.wav", weights, recording_context="excerpt")
    assert result["roles"]["host"] == "interviewer"
    assert result["recording_context"] == "excerpt"
    assert result["effective_role_weights"]["first_turn_position"] == 0.0
    assert pipeline.diarize("full.wav", weights)["roles"]["guest"] == "interviewer"
    assert pipeline.diarize("excerpt.wav", recording_context="excerpt")["roles"]["guest"] == "interviewer"


def test_semantic_mode_runs_whisper_and_assigns_roles(monkeypatch):
    from speech_service.metrics.der import annotation_from_segments
    from speech_service.models import ClusteredSegment
    from speech_service.roles import semantic_role_model

    segments = [ClusteredSegment(0, 2, "A"), ClusteredSegment(2.1, 10, "B")]
    annotation = annotation_from_segments(segments)
    transcript = {"segments": [{"words": [
        {"start": 0, "end": 2, "word": "What do you do?"},
        {"start": 2.1, "end": 10, "word": "I worked on Python"},
    ]}]}

    class FakeWhisper:
        def transcribe(self, path, word_timestamps=False):
            assert path == "interview.wav" and word_timestamps
            return transcript

    class FakeBart:
        def classify(self, texts, labels, hypothesis_template):
            rows = []
            for text in texts:
                selected = labels[0] if "What" in text else semantic_role_model.DIALOG_ACT_LABELS["statement"]
                rows.append({label: float(label == selected) for label in labels})
            return rows

    monkeypatch.setattr("speech_service.asr.whisper.WhisperLargeV2", FakeWhisper)
    monkeypatch.setattr(semantic_role_model, "BartDialogueClassifier", FakeBart)
    pipeline = TransverseInterviewPipeline(diarizer=FakeDiarizer())
    monkeypatch.setattr(pipeline, "compare", lambda path: DiarizationComparison(annotation, annotation, 1., 2., 3., 1))
    result = pipeline.diarize("interview.wav", semantic_roles=True)
    assert result["roles"] == {"A": "interviewer", "B": "candidate"}
    assert result["semantic_role_analysis"]["semantic_features"]["B"]["answer_count"] == 1
    assert result["semantic_role_analysis"]["short_turn_threshold_sec"] == 3.0
    assert result["timing_ms"]["transcription"] >= 0.0


class FakeThreeSpeakerDiarizer(FakeDiarizer):
    def __init__(self):
        super().__init__()
        mask = np.array([[[1., 0.], [1., 1.], [0., 1.], [0., 1.]],
                         [[1., 0.], [1., 1.], [0., 1.], [0., 1.]],
                         [[1., 0.], [0., 1.], [0., 1.], [0., 1.]]])
        self.segmentation = SlidingWindowFeature(mask, SlidingWindow(start=0, duration=4, step=4))
        self.embeddings = np.eye(3)[[[0, 2], [1, 2], [0, 2]]]
        self.count = SlidingWindowFeature(mask.sum(axis=2).reshape(-1, 1),
                                          SlidingWindow(start=0, duration=1, step=1))
        self.discrete = self.reconstruct(self.segmentation, np.array([[0, 2], [1, 2], [0, 2]]), self.count)

    def reconstruct(self, segmentation, hard, count):
        assert segmentation is self.segmentation
        assert np.array_equal(count.data, self.count.data)
        assert len(np.unique(hard)) == 3
        frames = np.zeros((12, 3))
        for chunk in range(3):
            for frame in range(4):
                for track in np.flatnonzero(segmentation.data[chunk, frame]):
                    frames[chunk * 4 + frame, hard[chunk, track]] = 1
        return SlidingWindowFeature(frames, self.count.sliding_window)


def test_automatic_speaker_count_uses_native_label_count_for_each_recording():
    pipeline = TransverseInterviewPipeline(diarizer=FakeThreeSpeakerDiarizer())
    three = pipeline.diarize("panel.wav")
    assert three["speaker_count_mode"] == "automatic"
    assert three["requested_num_speakers"] is None
    assert three["num_speakers"] == three["baseline_detected_speakers"] == three["detected_speakers"] == 3
    assert three["fallback_reason"] is None
    assert list(three["roles"].values()).count("candidate") == 1
    pipeline.diarizer = FakeDiarizer()
    two = pipeline.diarize("interview.wav")
    assert two["num_speakers"] == two["detected_speakers"] == 2
    assert pipeline.num_speakers is None


def test_automatic_speaker_count_handles_single_speaker_without_clustering(monkeypatch):
    annotation = Annotation(uri="single")
    annotation[Segment(0, 5)] = "SPEAKER_00"
    pipeline = TransverseInterviewPipeline(diarizer=FakeDiarizer())
    monkeypatch.setattr(pipeline, "capture_baseline", lambda path: (annotation, SimpleNamespace(), 1., 2.))
    output = pipeline.diarize("single.wav")
    assert output["num_speakers"] == output["detected_speakers"] == 1
    assert output["iterations"] == 0
    assert output["fallback_reason"] == "only one speaker detected"


def test_pyannote_adapter_omits_number_of_speakers_when_automatic(monkeypatch):
    import sys
    from speech_service.diarization.pyannote_pipeline import Pyannote31Diarizer

    calls = []

    def fake_pipeline(audio, **kwargs):
        calls.append(kwargs)
        return "diarization"

    module = SimpleNamespace(Pipeline=SimpleNamespace(from_pretrained=lambda *args, **kwargs: fake_pipeline))
    monkeypatch.setitem(sys.modules, "pyannote.audio", module)
    assert Pyannote31Diarizer()("audio.wav") == "diarization"
    assert Pyannote31Diarizer(num_speakers=2)("audio.wav") == "diarization"
    assert "num_speakers" not in calls[0]
    assert calls[1]["num_speakers"] == 2


def test_v2_short_tracks_fall_back_to_v1_without_rerunning_inference():
    from speech_service.diarization.transverse_v2 import V2Options
    diarizer = FakeDiarizer()
    v1 = TransverseInterviewPipeline(num_speakers=2, diarizer=diarizer)
    v2 = TransverseInterviewPipeline(num_speakers=2, diarizer=diarizer, v2=V2Options())
    data = v1.capture_baseline("fake.wav")
    a, b = v1.cluster_captured(*data), v2.cluster_captured(*data)
    assert diarizer.calls == 1
    assert b.v2_fallback_reason == "too few eligible seed tracks"
    assert b.fallback_reason is None
    assert a.transverse == b.transverse


def test_clustering_benchmark_shares_inference_and_preserves_activity(tmp_path):
    from scripts.benchmark_clustering import evaluate
    from speech_service.metrics.benchmark import Session
    diarizer = FakeDiarizer()
    # Two clean local tracks per speaker, each lasting two seconds.
    diarizer.segmentation.data[:] = [[1, 0], [1, 0], [0, 1], [0, 1]]
    diarizer.embeddings[:] = np.eye(2)
    diarizer.count.data[:] = 1
    diarizer.discrete.data[:] = np.vstack(diarizer.segmentation.data)
    ref = fake_annotation(diarizer.discrete).rename_labels(mapping={0: "a", 1: "b"})
    path = tmp_path / "ref.rttm"
    path.write_text(ref.to_rttm())
    session = Session("s", "test", tmp_path / "test.wav", path, {"a": "interviewer", "b": "candidate"})
    report = evaluate([session], TransverseInterviewPipeline(2, diarizer=diarizer))
    assert diarizer.calls == 1
    assert len(report["summary"]) == 7
    for summary in report["summary"].values():
        assert summary["der"] == summary["v1_fallbacks"] == summary["baseline_fallbacks"] == 0
        assert summary["equal"] == 1
