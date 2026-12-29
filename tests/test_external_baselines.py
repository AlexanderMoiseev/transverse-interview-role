import numpy as np
from pyannote.core import Annotation, Segment, SlidingWindow, SlidingWindowFeature

from speech_service.diarization.interview_pipeline import _resolve_local_tracks
from speech_service.diarization.spectral_clustering import fit_spectral
from speech_service.diarization.vbx_baseline import restore_overlap


def test_spectral_partition_separates_two_voice_groups():
    vectors = np.array([[1., .01], [1., -.03], [.99, .02],
                        [-1., .01], [-1., -.03], [-.99, .02]])
    labels = fit_spectral(vectors)
    assert len(set(labels[:3])) == len(set(labels[3:])) == 1
    assert labels[0] != labels[-1]


def test_graph_partition_is_preserved_outside_overlap():
    embeddings = np.array([[[1., 0.], [0., 1.]]])
    mask = np.array([[[1., 0.], [0., 1.]]])
    labels, _ = _resolve_local_tracks(
        embeddings, mask.sum(axis=1), np.eye(2), np.array([[1, 0]]),
        mask, 1., preserve_preferred=True,
    )
    assert labels.tolist() == [[1, 0]]


def test_vbx_overlap_uses_predicted_count():
    hypothesis = Annotation(uri="session")
    hypothesis[Segment(0, 2)] = "SPEAKER_00"
    hypothesis[Segment(2, 4)] = "SPEAKER_01"
    native = SlidingWindowFeature(np.array([[1, 0], [1, 1], [0, 1], [0, 0]]),
                                  SlidingWindow(start=0, duration=1, step=1))
    result = restore_overlap(hypothesis, native)
    assert result.labels() == ["SPEAKER_00", "SPEAKER_01"]
    assert result.label_timeline("SPEAKER_00").support().duration() == 2
    assert result.label_timeline("SPEAKER_01").support().duration() == 2
