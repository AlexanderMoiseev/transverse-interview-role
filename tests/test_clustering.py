import numpy as np

from speech_service.diarization.transverse_clustering import (
    TwoSpeakerTransverseClusterer,
    cosine_distance,
    duration_weighted_centroid,
    farthest_seed_pair,
)
from speech_service.models import SegmentEmbedding


def seg(start, end, vector, **kwargs):
    return SegmentEmbedding(start, end, np.asarray(vector, dtype=float), **kwargs)


def test_cosine_distance_identical_is_zero():
    assert abs(cosine_distance(np.array([1, 0]), np.array([2, 0]))) < 1e-12


def test_seed_pair_ignores_short_segment():
    segments = [
        seg(0, 2, [1, 0]),
        seg(2, 4, [0, 1]),
        seg(4, 4.5, [-1, 0]),
    ]
    assert farthest_seed_pair(segments, 1.0) == (0, 1)


def test_duration_weighted_centroid_favors_long_segment():
    centroid = duration_weighted_centroid([
        seg(0, 9, [1, 0]),
        seg(9, 10, [0, 1]),
    ])
    assert centroid[0] > centroid[1]


def test_two_speaker_clustering_and_overlap_tracks():
    segments = [
        seg(0, 2, [1.0, 0.0]),
        seg(2, 5, [0.0, 1.0]),
        seg(5, 7, [0.98, 0.05]),
        seg(7, 10, [0.04, 0.99]),
        seg(9, 10, [0.95, 0.10], overlap=True, local_track="A"),
        seg(9, 10, [0.10, 0.95], overlap=True, local_track="B"),
    ]
    result = TwoSpeakerTransverseClusterer().fit(segments)
    assert len(set(result.assignments)) == 2
    assert result.assignments[0] == result.assignments[2] == result.assignments[4]
    assert result.assignments[1] == result.assignments[3] == result.assignments[5]


def test_simultaneous_tracks_cannot_collapse_to_one_label():
    segments = [
        seg(0, 4, [1, 0]), seg(4, 8, [0, 1]),
        seg(8, 10, [1, 0], local_track="a", overlap=True),
        seg(8, 10, [.99, .1], local_track="b", overlap=True),
    ]
    result = TwoSpeakerTransverseClusterer().fit(segments)
    assert result.assignments[2] != result.assignments[3]


def test_multi_speaker_extension():
    from speech_service.diarization.multi_speaker import MultiSpeakerTransverseClusterer

    vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.99, .01, 0]])
    result = MultiSpeakerTransverseClusterer(3).fit_embeddings(vectors, np.ones(4) * 3)
    assert len(set(result.assignments)) == 3
    assert result.assignments[0] == result.assignments[3]
