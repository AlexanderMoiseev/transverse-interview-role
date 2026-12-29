import numpy as np
import pytest

from speech_service.diarization.interview_pipeline import TransverseInterviewPipeline, track_embeddings
from speech_service.diarization.transverse_clustering import TwoSpeakerTransverseClusterer, l2_normalize
from speech_service.diarization.transverse_v2 import (
    InsufficientEvidence, V2Options, _supported_pair, fit_v2, solo_durations,
)


def test_solo_duration_excludes_overlap_and_matches_float32_track_duration():
    mask = np.zeros((2, 100, 2), dtype=np.float32)
    mask[:, :, 0] = 1
    mask[0, :20, 1] = 1
    mask[1, :3, 1] = np.nan
    solo = solo_durations(mask, 0.016875)
    durations, _ = track_embeddings(mask, np.ones((2, 2, 3)), 0.016875)
    np.testing.assert_allclose(solo[0], [80 * 0.016875, 0])
    assert solo[1, 0] == durations[1, 0]


def test_v2_assigns_short_and_overlap_only_tracks_without_moving_centroids():
    x = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.], [.9, .4], [.3, .8]])
    r = fit_v2(x, [2, 4, 3, 4, .9, 5], [2, 4, 3, 4, .9, 0], V2Options())
    assert r.assignments == (0, 0, 1, 1, 0, 1)
    np.testing.assert_allclose(r.centroids, np.eye(2))
    assert 1 <= r.iterations <= 10


def test_robust_seeds_do_not_use_isolated_outlier():
    x = np.stack([l2_normalize(v) for v in [[1, 0], [1, .1], [0, 1], [.1, 1], [-1, 0]]])
    seeds, centers = _supported_pair(x, np.arange(5), 0.5)
    assert 4 not in seeds
    assert np.all(centers > 0)
    np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 1)


def test_confidence_reduces_influence_of_ambiguous_track():
    x = np.array([[1., 0.], [0., 1.], [.71, .7]])
    duration = np.ones(3) * 3
    base = fit_v2(x, duration, duration, V2Options(False, False, False, False))
    modified = fit_v2(x, duration, duration, V2Options(False, False, False, True))
    assert modified.centroids[0][1] < base.centroids[0][1]


def test_v2_disabled_features_reproduce_v1():
    x = np.random.default_rng(12).normal(size=(18, 6))
    duration = np.linspace(.1, 6, len(x))
    old = TwoSpeakerTransverseClusterer().fit_embeddings(x, duration)
    new = fit_v2(x, duration, duration, V2Options(False, False, False, False))
    assert old.assignments == new.assignments
    np.testing.assert_allclose(old.centroids, new.centroids)


def test_v2_detects_split_of_one_dominant_voice():
    x = [[1., 0.], [1., .01], [0., 1.], [0., 1.]]
    d = [3., 3., 1., 1.]
    with pytest.raises(InsufficientEvidence, match="too similar"):
        fit_v2(x, d, d, V2Options(robust_seeds=False))


def test_v2_requires_two_known_speakers_and_correct_durations():
    for k in (None, 3):
        with pytest.raises(ValueError, match="num_speakers=2"):
            TransverseInterviewPipeline(num_speakers=k, v2=V2Options())
    with pytest.raises(ValueError, match="durations"):
        fit_v2(np.eye(2), [1, 2], [2, 2], V2Options())
