"""Fixed-K normalized spectral clustering on the Pyannote/WeSpeaker tracks."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from sklearn.cluster import SpectralClustering

from speech_service.diarization.interview_pipeline import (
    _activity_profile, _first_supported_speaker, _resolve_local_tracks, track_embeddings,
)


def fit_spectral(vectors: np.ndarray) -> np.ndarray:
    """Partition a nonnegative cosine-affinity graph using two spectral clusters."""
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=1)
    if len(vectors) < 2 or np.any(~np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("spectral clustering needs at least two valid embeddings")
    if len(vectors) == 2:
        return np.arange(2)
    normalized = vectors / norms[:, None]
    affinity = np.clip((1.0 + normalized @ normalized.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(affinity, 1.0)
    return SpectralClustering(n_clusters=2, affinity="precomputed", assign_labels="kmeans",
                              random_state=2023, n_init=10).fit_predict(affinity)


def spectral_diarization(baseline, collector):
    """Reconstruct with the same local track masks and predicted speaker counts."""
    from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization

    mask = collector.segmentations  # Pyannote 3.1 powerset activations are binary.
    embeddings = collector.embeddings
    count = deepcopy(collector.artifacts["speaker_counting"])
    count.data = np.minimum(count.data, 2).astype(np.int8)
    step = count.sliding_window.step
    durations, valid = track_embeddings(mask.data, embeddings, step)
    labels = fit_spectral(embeddings[valid])
    if len(np.unique(labels)) != 2:
        raise RuntimeError("spectral partition did not produce two speakers")
    unit = embeddings[valid] / np.linalg.norm(embeddings[valid], axis=1, keepdims=True)
    centroids = np.stack([np.average(unit[labels == i], weights=durations[valid][labels == i], axis=0)
                          for i in range(2)])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    preferred = np.full(valid.shape, -2, dtype=int)
    preferred[valid] = labels
    hard, confirmed = _resolve_local_tracks(
        embeddings, durations, centroids, preferred, mask.data, mask.sliding_window.step / step,
        preserve_preferred=True,
    )
    # Reconstruction requires only the static aggregation method, so no model
    # download is needed when replaying a materialized 3.1 artifact.
    reconstruction = SimpleNamespace(to_diarization=SpeakerDiarization.to_diarization)
    discrete = SpeakerDiarization.reconstruct(reconstruction, mask, hard, count)
    native = collector.artifacts["discrete_diarization"]
    if not np.array_equal(discrete.data.sum(axis=1), native.data.sum(axis=1)):
        raise RuntimeError("spectral reconstruction changed speaker counts")
    result = SpeakerDiarization.to_annotation(discrete).rename_labels(
        {label: f"SPEAKER_{int(label):02d}" for label in range(2)})
    result.uri = baseline.uri
    if _activity_profile(result) != _activity_profile(baseline):
        raise RuntimeError("spectral reconstruction changed the activity profile")
    if len(result.labels()) != 2:
        raise RuntimeError("spectral reconstruction did not yield two speakers")
    first = _first_supported_speaker(discrete, mask, hard, confirmed)
    return result, first
