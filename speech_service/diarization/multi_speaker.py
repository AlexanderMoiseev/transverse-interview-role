"""Optional fixed-K extension for meetings with more than two speakers."""
from __future__ import annotations

import numpy as np

from speech_service.diarization.transverse_clustering import (
    ClusteringResult, _farthest_pair, _fit_vectors, l2_normalize,
)


class MultiSpeakerTransverseClusterer:
    def __init__(self, num_speakers: int, min_seed_duration_sec: float = 1.0, max_iterations: int = 10):
        if num_speakers < 3 or max_iterations < 1 or min_seed_duration_sec < 0:
            raise ValueError("multi-speaker clustering requires K >= 3 and valid parameters")
        self.num_speakers = num_speakers
        self.min_seed_duration_sec = min_seed_duration_sec
        self.max_iterations = max_iterations

    def fit_embeddings(self, vectors: np.ndarray, durations: np.ndarray) -> ClusteringResult:
        if len(vectors) < self.num_speakers:
            raise ValueError("insufficient embeddings for the requested number of speakers")
        vectors = np.stack([l2_normalize(v) for v in vectors])
        durations = np.asarray(durations, dtype=float)
        if durations.shape != (len(vectors),):
            raise ValueError("one duration per embedding is required")
        candidates = np.flatnonzero(durations >= self.min_seed_duration_sec)
        if len(candidates) < self.num_speakers:
            raise ValueError("insufficient long segments for the requested number of speakers")
        seeds = list(_farthest_pair(vectors, candidates))
        # Extend the exact initial pair with the farthest point from its nearest seed.
        while len(seeds) < self.num_speakers:
            remaining = candidates[~np.isin(candidates, seeds)]
            similarity = vectors[remaining] @ vectors[seeds].T
            seeds.append(int(remaining[np.argmin(similarity.max(axis=1))]))
        return _fit_vectors(vectors, durations, seeds, self.max_iterations)
