"""Optional two-speaker experiments on the same local tracks as Transverse V1."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from speech_service.diarization.transverse_clustering import (
    EPS, ClusteringResult, _farthest_pair, _fit_vectors, l2_normalize,
)


@dataclass(frozen=True)
class V2Options:
    two_stage: bool = True
    robust_seeds: bool = True
    purity: bool = True
    confidence: bool = True
    min_fit_sec: float = 2.0
    neighbor_similarity: float = 0.5

    def __post_init__(self):
        if not np.isfinite(self.min_fit_sec) or self.min_fit_sec <= 0:
            raise ValueError("min_fit_sec must be positive and finite")
        if not 0 <= self.neighbor_similarity <= 1:
            raise ValueError("invalid neighbor similarity")


CLUSTERING_VARIANTS = {
    "v1": None,
    "two_stage": V2Options(robust_seeds=False, purity=False, confidence=False),
    "robust_seeds": V2Options(two_stage=False, purity=False, confidence=False),
    "purity": V2Options(two_stage=False, robust_seeds=False, confidence=False),
    "confidence": V2Options(two_stage=False, robust_seeds=False, purity=False),
    "v2": V2Options(),
}


class InsufficientEvidence(ValueError):
    """The V2 subset cannot support two prototypes. Retry on all tracks with V1."""


def solo_durations(mask: np.ndarray, frame_step: float) -> np.ndarray:
    """Count only frames with exactly one locally active voice, per chunk and track."""
    solo = (mask > 0).sum(axis=2, keepdims=True) == 1
    # Match track_embeddings' dtype so clean float32 tracks have identical durations.
    return np.nansum(np.where(solo, mask, 0), axis=1) * frame_step


def _supported_pair(vectors, candidates, threshold):
    """Average a seed with up to two similar tracks. Ignore isolated outliers."""
    eligible = vectors[candidates]
    prototypes, indices = [], []
    for start in range(0, len(eligible), 256):
        similarities = eligible[start:start + 256] @ eligible.T
        for offset, row in enumerate(similarities):
            i = start + offset
            row[i] = -np.inf
            neighbors = np.flatnonzero(row >= threshold)
            if not len(neighbors):
                continue
            nearest = neighbors[np.argsort(-row[neighbors], kind="stable")[:2]]
            prototypes.append(l2_normalize(eligible[i] + eligible[nearest].sum(axis=0)))
            indices.append(candidates[i])
    if len(indices) < 2:
        raise InsufficientEvidence("too few supported seeds")
    prototypes = np.stack(prototypes)
    a, b = _farthest_pair(prototypes, np.arange(len(indices)))
    if prototypes[a] @ prototypes[b] >= 1 - EPS:
        raise InsufficientEvidence("indistinguishable seed neighborhoods")
    return (indices[a], indices[b]), prototypes[[a, b]]


def fit_v2(vectors: np.ndarray, durations: np.ndarray, solo: np.ndarray,
           options: V2Options, min_seed_duration_sec: float = 1.0,
           max_iterations: int = 10) -> ClusteringResult:
    """Fit on reliable tracks, then assign every valid track without moving the centers."""
    vectors = np.asarray(vectors, dtype=float)
    durations = np.asarray(durations, dtype=float)
    solo = np.asarray(solo, dtype=float)
    if (vectors.ndim != 2 or durations.shape != (len(vectors),) or solo.shape != durations.shape
            or not np.isfinite(durations).all() or not np.isfinite(solo).all()
            or np.any(durations <= 0) or np.any(solo < 0) or np.any(solo > durations + EPS)
            or not np.isfinite(min_seed_duration_sec) or min_seed_duration_sec < 0 or max_iterations < 1):
        raise ValueError("invalid V2 track durations, shape or clustering parameters")
    # Duration times the single-speaker fraction equals the number of solo seconds.
    weights = solo if options.purity else durations
    training = weights >= options.min_fit_sec if options.two_stage else weights > 0
    eligible = training & (durations >= min_seed_duration_sec)
    if options.purity:
        eligible &= solo >= durations - EPS
    candidates = np.flatnonzero(eligible[training])
    if len(candidates) < 2:
        raise InsufficientEvidence("too few eligible seed tracks")

    vectors = np.stack([l2_normalize(v) for v in vectors])
    x = vectors[training]
    if options.robust_seeds:
        seeds, initial = _supported_pair(x, candidates, options.neighbor_similarity)
    else:
        seeds = _farthest_pair(x, candidates)
        initial = x[list(seeds)]
    fit_weights = weights[training]
    if options.confidence:
        # Fixed margin against the initial prototypes keeps the weighted objective
        # constant across iterations. This is a relative weight, not a probability.
        margin = np.abs(x @ (initial[0] - initial[1]))
        fit_weights = fit_weights * np.clip(margin / 2, 0.05, 1.0)
    fitted = _fit_vectors(x, fit_weights, seeds, max_iterations, initial_centroids=initial)
    scores = vectors @ np.stack(fitted.centroids).T
    # On asymmetric interviews only the dominant voice may have long clean tracks.
    # Check the fit on *all* usable tracks, including the held-out short turns.
    if options.purity or options.two_stage:
        between = float(fitted.centroids[0] @ fitted.centroids[1])
        within = np.average(scores.max(axis=1), weights=weights)
        if between >= within - EPS:
            raise InsufficientEvidence("centroids too similar relative to within-cluster fit")
    assigned = np.argmax(scores, axis=1)
    assigned[training] = fitted.assignments
    return ClusteringResult(tuple(map(int, assigned)), fitted.centroids, fitted.iterations)
