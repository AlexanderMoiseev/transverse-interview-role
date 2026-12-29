from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from speech_service.models import ClusteredSegment, SegmentEmbedding

EPS = 1e-12


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= EPS:
        raise ValueError("speaker embedding must have a finite, nonzero norm")
    return vector / norm


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.clip(np.dot(l2_normalize(a), l2_normalize(b)), -1.0, 1.0))


def duration_weighted_centroid(segments: Sequence[SegmentEmbedding]) -> np.ndarray:
    if not segments:
        raise ValueError("cannot build centroid for an empty cluster")
    vectors = np.stack([l2_normalize(s.embedding) for s in segments])
    weights = np.asarray([s.duration for s in segments], dtype=np.float64)
    if weights.sum() <= EPS:
        weights = np.ones(len(segments))
    return l2_normalize(weights @ vectors)


def _farthest_pair(vectors: np.ndarray, candidates: np.ndarray) -> tuple[int, int]:
    # Search the exact farthest pair, in blocks to avoid an unbounded N x N matrix.
    eligible = vectors[candidates]
    best_distance = -np.inf
    best_pair = None
    for start in range(0, len(eligible), 256):
        stop = min(start + 256, len(eligible))
        similarity = eligible[start:stop] @ eligible.T
        positions = np.arange(start, stop)[:, None]
        similarity[np.arange(len(eligible))[None, :] <= positions] = np.inf
        row, column = np.unravel_index(np.argmin(similarity), similarity.shape)
        distance = 1.0 - similarity[row, column]
        if distance > best_distance:
            best_distance = distance
            best_pair = (int(candidates[start + row]), int(candidates[column]))
    if best_pair is None:
        raise ValueError("at least two seed candidates are required")
    return best_pair


def farthest_seed_pair(
    segments: Sequence[SegmentEmbedding], min_duration_sec: float = 1.0
) -> tuple[int, int]:
    candidates = np.asarray([i for i, s in enumerate(segments) if s.duration >= min_duration_sec])
    if len(candidates) < 2:
        raise ValueError(f"need at least two segments >= {min_duration_sec:.3f}s for initialization")
    vectors = np.stack([l2_normalize(s.embedding) for s in segments])
    return _farthest_pair(vectors, candidates)


@dataclass(frozen=True)
class ClusteringResult:
    assignments: tuple[int, ...]
    centroids: tuple[np.ndarray, ...]
    iterations: int

    def as_segments(self, segments: Sequence[SegmentEmbedding]) -> list[ClusteredSegment]:
        if len(segments) != len(self.assignments):
            raise ValueError("segment and assignment counts differ")
        return [
            ClusteredSegment(s.start, s.end, f"SPEAKER_{cluster:02d}", s.local_track, s.overlap)
            for s, cluster in zip(segments, self.assignments)
        ]


def _overlap_groups(segments: Sequence[SegmentEmbedding]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Two-color explicit simultaneous local tracks, keeping each whole track consistent."""
    ordered = sorted((i for i, s in enumerate(segments) if s.overlap), key=lambda i: segments[i].start)
    neighbors: dict[int, list[int]] = {i: [] for i in ordered}
    active: list[int] = []
    for i in ordered:
        current = segments[i]
        active = [j for j in active if segments[j].end > current.start]
        for j in active:
            other = segments[j]
            if current.local_track is not None and current.local_track == other.local_track:
                continue
            neighbors[i].append(j)
            neighbors[j].append(i)
        active.append(i)

    colors: dict[int, int] = {}
    groups = []
    for i in ordered:
        if i in colors or not neighbors[i]:
            continue
        colors[i] = 0
        pending = [i]
        partition = [[], []]
        while pending:
            j = pending.pop()
            partition[colors[j]].append(j)
            for k in neighbors[j]:
                expected = 1 - colors[j]
                if k not in colors:
                    colors[k] = expected
                    pending.append(k)
                elif colors[k] != expected:
                    raise ValueError("overlap constraints require more than two speakers")
        groups.append(tuple(np.asarray(side, dtype=int) for side in partition))
    return groups


def _fit_vectors(
    vectors: np.ndarray,
    durations: np.ndarray,
    seeds: Sequence[int],
    max_iterations: int,
    overlap_groups: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    *, initial_centroids: np.ndarray | None = None,
) -> ClusteringResult:
    centroids = (vectors[list(seeds)] if initial_centroids is None else initial_centroids).copy()
    weights = durations.copy()
    if np.any(weights <= 0) or not np.all(np.isfinite(weights)):
        raise ValueError("speaker segments must have positive finite duration")
    previous = None
    for iteration in range(1, max_iterations + 1):
        scores = vectors @ centroids.T
        assigned = np.argmax(scores, axis=1)
        # Stable ties preserve prior assignments, including indistinguishable seeds.
        preferred = previous if previous is not None else assigned.copy()
        if previous is None:
            preferred[list(seeds)] = np.arange(len(seeds))
        tied = scores[np.arange(len(vectors)), preferred] >= scores.max(axis=1) - EPS
        assigned[tied] = preferred[tied]

        for left, right in overlap_groups:
            direct = weights[left] @ scores[left, 0] + weights[right] @ scores[right, 1]
            reverse = weights[left] @ scores[left, 1] + weights[right] @ scores[right, 0]
            assigned[left], assigned[right] = (0, 1) if direct >= reverse else (1, 0)

        # Restore an empty cluster using the least well represented free segment.
        counts = np.bincount(assigned, minlength=len(seeds))
        protected = {int(index) for group in overlap_groups for side in group for index in side}
        for cluster in np.flatnonzero(counts == 0):
            eligible = [i for i, label in enumerate(assigned) if counts[label] > 1 and i not in protected]
            if not eligible:
                raise ValueError("insufficient speaker evidence for the requested clusters")
            index = min(eligible, key=lambda i: scores[i, assigned[i]])
            counts[assigned[index]] -= 1
            assigned[index] = cluster
            counts[cluster] += 1

        if previous is not None and np.array_equal(assigned, previous):
            return ClusteringResult(tuple(map(int, assigned)), tuple(centroids), iteration - 1)
        for cluster in range(len(seeds)):
            mask = assigned == cluster
            weighted_sum = weights[mask] @ vectors[mask]
            if np.linalg.norm(weighted_sum) > EPS:
                centroids[cluster] = l2_normalize(weighted_sum)
        previous = assigned.copy()
    return ClusteringResult(tuple(map(int, assigned)), tuple(centroids), max_iterations)


class TwoSpeakerTransverseClusterer:
    """Fixed K=2, exact farthest seeds, duration-weighted spherical k-means."""

    def __init__(self, min_seed_duration_sec: float = 1.0, max_iterations: int = 10):
        if max_iterations < 1 or min_seed_duration_sec < 0:
            raise ValueError("invalid clustering parameters")
        self.min_seed_duration_sec = float(min_seed_duration_sec)
        self.max_iterations = int(max_iterations)

    def fit(self, segments: Sequence[SegmentEmbedding]) -> ClusteringResult:
        vectors = np.stack([l2_normalize(s.embedding) for s in segments]) if segments else np.empty((0, 0))
        durations = np.asarray([s.duration for s in segments])
        return self.fit_embeddings(vectors, durations, _overlap_groups(segments))

    def fit_embeddings(
        self, vectors: np.ndarray, durations: np.ndarray,
        overlap_groups: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    ) -> ClusteringResult:
        if len(vectors) < 2:
            raise ValueError("two-speaker clustering needs at least two usable embeddings")
        vectors = np.stack([l2_normalize(v) for v in vectors])
        durations = np.asarray(durations, dtype=float)
        if durations.shape != (len(vectors),):
            raise ValueError("one duration per embedding is required")
        candidates = np.flatnonzero(durations >= self.min_seed_duration_sec)
        if len(candidates) < 2:
            raise ValueError("insufficient long segments for the two-speaker seed pair")
        seeds = _farthest_pair(vectors, candidates)
        return _fit_vectors(vectors, durations, seeds, self.max_iterations, overlap_groups)
