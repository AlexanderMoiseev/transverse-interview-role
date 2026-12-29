from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from time import perf_counter
from typing import Any, Mapping

import numpy as np

from speech_service.diarization.artifacts import PyannoteArtifactCollector
from speech_service.diarization.multi_speaker import MultiSpeakerTransverseClusterer
from speech_service.diarization.pyannote_pipeline import Pyannote31Diarizer
from speech_service.diarization.transverse_clustering import TwoSpeakerTransverseClusterer, EPS
from speech_service.diarization.transverse_v2 import InsufficientEvidence, V2Options, fit_v2, solo_durations
from speech_service.models import ClusteredSegment
from speech_service.roles.first_speaker import assign_first_speaker_roles
from speech_service.roles.panel_role_model import assign_panel_roles
from speech_service.roles.weighted_role_model import (
    DEFAULT_SHORT_TURN_THRESHOLD_SEC, DEFAULT_TURN_MERGE_GAP_SEC, assign_weighted_roles,
    FEATURE_DIRECTIONS, effective_role_weights, validate_recording_context,
)


def annotation_segments(annotation: Any) -> list[ClusteredSegment]:
    events: dict[float, list[tuple[str, int]]] = {}
    for turn, _, label in annotation.support().itertracks(yield_label=True):
        events.setdefault(turn.start, []).append((str(label), 1))
        events.setdefault(turn.end, []).append((str(label), -1))
    times = sorted(events)
    active: set[str] = set()
    segments = []
    for time, end in zip(times, times[1:]):
        for label, change in events[time]:
            if change > 0:
                active.add(label)
            else:
                active.discard(label)
        segments.extend(ClusteredSegment(time, end, label, overlap=len(active) > 1)
                        for label in sorted(active))
    return segments


def role_mapping(segments: list[ClusteredSegment], weights: Mapping[str, float] | None = None,
                 short_turn_threshold_sec: float = DEFAULT_SHORT_TURN_THRESHOLD_SEC,
                 turn_merge_gap_sec: float = DEFAULT_TURN_MERGE_GAP_SEC,
                 *, first_speaker: str | None = None,
                 recording_context: str = "full") -> dict[str, str]:
    validate_recording_context(recording_context)
    labels = {s.speaker for s in segments}
    if not labels:
        return {}
    if len(labels) > 2:
        return assign_panel_roles(segments, weights, short_turn_threshold_sec, turn_merge_gap_sec,
                                  recording_context=recording_context)[0]
    if len(labels) == 1:
        return {next(iter(labels)): "interviewer"}
    if weights is None:
        return assign_first_speaker_roles(segments, first_speaker=first_speaker)
    return assign_weighted_roles(segments, weights, short_turn_threshold_sec, turn_merge_gap_sec,
                                 recording_context=recording_context)[0]


def _activity_profile(annotation: Any) -> dict[float, int]:
    events: dict[float, int] = {}
    for segment, _, _ in annotation.itertracks(yield_label=True):
        start, end = round(segment.start, 8), round(segment.end, 8)
        events[start] = events.get(start, 0) + 1
        events[end] = events.get(end, 0) - 1
    return {time: change for time, change in events.items() if change}


def track_embeddings(mask: np.ndarray, embeddings: np.ndarray, frame_step: float):
    """Each WeSpeaker vector represents all active frames of one chunk-local track."""
    if mask.ndim != 3 or embeddings.ndim != 3 or mask.shape[::2] != embeddings.shape[:2]:
        raise ValueError("unexpected pyannote segmentation/embedding tensor shapes")
    durations = np.nansum(mask, axis=1) * frame_step
    norms = np.linalg.norm(embeddings, axis=-1)
    valid = (durations > 0) & np.isfinite(norms) & (norms > EPS)
    return durations, valid


def assign_local_tracks(embeddings: np.ndarray, durations: np.ndarray, centroids: np.ndarray,
                        preferred: np.ndarray | None = None,
                        activity_mask: np.ndarray | None = None,
                        *, chunk_step_frames: float | None = None) -> np.ndarray:
    """Separate co-active tracks and allow one identity on disjoint tracks."""
    hard, _ = _resolve_local_tracks(embeddings, durations, centroids, preferred,
                                    activity_mask, chunk_step_frames)
    return hard


def _resolve_local_tracks(embeddings, durations, centroids, preferred, activity_mask, chunk_step_frames,
                          *, preserve_preferred=False):
    if activity_mask is not None and (
        activity_mask.ndim != 3 or activity_mask.shape[::2] != durations.shape
    ):
        raise ValueError("activity mask must contain frames for each chunk-local track")
    if chunk_step_frames is not None and (not np.isfinite(chunk_step_frames) or chunk_step_frames <= 0):
        raise ValueError("chunk step must be positive and finite")
    active = durations > 0
    norms = np.linalg.norm(embeddings, axis=-1)
    valid = active & np.isfinite(norms) & (norms > EPS)
    frames = activity_mask > 0 if activity_mask is not None else None
    scores = np.zeros((*active.shape, len(centroids)))
    scores[valid] = (embeddings[valid] / norms[valid, None]) @ centroids.T
    if preferred is not None:
        # Spectral labels come from graph partitioning; preserve them outside
        # overlap conflicts. Centroid clustering only needs exact tie breaking.
        chunks, tracks = np.where(valid & (preferred >= 0))
        scores[chunks, tracks, preferred[chunks, tracks]] += (2.0 + EPS if preserve_preferred else EPS)
    # Keep arbitrary reconstruction ties stable when centroid indices are permuted.
    label_order = np.asarray(sorted(range(len(centroids)), key=lambda label: tuple(centroids[label])))
    hard = np.full(active.shape, -2, dtype=int)

    def assign_chunk(chunk):
        tracks = np.flatnonzero(active[chunk])
        if not len(tracks):
            return
        ranking = np.argsort(-scores[chunk, tracks][:, label_order], axis=1, kind="stable")
        choices = label_order[ranking[:, :len(tracks)]]
        previous = hard[chunk, tracks]
        hard[chunk, tracks] = choices[:, 0]
        if len(tracks) == 1:
            return
        if frames is None:
            # Legacy callers without temporal masks assume co-activity.
            overlap = np.minimum.outer(durations[chunk, tracks], durations[chunk, tracks])
        else:
            local_frames = frames[chunk][:, tracks].astype(np.int64)
            overlap = local_frames.T @ local_frames
        conflicts = [(i, j, overlap[i, j]) for i in range(len(tracks))
                     for j in range(i + 1, len(tracks)) if overlap[i, j] > 0]
        if not conflicts:
            return
        weighted = scores[chunk, tracks] * durations[chunk, tracks, None]
        embedded = valid[chunk, tracks]
        # Pyannote 3.1 has at most three local tracks per chunk. Restrict
        # the search to each track's best N identities (N local tracks).
        def objective(assignment):
            collision = sum(amount for i, j, amount in conflicts if assignment[i] == assignment[j])
            embedding_fit = sum(weighted[i, label] for i, label in enumerate(assignment) if embedded[i])
            changed = sum(label != previous[i] for i, label in enumerate(assignment) if embedded[i])
            temporal_fit = sum(weighted[i, label] for i, label in enumerate(assignment) if not embedded[i])
            return collision, -embedding_fit, changed, -temporal_fit

        hard[chunk, tracks] = min(product(*choices), key=objective)

    for chunk in range(len(active)):
        assign_chunk(chunk)
    confirmed = valid.copy()
    unknown = np.argwhere(active & ~valid)
    if frames is None or chunk_step_frames is None or not len(unknown):
        return hard, confirmed

    # Only use frames where both windows isolate a single voice. A local
    # track with two possible identities at the same instant is not evidence.
    solo = frames & (frames.sum(axis=2, keepdims=True) == 1)
    frame_count = frames.shape[1]
    offsets = np.rint(np.arange(len(active)) * chunk_step_frames).astype(int)
    inferred = np.full(active.shape, -2, dtype=int)
    for chunk, track in unknown:
        start = offsets[chunk]
        first = offsets.searchsorted(start - frame_count, side="right")
        last = offsets.searchsorted(start + frame_count)
        votes = np.zeros(len(centroids), dtype=int)
        for neighbor in range(first, last):
            if neighbor == chunk or not valid[neighbor].any():
                continue
            shift = offsets[neighbor] - start
            common = frame_count - abs(shift)
            local_start, neighbor_start = max(0, shift), max(0, -shift)
            local = solo[chunk, local_start:local_start + common, track]
            other = solo[neighbor, neighbor_start:neighbor_start + common]
            counts = np.count_nonzero(local[:, None] & other, axis=0)
            np.add.at(votes, hard[neighbor, valid[neighbor]], counts[valid[neighbor]])
        best = np.flatnonzero(votes == votes.max())
        if len(best) == 1 and votes[best[0]] > 0:
            inferred[chunk, track] = best[0]
            scores[chunk, track, best[0]] = 1.0
    for chunk in np.flatnonzero((inferred >= 0).any(axis=1)):
        assign_chunk(chunk)
    confirmed |= (inferred >= 0) & (inferred == hard)
    return hard, confirmed


def _first_supported_speaker(discrete, mask, hard, confirmed) -> str | None:
    """Find the first reconstructed frame backed by a known local identity."""
    first = None
    for chunk, track in np.argwhere(confirmed):
        start = discrete.sliding_window.closest_frame(mask.sliding_window[chunk].start)
        if first is not None and start > first[0]:
            break
        indices = start + np.flatnonzero(mask.data[chunk, :, track] > 0)
        indices = indices[(indices >= 0) & (indices < len(discrete.data))]
        label = hard[chunk, track]
        supported = indices[discrete.data[indices, label] > 0]
        if len(supported) and (first is None or supported[0] < first[0]):
            first = (supported[0], label)
    return f"SPEAKER_{first[1]:02d}" if first is not None else None


@dataclass
class DiarizationComparison:
    baseline: Any
    transverse: Any
    shared_inference_ms: float
    baseline_clustering_ms: float
    transverse_clustering_ms: float
    iterations: int
    fallback_reason: str | None = None
    transverse_first_speaker: str | None = None
    v2_fallback_reason: str | None = None


class TransverseInterviewPipeline:
    """Use the same pyannote 3.1.1 segmentation, WeSpeaker embeddings and count for A/C/D."""

    def __init__(self, num_speakers: int | None = None, min_seed_duration_sec: float = 1.0,
                 max_iterations: int = 10, diarizer: Pyannote31Diarizer | None = None,
                 *, v2: V2Options | None = None):
        if num_speakers is not None and num_speakers < 2:
            raise ValueError("at least two speakers are required")
        if v2 is not None and num_speakers != 2:
            raise ValueError("V2 requires num_speakers=2")
        if not np.isfinite(min_seed_duration_sec) or min_seed_duration_sec < 0 or max_iterations < 1:
            raise ValueError("invalid clustering parameters")
        self.v2 = v2
        self.num_speakers = num_speakers
        self.min_seed_duration_sec = min_seed_duration_sec
        self.max_iterations = max_iterations
        self.diarizer = diarizer or Pyannote31Diarizer(num_speakers=num_speakers)

    def capture_baseline(self, audio_path: str):
        collector = PyannoteArtifactCollector()
        pipeline = self.diarizer.pipeline
        # Gap filling can change speaker cardinality depending on label assignment.
        # Both branches explicitly use the same zero-gap postprocessing.
        pipeline.segmentation.min_duration_off = 0.0
        started = perf_counter()
        baseline = self.diarizer(audio_path, hook=collector)
        baseline_finished = perf_counter()
        inference_finished = collector.completed_at.get("embeddings", baseline_finished)
        shared_ms = (inference_finished - started) * 1000
        baseline_ms = (baseline_finished - inference_finished) * 1000
        return baseline, collector, shared_ms, baseline_ms

    def compare(self, audio_path: str) -> DiarizationComparison:
        return self.cluster_captured(*self.capture_baseline(audio_path))

    def cluster_captured(self, baseline, collector: PyannoteArtifactCollector,
                         shared_ms: float, baseline_ms: float) -> DiarizationComparison:
        """Reuse one pyannote inference across clustering variants."""
        pipeline = self.diarizer.pipeline
        # Pyannote's unique global labels estimate the total number of speakers.
        # Select a local K per recording; a reusable automatic pipeline can see different K values.
        num_speakers = self.num_speakers if self.num_speakers is not None else len(baseline.labels())
        if num_speakers < 2:
            reason = "no speech detected" if num_speakers == 0 else "only one speaker detected"
            return DiarizationComparison(baseline, baseline, shared_ms, baseline_ms, 0.0, 0, reason)
        if collector.embeddings is None:
            if len(baseline):
                raise RuntimeError("pyannote did not expose its embedding artifact")
            return DiarizationComparison(baseline, baseline, shared_ms, baseline_ms, 0.0, 0, "no speech detected")
        segmentation = collector.segmentations
        embeddings = collector.embeddings
        baseline_discrete = collector.artifacts["discrete_diarization"]
        if self.num_speakers is None and np.any(baseline_discrete.data.sum(axis=1) > num_speakers):
            return DiarizationComparison(baseline, baseline, shared_ms, baseline_ms, 0.0, 0,
                                         "estimated speaker count is inconsistent with frame activity")
        count = deepcopy(collector.artifacts["speaker_counting"])
        count.data = np.minimum(count.data, num_speakers).astype(np.int8)
        if not pipeline._segmentation.model.specifications.powerset:
            from pyannote.audio.utils.signal import binarize
            mask = binarize(segmentation, onset=pipeline.segmentation.threshold, initial_state=False)
        else:
            mask = segmentation
        custom_started = perf_counter()
        durations, valid = track_embeddings(mask.data, embeddings, pipeline._frames.step)
        if num_speakers == 2:
            clusterer = TwoSpeakerTransverseClusterer(self.min_seed_duration_sec, self.max_iterations)
        else:
            clusterer = MultiSpeakerTransverseClusterer(num_speakers, self.min_seed_duration_sec, self.max_iterations)
        result = None
        v2_fallback = None
        if self.v2 is not None:
            solo = solo_durations(mask.data, pipeline._frames.step)
            try:
                result = fit_v2(embeddings[valid], durations[valid], solo[valid], self.v2,
                                self.min_seed_duration_sec, self.max_iterations)
            except InsufficientEvidence as error:
                v2_fallback = str(error)
        try:
            if result is None:
                result = clusterer.fit_embeddings(embeddings[valid], durations[valid])
        except ValueError as error:
            # Very short sessions may not contain enough usable seed tracks. Keep
            # a real baseline prediction and explicitly label the fallback.
            return DiarizationComparison(baseline, baseline, shared_ms, baseline_ms,
                                         (perf_counter() - custom_started) * 1000, 0, str(error),
                                         v2_fallback_reason=v2_fallback)
        preferred = np.full(valid.shape, -2, dtype=int)
        preferred[valid] = result.assignments
        hard, confirmed = _resolve_local_tracks(
            embeddings, durations, np.stack(result.centroids), preferred, mask.data,
            segmentation.sliding_window.step / pipeline._frames.step,
        )
        discrete = pipeline.reconstruct(segmentation, hard, count)
        if not np.array_equal(discrete.data.sum(axis=1), baseline_discrete.data.sum(axis=1)):
            raise RuntimeError("speaker counts changed during custom reconstruction")
        transverse = pipeline.to_annotation(discrete, min_duration_on=0.0, min_duration_off=0.0)
        transverse.uri = baseline.uri
        transverse = transverse.rename_labels(mapping={label: f"SPEAKER_{int(label):02d}" for label in transverse.labels()})
        if _activity_profile(baseline) != _activity_profile(transverse):
            raise RuntimeError("continuous speaker activity changed during reconstruction")
        if len(transverse.labels()) != num_speakers:
            return DiarizationComparison(baseline, baseline, shared_ms, baseline_ms,
                                         (perf_counter() - custom_started) * 1000, result.iterations,
                                         "insufficient active identities after frame reconstruction",
                                         v2_fallback_reason=v2_fallback)
        first_speaker = _first_supported_speaker(discrete, mask, hard, confirmed)
        if first_speaker is None:
            return DiarizationComparison(baseline, baseline, shared_ms, baseline_ms,
                                         (perf_counter() - custom_started) * 1000, result.iterations,
                                         "no reconstructed speech with a supported identity",
                                         v2_fallback_reason=v2_fallback)
        return DiarizationComparison(baseline, transverse, shared_ms, baseline_ms,
                                     (perf_counter() - custom_started) * 1000, result.iterations,
                                     transverse_first_speaker=first_speaker, v2_fallback_reason=v2_fallback)

    def diarize(self, audio_path: str, weights: Mapping[str, float] | None = None,
                semantic_roles: bool = False, transcript: Mapping[str, Any] | None = None,
                semantic_weight: float = 1.0,
                short_turn_threshold_sec: float = DEFAULT_SHORT_TURN_THRESHOLD_SEC,
                turn_merge_gap_sec: float = DEFAULT_TURN_MERGE_GAP_SEC,
                *, recording_context: str = "full") -> dict[str, Any]:
        validate_recording_context(recording_context)
        result = self.compare(audio_path)
        segments = annotation_segments(result.transverse)
        semantic_result = None
        transcription_ms = 0.0
        use_semantics = semantic_roles and len({segment.speaker for segment in segments}) >= 2
        if use_semantics and transcript is None:
            from speech_service.asr.whisper import WhisperLargeV2

            started = perf_counter()
            transcript = WhisperLargeV2().transcribe(audio_path, word_timestamps=True)
            transcription_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        if use_semantics:
            from speech_service.roles.semantic_role_model import assign_semantic_roles

            semantic_result = assign_semantic_roles(
                segments, transcript, weights, semantic_weight, short_turn_threshold_sec=short_turn_threshold_sec,
                turn_merge_gap_sec=turn_merge_gap_sec, recording_context=recording_context,
            )
            roles = semantic_result["roles"]
        else:
            roles = role_mapping(segments, weights, short_turn_threshold_sec, turn_merge_gap_sec,
                                 first_speaker=result.transverse_first_speaker, recording_context=recording_context)
        role_ms = (perf_counter() - started) * 1000
        baseline_speakers = len(result.baseline.labels())
        output = {
            "num_speakers": self.num_speakers if self.num_speakers is not None else baseline_speakers,
            "requested_num_speakers": self.num_speakers,
            "speaker_count_mode": "automatic" if self.num_speakers is None else "fixed",
            "baseline_detected_speakers": baseline_speakers,
            "detected_speakers": len({segment.speaker for segment in segments}),
            "segments": [s.__dict__ for s in segments],
            "roles": roles,
            "recording_context": recording_context,
            "short_turn_threshold_sec": short_turn_threshold_sec,
            "turn_merge_gap_sec": turn_merge_gap_sec,
            "iterations": result.iterations,
            "clustering_version": ("pyannote" if result.fallback_reason else
                                   "v2" if self.v2 is not None and not result.v2_fallback_reason else "v1"),
            "v2_fallback_reason": result.v2_fallback_reason,
            "fallback_reason": result.fallback_reason,
            "first_supported_speaker": result.transverse_first_speaker,
            "timing_ms": {
                "segmentation_embeddings": result.shared_inference_ms,
                "clustering": result.transverse_clustering_ms,
                "role_assignment": role_ms,
                "pipeline": result.shared_inference_ms + result.baseline_clustering_ms + result.transverse_clustering_ms + transcription_ms + role_ms,
            },
        }
        if semantic_result is not None:
            output["effective_role_weights"] = semantic_result["effective_role_weights"]
        elif len(roles) >= 2 and (weights is not None or len(roles) > 2):
            structural_weights = weights if weights is not None else dict.fromkeys(FEATURE_DIRECTIONS, 1.0)
            output["effective_role_weights"] = effective_role_weights(structural_weights, recording_context)
        if semantic_roles:
            output["timing_ms"]["transcription"] = transcription_ms
            output["semantic_role_analysis"] = semantic_result
        return output
