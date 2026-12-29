from __future__ import annotations

from collections.abc import Sequence

from speech_service.models import ClusteredSegment


def assign_first_speaker_roles(segments: Sequence[ClusteredSegment], *,
                               first_speaker: str | None = None) -> dict[str, str]:
    """Assign the interviewer role to the first speaker and the candidate role to the other."""
    if not segments:
        raise ValueError("cannot assign roles to an empty session")

    labels = sorted({s.speaker for s in segments})
    if len(labels) != 2:
        raise ValueError(f"expected exactly two global speakers, got {labels}")

    if first_speaker is not None and first_speaker not in labels:
        raise ValueError(f"first speaker {first_speaker!r} is absent from the diarization")
    earliest = first_speaker if first_speaker is not None else min(segments, key=lambda s: (s.start, s.end)).speaker
    other = labels[0] if labels[1] == earliest else labels[1]
    return {earliest: "interviewer", other: "candidate"}
