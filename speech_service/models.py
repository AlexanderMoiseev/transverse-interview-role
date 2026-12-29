from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SpeechSegment:
    start: float
    end: float
    speaker: str | None = None
    local_track: str | None = None
    overlap: bool = False

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class SegmentEmbedding:
    start: float
    end: float
    embedding: np.ndarray
    local_track: str | None = None
    overlap: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class ClusteredSegment:
    start: float
    end: float
    speaker: str
    local_track: str | None = None
    overlap: bool = False

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)
