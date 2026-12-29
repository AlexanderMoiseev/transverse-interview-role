from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np


@dataclass
class PyannoteArtifactCollector:
    """Capture the final, materialized 3.1.1 artifacts (including its frame count)."""

    artifacts: dict[str, Any] = field(default_factory=dict)
    completed_at: dict[str, float] = field(default_factory=dict)

    def __call__(self, step_name: str, artifact: Any, **kwargs: Any) -> None:
        # Progress callbacks expose individual embedding batches rather than the full tensor.
        if artifact is None or (step_name == "embeddings" and np.ndim(artifact) != 3):
            return
        self.artifacts[step_name] = artifact
        self.completed_at[step_name] = perf_counter()

    @property
    def segmentations(self) -> Any:
        return self.artifacts.get("segmentation")

    @property
    def embeddings(self) -> Any:
        return self.artifacts.get("embeddings")
