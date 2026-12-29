from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class Pyannote31Diarizer:
    """Thin adapter around pyannote/speaker-diarization-3.1.

    pyannote.audio 3.1.1 supports the fixed num_speakers parameter for this pipeline.
    """

    def __init__(
        self,
        model_id: str = "pyannote/speaker-diarization-3.1",
        num_speakers: int | None = None,
        hf_token: str | None = None,
    ) -> None:
        from pyannote.audio import Pipeline

        self.num_speakers = int(num_speakers) if num_speakers is not None else None
        if self.num_speakers is not None and self.num_speakers < 1:
            raise ValueError("num_speakers must be positive")
        token = hf_token or os.getenv("HF_TOKEN")
        self.pipeline = Pipeline.from_pretrained(model_id, use_auth_token=token)
        if self.pipeline is None:
            raise RuntimeError("could not load the pyannote model; check HF_TOKEN and model access")

    def __call__(self, audio_path: str | Path, hook: Any | None = None):
        if self.num_speakers is None:
            return self.pipeline(str(audio_path), hook=hook)
        return self.pipeline(str(audio_path), num_speakers=self.num_speakers, hook=hook)
