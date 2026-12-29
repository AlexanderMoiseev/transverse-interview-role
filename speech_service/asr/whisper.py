from __future__ import annotations

from pathlib import Path
from typing import Any


class WhisperLargeV2:
    def __init__(self, device: str | None = None) -> None:
        import whisper

        kwargs = {} if device is None else {"device": device}
        self.model = whisper.load_model("large-v2", **kwargs)

    def transcribe(
        self,
        audio_path: str | Path,
        language: str = "en",
        beam_size: int = 5,
        temperature: float = 0.0,
        word_timestamps: bool = False,
    ) -> dict[str, Any]:
        return self.model.transcribe(
            str(audio_path),
            language=language,
            beam_size=beam_size,
            temperature=temperature,
            word_timestamps=word_timestamps,
        )
