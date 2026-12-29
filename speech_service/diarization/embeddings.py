from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np

from speech_service.models import SegmentEmbedding, SpeechSegment


class PyannoteEmbeddingExtractor:
    """Extract one speaker embedding per supplied speech segment.

    This adapter uses the public pyannote.audio Model/Inference API. It
    supports clustering of explicit segment lists. Comparisons between
    clustering methods use the shared WeSpeaker `embeddings` artifact from
    the diarization pipeline.
    """

    def __init__(
        self,
        model_id: str = "pyannote/embedding",
        hf_token: str | None = None,
    ) -> None:
        from pyannote.audio import Inference, Model

        token = hf_token or os.getenv("HF_TOKEN")
        model = Model.from_pretrained(model_id, use_auth_token=token)
        self.inference = Inference(model, window="whole")

    def extract(
        self, audio_path: str | Path, segments: Iterable[SpeechSegment]
    ) -> list[SegmentEmbedding]:
        from pyannote.core import Segment

        output: list[SegmentEmbedding] = []
        for item in segments:
            vector = self.inference.crop(
                str(audio_path), Segment(item.start, item.end)
            )
            vector = np.asarray(vector, dtype=np.float64).reshape(-1)
            output.append(
                SegmentEmbedding(
                    start=item.start,
                    end=item.end,
                    embedding=vector,
                    local_track=item.local_track,
                    overlap=item.overlap,
                )
            )
        return output
