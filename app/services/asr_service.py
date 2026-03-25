from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import pipeline

from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)


class ASRService:
    def __init__(self) -> None:
        self.pipe = pipeline(
            task="automatic-speech-recognition",
            model=settings.model.asr_model_name,
            device=0 if torch.cuda.is_available() else -1,
        )

    def transcribe(self, audio_path: Path) -> dict[str, str | None]:
        try:
            audio, sr = librosa.load(str(audio_path), sr=settings.audio.input_sample_rate, mono=True)
            if not isinstance(audio, np.ndarray) or audio.size == 0:
                raise ValueError("Invalid audio")
            out = self.pipe({"array": audio, "sampling_rate": sr}, return_timestamps=False)
            return {"transcript": (out.get("text") or "").strip(), "language": out.get("language")}
        except Exception as exc:
            logger.exception("ASR failed: %s", exc)
            raise RuntimeError("Failed to transcribe audio") from exc
