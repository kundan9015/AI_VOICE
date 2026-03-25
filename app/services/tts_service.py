from __future__ import annotations

from pathlib import Path

from gtts import gTTS


class TTSService:
    def synthesize(self, text: str, output_path: Path, speaking_rate: float = 1.0) -> Path:
        if not text.strip():
            raise ValueError("Empty text")
        tts = gTTS(text=text, lang="en", slow=False)
        tts.save(str(output_path))
        return output_path
