from __future__ import annotations

from pathlib import Path

from app.services.asr_service import ASRService
from app.services.intent_service import IntentService
from app.services.response_service import ResponseService
from app.services.tts_service import TTSService


class VoiceBotService:
    def __init__(
        self,
        asr: ASRService | None = None,
        intent: IntentService | None = None,
        response: ResponseService | None = None,
        tts: TTSService | None = None,
    ) -> None:
        self.asr = asr or ASRService()
        self.intent = intent or IntentService()
        self.response = response or ResponseService()
        self.tts = tts or TTSService()

    def run(self, audio_path: Path, output_path: Path, speaking_rate: float = 1.0) -> dict[str, object]:
        trans = self.asr.transcribe(audio_path)
        text = str(trans.get("transcript", "")).strip()
        if not text:
            fallback = self.response.unclear_audio_response()
            self.tts.synthesize(fallback, output_path, speaking_rate=speaking_rate)
            return {
                "transcript": "",
                "intent": "unknown",
                "confidence": 0.0,
                "response_text": fallback,
                "audio_file": str(output_path),
            }

        pred = self.intent.predict(text)
        resp = self.response.generate(str(pred["intent"]), text)
        self.tts.synthesize(resp, output_path, speaking_rate=speaking_rate)
        return {
            "transcript": text,
            "intent": pred["intent"],
            "confidence": pred["confidence"],
            "response_text": resp,
            "audio_file": str(output_path),
        }
