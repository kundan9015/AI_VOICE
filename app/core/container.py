from __future__ import annotations

from app.services.asr_service import ASRService
from app.services.intent_service import IntentService
from app.services.response_service import ResponseService
from app.services.tts_service import TTSService
from app.services.voicebot_service import VoiceBotService


class ServiceContainer:
    def __init__(self) -> None:
        self.asr_service = ASRService()
        self.intent_service = IntentService()
        self.response_service = ResponseService()
        self.tts_service = TTSService()
        self.voicebot_service = VoiceBotService(
            asr=self.asr_service,
            intent=self.intent_service,
            response=self.response_service,
            tts=self.tts_service,
        )


container = ServiceContainer()
