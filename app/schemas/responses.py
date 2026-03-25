from pydantic import BaseModel


class TranscribeResponse(BaseModel):
    transcript: str
    language: str | None = None


class IntentPredictionResponse(BaseModel):
    intent: str
    confidence: float
    scores: dict[str, float]


class GenerateResponseOutput(BaseModel):
    response_text: str
    intent: str


class SynthesizeResponse(BaseModel):
    audio_file: str
    content_type: str = "audio/mpeg"


class VoiceBotResponse(BaseModel):
    transcript: str
    intent: str
    confidence: float
    response_text: str
    audio_file: str
