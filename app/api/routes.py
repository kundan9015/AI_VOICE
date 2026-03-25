from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import BASE_DIR, settings
from app.core.container import container
from app.schemas.requests import GenerateResponseRequest, PredictIntentRequest, SynthesizeRequest
from app.schemas.responses import (
    GenerateResponseOutput,
    IntentPredictionResponse,
    SynthesizeResponse,
    TranscribeResponse,
    VoiceBotResponse,
)
from app.services.file_utils import make_output_file, save_upload

router = APIRouter(tags=["voicebot"])

asr_service = container.asr_service
intent_service = container.intent_service
response_service = container.response_service
tts_service = container.tts_service
voicebot_service = container.voicebot_service
audio_dir = BASE_DIR / settings.paths.temp_dir


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(file: UploadFile = File(...)) -> TranscribeResponse:
    try:
        path = save_upload(file, "transcribe")
        return TranscribeResponse(**asr_service.transcribe(path))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Transcription failed") from exc


@router.post("/predict-intent", response_model=IntentPredictionResponse)
async def predict_intent(payload: PredictIntentRequest) -> IntentPredictionResponse:
    return IntentPredictionResponse(**intent_service.predict(payload.text))


@router.post("/generate-response", response_model=GenerateResponseOutput)
async def generate_response(payload: GenerateResponseRequest) -> GenerateResponseOutput:
    intent = payload.intent or intent_service.predict(payload.text)["intent"]
    text = response_service.generate(intent, payload.text)
    return GenerateResponseOutput(response_text=text, intent=intent)


@router.post("/synthesize", response_model=SynthesizeResponse)
async def synthesize(payload: SynthesizeRequest) -> SynthesizeResponse:
    try:
        out = make_output_file("tts", "mp3")
        tts_service.synthesize(payload.text, out, speaking_rate=payload.speaking_rate)
        return SynthesizeResponse(audio_file=str(out))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Synthesis failed") from exc


@router.post("/voicebot", response_model=VoiceBotResponse)
async def voicebot(file: UploadFile = File(...), speaking_rate: float = 1.0) -> VoiceBotResponse:
    try:
        inp = save_upload(file, "voicebot_input")
        out = make_output_file("voicebot_output", "mp3")
        result = voicebot_service.run(inp, out, speaking_rate=speaking_rate)
        return VoiceBotResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Voicebot failed") from exc


@router.get("/audio/{name}")
async def get_audio(name: str) -> FileResponse:
    file_path = audio_dir / name
    if not file_path.exists() or file_path.suffix.lower() != ".mp3":
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(path=file_path, media_type="audio/mpeg", filename=name)
