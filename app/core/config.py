from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = BASE_DIR / "configs" / "settings.yaml"


class AppConfig(BaseModel):
    name: str = "AI Voice Bot"
    version: str = "1.0.0"
    log_level: str = "INFO"


class ModelConfig(BaseModel):
    asr_model_name: str = "openai/whisper-tiny.en"
    intent_model_dir: str = "artifacts/models/intent_model"
    intent_base_model: str = "distilbert-base-uncased"
    response_model_name: str = "google/flan-t5-small"


class AudioConfig(BaseModel):
    input_sample_rate: int = 16000


class PathConfig(BaseModel):
    temp_dir: str = "artifacts/tmp"
    metrics_dir: str = "artifacts/metrics"


class Settings(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    paths: PathConfig = Field(default_factory=PathConfig)


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_settings(path: Path | None = None) -> Settings:
    config_path = path or DEFAULT_CONFIG_PATH
    defaults = Settings().model_dump()
    if not config_path.exists():
        settings = Settings(**defaults)
    else:
        with config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        settings = Settings(**_deep_update(defaults, raw))

    (BASE_DIR / settings.paths.temp_dir).mkdir(parents=True, exist_ok=True)
    (BASE_DIR / settings.paths.metrics_dir).mkdir(parents=True, exist_ok=True)
    return settings


settings = load_settings()
