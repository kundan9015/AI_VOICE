from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.core.config import BASE_DIR, settings


def ensure_wav(filename: str) -> None:
    if not filename.lower().endswith(".wav"):
        raise ValueError("Only WAV input is supported")


def save_upload(file: UploadFile, prefix: str) -> Path:
    ensure_wav(file.filename or "")
    out_dir = BASE_DIR / settings.paths.temp_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{prefix}_{uuid.uuid4().hex}.wav"
    with out.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return out


def make_output_file(prefix: str, ext: str = "mp3") -> Path:
    out_dir = BASE_DIR / settings.paths.temp_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{prefix}_{uuid.uuid4().hex}.{ext}"
