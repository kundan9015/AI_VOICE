from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import settings
from app.core.logger import configure_logging

configure_logging()

app = FastAPI(title=settings.app.name, version=settings.app.version, description="Transformer end-to-end voicebot")
app.include_router(router)
WEB_DIR = Path(__file__).resolve().parent / "web"
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
def root():
    index_file = WEB_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "AI Voice Bot API running"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
