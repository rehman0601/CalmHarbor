"""FastAPI application entrypoint serving chat, voice, admin APIs, and static pages."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from admin.routes_admin import router as admin_router
from app.config import BASE_DIR, settings
from app.database import init_db_and_seed
from app.routes_chat import router as chat_router
from app.routes_voice import router as voice_router
from ingestion.indexer import use_lite_backend
from voice.stt import is_stt_available
from voice.tts import is_tts_available

STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema and seed default categories/settings/admin user."""
    init_db_and_seed()
    yield


app = FastAPI(
    title="QuietHarbor: Psychology Support Assistant",
    description="Category-based psychology support assistant with safety checks, RAG, general AI fallback, voice I/O, and admin panel.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(chat_router)
app.include_router(voice_router)
app.include_router(admin_router)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def _static_revalidation_headers(request: Request, call_next):
    """Ensure browsers revalidate static JS/CSS across deploys instead of caching stale code."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Basic health endpoint confirming service, provider, and backend capabilities."""
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "vector_backend": "lite" if use_lite_backend() else "chroma",
        "stt_available": is_stt_available(),
        "tts_available": is_tts_available(),
    }


@app.get("/", include_in_schema=False)
def serve_chat_page() -> FileResponse:
    """Serve the public chat interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/admin", include_in_schema=False)
@app.get("/admin/login", include_in_schema=False)
def serve_admin_login() -> FileResponse:
    """Serve the admin login page."""
    return FileResponse(STATIC_DIR / "admin" / "login.html")


@app.get("/admin/dashboard", include_in_schema=False)
def serve_admin_dashboard() -> FileResponse:
    """Serve the admin dashboard page."""
    return FileResponse(STATIC_DIR / "admin" / "dashboard.html")
