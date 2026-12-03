"""Local speech-to-text (Whisper) using `faster-whisper`.

Why `faster-whisper`:
It uses PyAV (`av`) to decode browser-recorded `.webm`/`.wav`/`.ogg`/`.m4a`
audio natively in Python without requiring a separate system `ffmpeg` binary.
"""

from __future__ import annotations

import base64
import importlib.util
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from app.config import settings
from rag.llm import GeminiProvider, LLMError, _sanitize_error_text


class VoiceSTTError(RuntimeError):
    """Raised when local or cloud speech transcription fails."""


class VoiceSTTUnavailableError(VoiceSTTError):
    """Raised when neither local Whisper nor a cloud STT provider is configured."""


_MIME_BY_SUFFIX: dict[str, str] = {
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".flac": "audio/flac",
}


def _resolve_audio_mime_type(suffix: str, mime_type: str | None) -> str:
    if mime_type:
        base = mime_type.split(";")[0].strip().lower()
        if base.startswith("audio/"):
            return base
    return _MIME_BY_SUFFIX.get(suffix.lower(), "audio/webm")


def is_stt_available() -> bool:
    """Return True if local `faster-whisper` or free cloud STT (`groq` / `gemini`) is ready."""
    if importlib.util.find_spec("faster_whisper") is not None:
        return True
    return bool(settings.groq_api_key.strip() or settings.gemini_api_key.strip())


def _transcribe_with_groq(audio_bytes: bytes, suffix: str, mime_type: str) -> str:
    """Transcribe audio via Groq's free `whisper-large-v3-turbo` endpoint."""
    url = "https://api.groq.com/openai/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {settings.groq_api_key.strip()}"}
    files = {"file": (f"recording{suffix}", audio_bytes, mime_type)}
    data = {"model": "whisper-large-v3-turbo"}
    try:
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            resp = client.post(url, headers=headers, files=files, data=data)
            resp.raise_for_status()
            payload = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise VoiceSTTError(f"Groq speech transcription failed: {_sanitize_error_text(str(exc), settings.groq_api_key)}") from exc

    transcript = str(payload.get("text", "")).strip()
    if not transcript:
        raise VoiceSTTError("No speech detected in the recording. Please try speaking closer to the mic.")
    return transcript


def _transcribe_with_gemini(audio_bytes: bytes, mime_type: str) -> str:
    """Transcribe audio via Gemini multimodal `inlineData` with automatic model failover."""
    model_name = settings.llm_model if settings.llm_provider.strip().lower() == "gemini" else "gemini-flash-latest"
    provider = GeminiProvider(
        model=model_name,
        api_key=settings.gemini_api_key,
        default_temperature=0.0,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
    try:
        transcript = provider.generate_audio_transcript(audio_b64=audio_b64, mime_type=mime_type).strip()
    except LLMError as exc:
        raise VoiceSTTError(str(exc)) from exc

    cleaned_marker = transcript.strip("[](). ").upper()
    if not transcript or cleaned_marker in {"SILENCE", "NO SPEECH", "NONE"}:
        raise VoiceSTTError("No speech detected in the recording. Please try speaking closer to the mic.")
    return transcript


@lru_cache(maxsize=1)
def get_whisper_model() -> Any:
    """Load and cache the configured local Whisper model lazily."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise VoiceSTTUnavailableError(
            "Server Whisper STT is disabled in this lightweight deployment."
        ) from exc

    try:
        return WhisperModel(
            settings.whisper_model_size,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            local_files_only=True,
        )
    except Exception:
        return WhisperModel(
            settings.whisper_model_size,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )


def transcribe_audio_bytes(
    audio_bytes: bytes,
    suffix: str = ".webm",
    mime_type: str | None = None,
) -> str:
    """Transcribe uploaded audio bytes using local Whisper, or Groq/Gemini on lightweight hosts."""
    if not audio_bytes:
        raise VoiceSTTError("Uploaded audio clip is empty.")

    safe_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    resolved_mime = _resolve_audio_mime_type(safe_suffix, mime_type)

    tmp_path: Path | None = None
    try:
        model = get_whisper_model()
        with tempfile.NamedTemporaryFile(suffix=safe_suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = Path(tmp.name)

        segments, _info = model.transcribe(str(tmp_path), vad_filter=True)
        transcript = " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
        if not transcript:
            raise VoiceSTTError("No speech detected in the recording. Please try speaking closer to the mic.")
        return transcript
    except VoiceSTTUnavailableError:
        if settings.groq_api_key.strip():
            return _transcribe_with_groq(audio_bytes, safe_suffix, resolved_mime)
        if settings.gemini_api_key.strip():
            return _transcribe_with_gemini(audio_bytes, resolved_mime)
        raise
    except VoiceSTTError:
        raise
    except Exception as exc:
        raise VoiceSTTError(f"Speech transcription failed: {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
