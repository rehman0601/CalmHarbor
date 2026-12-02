"""Local speech-to-text (Whisper) using `faster-whisper`.

Why `faster-whisper`:
It uses PyAV (`av`) to decode browser-recorded `.webm`/`.wav`/`.ogg`/`.m4a`
audio natively in Python without requiring a separate system `ffmpeg` binary.
"""

from __future__ import annotations

import importlib.util
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import settings


class VoiceSTTError(RuntimeError):
    """Raised when local speech transcription fails."""


class VoiceSTTUnavailableError(VoiceSTTError):
    """Raised when `faster-whisper` is omitted in a lightweight runtime."""


def is_stt_available() -> bool:
    """Return True if `faster-whisper` is importable in the current environment."""
    return importlib.util.find_spec("faster_whisper") is not None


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


def transcribe_audio_bytes(audio_bytes: bytes, suffix: str = ".webm") -> str:
    """Transcribe raw uploaded audio bytes to text using local Whisper."""
    if not audio_bytes:
        raise VoiceSTTError("Uploaded audio clip is empty.")

    safe_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=safe_suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = Path(tmp.name)

        model = get_whisper_model()
        segments, _info = model.transcribe(str(tmp_path), vad_filter=True)
        transcript = " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
        if not transcript:
            raise VoiceSTTError("No speech detected in the recording. Please try speaking closer to the mic.")
        return transcript
    except VoiceSTTError:
        raise
    except Exception as exc:
        raise VoiceSTTError(f"Speech transcription failed: {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
