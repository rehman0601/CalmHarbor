"""Voice endpoints for local Whisper STT transcription and portable TTS playback."""

from __future__ import annotations

from pathlib import Path
import inspect

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status

from app.config import settings
from app.rate_limit import rate_limit_dependency
from app.schemas import SpeakRequest
from voice.stt import VoiceSTTError, VoiceSTTUnavailableError, transcribe_audio_bytes
from voice.tts import VoiceTTSError, synthesize_speech

router = APIRouter(prefix="/api/voice", tags=["voice"])
_voice_rate_limit = rate_limit_dependency("voice", max_requests=20, window_seconds=60)


async def _read_limited_bytes(upload: UploadFile, max_mb: int) -> bytes:
    limit_bytes = max_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > limit_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Audio upload exceeds {max_mb} MB limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("/transcribe", dependencies=[Depends(_voice_rate_limit)])
async def transcribe_voice(audio: UploadFile = File(...)) -> dict[str, str]:
    """Transcribe an uploaded voice clip using local Whisper."""
    audio_bytes = await _read_limited_bytes(audio, settings.max_audio_upload_mb)
    suffix = Path(audio.filename or "recording.webm").suffix or ".webm"
    try:
        kwargs: dict[str, object] = {"suffix": suffix}
        if "mime_type" in inspect.signature(transcribe_audio_bytes).parameters:
            kwargs["mime_type"] = audio.content_type
        transcript = transcribe_audio_bytes(audio_bytes, **kwargs)  # type: ignore[arg-type]
    except VoiceSTTUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except VoiceSTTError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"text": transcript}


@router.post("/speak", dependencies=[Depends(_voice_rate_limit)])
def speak_text(payload: SpeakRequest) -> Response:
    """Synthesize reply text into WAV audio using the configured TTS provider."""
    try:
        wav_bytes = synthesize_speech(payload.text)
    except VoiceTTSError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return Response(content=wav_bytes, media_type="audio/wav")
