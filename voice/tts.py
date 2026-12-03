"""Portable text-to-speech synthesis behind a swappable provider interface.

Supported `TTS_PROVIDER` values:
- `macos_say`: macOS built-in `/usr/bin/say` + `/usr/bin/afconvert` (zero dependencies)
- `espeak`: Linux/cross-platform `espeak-ng` or `espeak` CLI outputting WAV
- `piper`: Local neural ONNX Piper CLI (`PIPER_MODEL_PATH` required)
- `openai`: Online OpenAI `/v1/audio/speech` REST API (`OPENAI_API_KEY` required)
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

import httpx

from app.config import settings


class VoiceTTSError(RuntimeError):
    """Raised when speech synthesis fails or is misconfigured."""


def clean_text_for_speech(text: str) -> str:
    """Strip markdown formatting and shorten noisy brackets before speaking."""
    cleaned = re.sub(r"[*_`#>]+", " ", text)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _synthesize_macos_say(text: str) -> bytes:
    """Render speech to WAV bytes using macOS `say` + `afconvert`."""
    with tempfile.TemporaryDirectory() as tmpdir:
        aiff_path = Path(tmpdir) / "speech.aiff"
        wav_path = Path(tmpdir) / "speech.wav"

        say_cmd = ["/usr/bin/say", "-r", str(settings.tts_rate), "-o", str(aiff_path)]
        if settings.tts_voice.strip():
            say_cmd.extend(["-v", settings.tts_voice.strip()])
        say_cmd.append(text)

        try:
            say_proc = subprocess.run(say_cmd, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            raise VoiceTTSError(f"macOS speech synthesis failed to launch: {exc}") from exc

        if say_proc.returncode != 0 or not aiff_path.exists():
            raise VoiceTTSError(f"macOS `say` failed: {say_proc.stderr.strip() or 'unknown error'}")

        convert_cmd = [
            "/usr/bin/afconvert",
            "-f",
            "WAVE",
            "-d",
            "LEI16@22050",
            str(aiff_path),
            str(wav_path),
        ]
        try:
            conv_proc = subprocess.run(convert_cmd, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            raise VoiceTTSError(f"Audio conversion failed: {exc}") from exc

        if conv_proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size <= 4096:
            raise VoiceTTSError("Local TTS produced empty audio output.")

        return wav_path.read_bytes()


def _synthesize_espeak(text: str) -> bytes:
    """Render WAV speech using cross-platform `espeak-ng` or `espeak` CLI."""
    binary = shutil.which("espeak-ng") or shutil.which("espeak")
    if not binary:
        raise VoiceTTSError("espeak-ng / espeak binary not found on PATH.")

    cmd = [binary, "--stdout", "-s", str(settings.tts_rate)]
    if settings.tts_voice.strip():
        cmd.extend(["-v", settings.tts_voice.strip()])
    cmd.append(text)

    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise VoiceTTSError(f"espeak synthesis failed: {exc}") from exc

    if proc.returncode != 0 or len(proc.stdout) <= 44:
        raise VoiceTTSError("espeak produced empty audio output.")
    return proc.stdout


def _synthesize_piper(text: str) -> bytes:
    """Render WAV speech using local Piper neural TTS CLI."""
    binary = shutil.which("piper")
    if not binary:
        raise VoiceTTSError("`piper` binary not found on PATH.")
    model_path = settings.piper_model_path.strip()
    if not model_path or not Path(model_path).exists():
        raise VoiceTTSError("PIPER_MODEL_PATH is missing or does not exist.")

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "speech.wav"
        cmd = [binary, "--model", model_path, "--output_file", str(wav_path)]
        try:
            proc = subprocess.run(cmd, input=text, text=True, capture_output=True, timeout=45)
        except (OSError, subprocess.SubprocessError) as exc:
            raise VoiceTTSError(f"Piper synthesis failed: {exc}") from exc

        if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size <= 44:
            raise VoiceTTSError(f"Piper failed: {proc.stderr.strip() or 'empty output'}")
        return wav_path.read_bytes()


def _synthesize_openai(text: str) -> bytes:
    """Render WAV speech using OpenAI `/v1/audio/speech` API."""
    if not settings.openai_api_key.strip():
        raise VoiceTTSError("OPENAI_API_KEY is missing in .env.")
    url = f"{settings.openai_base_url.rstrip('/')}/audio/speech"
    payload = {
        "model": "tts-1",
        "voice": settings.tts_voice.strip() or "alloy",
        "input": text,
        "response_format": "wav",
    }
    headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
    try:
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            return resp.content
    except httpx.HTTPError as exc:
        raise VoiceTTSError(f"OpenAI TTS request failed: {exc}") from exc


_TTS_PROVIDERS: dict[str, Callable[[str], bytes]] = {
    "macos_say": _synthesize_macos_say,
    "espeak": _synthesize_espeak,
    "piper": _synthesize_piper,
    "openai": _synthesize_openai,
}


def _resolve_auto_provider() -> str:
    """Pick the best zero-cost local TTS backend for the current OS."""
    if sys.platform == "darwin" and Path("/usr/bin/say").exists():
        return "macos_say"
    if shutil.which("piper") and settings.piper_model_path.strip():
        return "piper"
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return "espeak"
    raise VoiceTTSError(
        "No local TTS binary found on this host (expected macOS `say`, `espeak-ng`, or `piper`)."
    )


def is_tts_available() -> bool:
    """Return True if a server-side TTS provider is available on this host."""
    provider = settings.tts_provider.strip().lower()
    if provider == "auto":
        try:
            _resolve_auto_provider()
            return True
        except VoiceTTSError:
            return False
    if provider == "macos_say":
        return sys.platform == "darwin" and Path("/usr/bin/say").exists()
    if provider == "piper":
        return bool(shutil.which("piper") and settings.piper_model_path.strip() and Path(settings.piper_model_path).exists())
    if provider == "espeak":
        return bool(shutil.which("espeak-ng") or shutil.which("espeak"))
    if provider == "openai":
        return bool(settings.openai_api_key.strip())
    return False


def synthesize_speech(text: str) -> bytes:
    """Convert `text` into WAV audio bytes using the configured `TTS_PROVIDER`."""
    spoken = clean_text_for_speech(text)
    if not spoken:
        raise VoiceTTSError("Cannot synthesize empty text.")

    provider = settings.tts_provider.strip().lower()
    if provider == "auto":
        provider = _resolve_auto_provider()
    handler = _TTS_PROVIDERS.get(provider)
    if handler is None:
        supported = ", ".join(sorted(["auto", *_TTS_PROVIDERS]))
        raise VoiceTTSError(f"Unsupported TTS_PROVIDER '{provider}'. Supported: {supported}")
    return handler(spoken)
