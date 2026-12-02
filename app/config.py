"""Centralized application configuration loaded from `.env` and `config/helplines.json`.

Keeping settings in one typed module avoids scattered `os.getenv()` calls and
ensures standalone CLI scripts (Stages 2, 3, and 7) and FastAPI (Stages 4-6)
resolve paths and defaults identically regardless of current working directory.
"""

from __future__ import annotations

import json
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Root of the repository (`project1/`), used to anchor relative paths cleanly.
BASE_DIR = Path(__file__).resolve().parent.parent

# Default situation/cause categories required at initial setup.
# Admin panel users can create, rename, or delete categories later in SQLite.
DEFAULT_CATEGORIES: list[str] = [
    "Heartbreak / relationship breakup",
    "Grief and loss",
    "Academic / exam pressure",
    "Loneliness and isolation",
]

# Default system prompt enforcing safety, empathy, and strict grounding rules.
DEFAULT_SYSTEM_PROMPT: str = (
    "You are a warm, compassionate psychology support assistant.\n"
    "Follow these rules in every response:\n"
    "1. Acknowledge and validate the person's feelings warmly first, then offer practical, grounded guidance.\n"
    "2. Never diagnose any mental health condition, and never recommend or mention specific medications or dosages.\n"
    "3. Always remind the user that this chatbot is not a substitute for a licensed mental health professional, "
    "and encourage seeking professional support when appropriate.\n"
    "4. When answering from verified document context, use ONLY the provided context. If the context does not "
    "answer the question, state that clearly instead of guessing.\n"
    "5. Never invent facts, statistics, or document sources."
)


class Settings(BaseSettings):
    """Typed environment settings with safe defaults for local development."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM provider settings ---
    llm_provider: str = Field(default="ollama")
    llm_model: str = Field(default="llama3.2")
    llm_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)

    # --- Local & online provider endpoints / credentials ---
    ollama_base_url: str = Field(default="http://localhost:11434")
    openai_api_key: str = Field(default="")
    openai_base_url: str = Field(default="https://api.openai.com/v1")
    gemini_api_key: str = Field(default="")
    anthropic_api_key: str = Field(default="")
    groq_api_key: str = Field(default="")
    openrouter_api_key: str = Field(default="")

    # --- Embeddings & Vector Store (ChromaDB or Lightweight JSON) ---------------
    embedding_provider: str = Field(default="auto")  # auto | local | gemini | bm25
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    vector_backend: str = Field(default="auto")      # auto | chroma | lite
    chroma_persist_dir: str = Field(default="data/chroma_db")
    chroma_collection_name: str = Field(default="psych_support_docs")

    # --- Chunking & retrieval ---
    # Why 220 tokens (with 30 overlap): all-MiniLM-L6-v2 silently truncates beyond
    # 256 tokens; keeping chunks around 220 tokens preserves full semantic fidelity.
    chunk_size_tokens: int = Field(default=220, ge=50, le=1000)
    chunk_overlap_tokens: int = Field(default=30, ge=0, le=250)
    top_k_results: int = Field(default=4, ge=1, le=20)
    default_similarity_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    default_fallback_enabled: bool = Field(default=True)

    # --- Storage & config paths ---
    database_url: str = Field(default="sqlite:///data/app.db")
    documents_dir: str = Field(default="data/documents")
    helplines_config_path: str = Field(default="config/helplines.json")

    # --- Admin auth & security ---
    secret_key: str = Field(default="replace-with-a-long-random-secret-key")
    admin_username: str = Field(default="admin")
    admin_password: str = Field(default="replace-with-a-strong-password")
    session_expire_hours: int = Field(default=24, ge=1)
    cookie_secure: bool = Field(default=False)
    rate_limit_enabled: bool = Field(default=True)
    max_document_upload_mb: int = Field(default=10, ge=1, le=100)
    max_audio_upload_mb: int = Field(default=15, ge=1, le=100)

    # --- Server ---
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000, ge=1, le=65535)

    # --- Voice (Local Whisper STT + Portable TTS) ---
    stt_provider: str = Field(default="faster_whisper")
    whisper_model_size: str = Field(default="base")
    whisper_device: str = Field(default="cpu")
    whisper_compute_type: str = Field(default="int8")
    tts_provider: str = Field(default="auto")
    tts_voice: str = Field(default="")
    tts_rate: int = Field(default=185, ge=80, le=350)
    piper_model_path: str = Field(default="")

    # Internal marker when SECRET_KEY had to be generated at runtime
    secret_key_was_placeholder: bool = Field(default=False, exclude=True)

    @model_validator(mode="after")
    def _harden_placeholder_secret(self) -> "Settings":
        """Avoid signing cookies with the public template string on cloud hosts."""
        if not self.secret_key or self.secret_key.startswith("replace-with-"):
            self.secret_key = secrets.token_hex(32)
            self.secret_key_was_placeholder = True
        return self

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve relative paths against the repository root (`BASE_DIR`)."""
        path = Path(raw_path)
        return path if path.is_absolute() else (BASE_DIR / path)

    @property
    def chroma_path(self) -> Path:
        return self.resolve_path(self.chroma_persist_dir)

    @property
    def documents_path(self) -> Path:
        return self.resolve_path(self.documents_dir)

    @property
    def helplines_path(self) -> Path:
        return self.resolve_path(self.helplines_config_path)

    @property
    def resolved_database_url(self) -> str:
        """Ensure relative SQLite URLs resolve relative to `BASE_DIR`."""
        prefix = "sqlite:///"
        if self.database_url.startswith(prefix):
            db_part = self.database_url[len(prefix) :]
            if db_part and db_part != ":memory:" and not db_part.startswith("/"):
                return f"{prefix}{self.resolve_path(db_part)}"
        return self.database_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached `Settings` instance."""
    return Settings()


def load_helplines_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load crisis helpline text and placeholder entries from JSON config.

    Why separate from code: allows non-developer updates and keeps placeholder
    warnings explicit without hardcoding unverified phone numbers in Python.
    """
    path = config_path or get_settings().helplines_path
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def format_helplines_text(config: dict[str, Any] | None = None) -> str:
    """Render the helpline JSON config into a readable multiline crisis response."""
    data = config or load_helplines_config()
    lines: list[str] = [data.get("supportive_message", "").strip(), ""]

    for item in data.get("helplines", []):
        label = item.get("label", "Support Resource")
        contact = item.get("contact", "")
        availability = item.get("availability", "")
        region = item.get("region", "")
        details = " | ".join(part for part in (contact, availability, region) if part)
        lines.append(f"- {label}: {details}" if details else f"- {label}")

    reminder = data.get("professional_reminder", "").strip()
    if reminder:
        lines.extend(["", reminder])

    return "\n".join(lines).strip()


settings = get_settings()
