"""Provider-agnostic LLM interface.

All LLM calls in the application go through `BaseLLMProvider.chat()` so
switching between local Ollama (for development/testing) and online APIs
(OpenAI, Gemini, Anthropic) only requires changing `.env` values.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import re
import time
from typing import Any, Iterator

import httpx

from app.config import settings


def _sanitize_error_text(text: str, secret: str = "") -> str:
    """Strip API keys and `?key=...` query params from error strings."""
    cleaned = re.sub(r"([?&]key=)[^&\s'\"]+", r"\1[REDACTED]", text)
    if secret and secret in cleaned:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


class LLMError(RuntimeError):
    """Raised when an LLM provider request fails or is misconfigured."""


class BaseLLMProvider(ABC):
    """Minimal common interface implemented by every LLM backend."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send chat messages (`[{"role": ..., "content": ...}]`) and return text."""

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream response chunks; defaults to yielding one full completion."""
        yield self.chat(messages, temperature=temperature, max_tokens=max_tokens)


class OllamaProvider(BaseLLMProvider):
    """Calls a local Ollama server over its `/api/chat` HTTP endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str,
        default_temperature: float,
        timeout_seconds: float,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.default_temperature = default_temperature
        self.timeout_seconds = timeout_seconds

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        options: dict[str, Any] = {
            "temperature": self.default_temperature if temperature is None else temperature,
        }
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        url = f"{self.base_url}/api/chat"
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Could not connect to local Ollama at {self.base_url}. "
                "Start Ollama (`ollama serve`) or switch LLM_PROVIDER in .env."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed ({url}): {exc}") from exc

        content = (data.get("message") or {}).get("content", "")
        if not content:
            raise LLMError(f"Ollama returned an empty response for model '{self.model}'.")
        return content.strip()

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        options: dict[str, Any] = {
            "temperature": self.default_temperature if temperature is None else temperature,
        }
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": options,
        }
        url = f"{self.base_url}/api/chat"
        emitted = False
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                with client.stream("POST", url, json=payload) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        piece = (chunk.get("message") or {}).get("content", "")
                        if piece:
                            emitted = True
                            yield piece
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Could not connect to local Ollama at {self.base_url}. "
                "Start Ollama (`ollama serve`) or switch LLM_PROVIDER in .env."
            ) from exc
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(f"Ollama streaming failed ({url}): {exc}") from exc

        if not emitted:
            raise LLMError(f"Ollama returned an empty stream for model '{self.model}'.")


class OpenAIProvider(BaseLLMProvider):
    """Calls OpenAI (or any OpenAI-compatible `/v1/chat/completions` endpoint)."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        default_temperature: float,
        timeout_seconds: float,
    ) -> None:
        if not api_key:
            raise LLMError("OPENAI_API_KEY is missing in .env.")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.default_temperature = default_temperature
        self.timeout_seconds = timeout_seconds

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.default_temperature if temperature is None else temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/chat/completions"
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc

        choices = data.get("choices") or []
        content = ((choices[0].get("message") or {}).get("content", "")) if choices else ""
        if not content:
            raise LLMError("OpenAI returned an empty completion.")
        return content.strip()

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.default_temperature if temperature is None else temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/chat/completions"
        emitted = False
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                with client.stream("POST", url, json=payload, headers=headers) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[len("data:") :].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        choices = chunk.get("choices") or []
                        piece = ((choices[0].get("delta") or {}).get("content", "")) if choices else ""
                        if piece:
                            emitted = True
                            yield piece
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(f"OpenAI streaming failed: {exc}") from exc

        if not emitted:
            raise LLMError("OpenAI returned an empty stream.")


class GeminiProvider(BaseLLMProvider):
    """Calls the Google Gemini REST `generateContent` endpoint."""

    _EXCLUDED_MODEL_TOKENS = (
        "tts",
        "image",
        "audio",
        "robotics",
        "embedding",
        "aqa",
        "veo",
        "imagen",
        "computer-use",
        "deep-research",
        "gemini-2.0",
    )

    def __init__(
        self,
        model: str,
        api_key: str,
        default_temperature: float,
        timeout_seconds: float,
    ) -> None:
        if not api_key:
            raise LLMError("GEMINI_API_KEY is missing in .env.")
        self.model = model
        self.api_key = api_key
        self.default_temperature = default_temperature
        self.timeout_seconds = timeout_seconds
        self._resolved_model: str | None = None

    @classmethod
    def _rank_model_candidate(cls, short_name: str) -> tuple[int, int, int, int, int] | None:
        lower = short_name.lower()
        if "gemini" not in lower or any(tok in lower for tok in cls._EXCLUDED_MODEL_TOKENS):
            return None
        match = re.search(r"gemini-(\d+)(?:\.(\d+))?", lower)
        major = int(match.group(1)) if match else 0
        minor = int(match.group(2) or 0) if match else 0
        is_flash = 1 if "flash" in lower else 0
        is_stable = 1 if ("exp" not in lower and "preview" not in lower) else 0
        is_lite = 1 if "lite" in lower else 0
        return (is_flash, is_stable, is_lite, major, minor)

    def _discover_fallback_models(self, client: httpx.Client, exclude_model: str) -> list[str]:
        list_url = "https://generativelanguage.googleapis.com/v1beta/models"
        headers = {"x-goog-api-key": self.api_key}
        try:
            resp = client.get(list_url, headers=headers)
            resp.raise_for_status()
            models = resp.json().get("models") or []
        except (httpx.HTTPError, ValueError):
            return []

        ranked: list[tuple[tuple[int, int, int, int, int], str]] = []
        for entry in models:
            methods = entry.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            short_name = str(entry.get("name", "")).removeprefix("models/").strip()
            if not short_name or short_name == exclude_model:
                continue
            score = self._rank_model_candidate(short_name)
            if score is not None:
                ranked.append((score, short_name))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [name for _score, name in ranked[:5]]

    def _post_with_failover(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST a Gemini `generateContent` payload with header auth and 404/429/503 failover."""
        headers = {"x-goog-api-key": self.api_key}
        primary_model = self._resolved_model or self.model
        failover_statuses = {404, 429, 503}

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{primary_model}:generateContent"
                response = client.post(url, headers=headers, json=payload)

                if response.status_code in failover_statuses:
                    initial_status = response.status_code
                    alternatives = self._discover_fallback_models(client, exclude_model=primary_model)
                    for alt_model in alternatives:
                        alt_url = (
                            f"https://generativelanguage.googleapis.com/v1beta/models/{alt_model}:generateContent"
                        )
                        alt_resp = client.post(alt_url, headers=headers, json=payload)
                        response = alt_resp
                        if alt_resp.status_code == 200:
                            self._resolved_model = alt_model
                            break
                        if alt_resp.status_code not in failover_statuses:
                            break
                    else:
                        if initial_status in {429, 503}:
                            time.sleep(0.5)
                            retry_resp = client.post(url, headers=headers, json=payload)
                            if retry_resp.status_code == 200:
                                response = retry_resp

                if response.status_code == 404:
                    raise LLMError(
                        f"Gemini model '{primary_model}' was not found for this API key. "
                        "Update LLM_MODEL (e.g. gemini-flash-latest or gemini-2.5-flash-lite) "
                        "and confirm GEMINI_API_KEY is from Google AI Studio."
                    )
                if response.status_code in {429, 503}:
                    raise LLMError(
                        "Gemini free tier is temporarily overloaded or rate-limited across available models "
                        f"(HTTP {response.status_code}). Please retry in a moment, or set LLM_PROVIDER=groq "
                        "with a free GROQ_API_KEY as an alternative."
                    )
                response.raise_for_status()
                return response.json()
        except LLMError:
            raise
        except httpx.HTTPError as exc:
            safe_msg = _sanitize_error_text(str(exc), self.api_key)
            raise LLMError(f"Gemini request failed: {safe_msg}") from exc

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            text = msg["content"]
            if role == "system":
                system_parts.append(text)
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": text}]})

        generation_config: dict[str, Any] = {
            "temperature": self.default_temperature if temperature is None else temperature,
        }
        if max_tokens is not None:
            generation_config["maxOutputTokens"] = max_tokens

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        data = self._post_with_failover(payload)
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text_out = "".join(part.get("text", "") for part in parts).strip()
        if not text_out:
            raise LLMError("Gemini returned an empty response.")
        return text_out

    def generate_audio_transcript(self, audio_b64: str, mime_type: str) -> str:
        """Transcribe inline audio via Gemini multimodal `generateContent` with failover."""
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                "Transcribe the spoken words in this audio clip accurately as plain text. "
                                "Output only the spoken words. If there is only silence or background noise, "
                                "output SILENCE."
                            )
                        },
                        {
                            "inlineData": {
                                "mimeType": mime_type,
                                "data": audio_b64,
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 512},
        }
        data = self._post_with_failover(payload)
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        return "".join(part.get("text", "") for part in parts).strip()


class AnthropicProvider(BaseLLMProvider):
    """Calls the Anthropic Messages REST endpoint."""

    def __init__(
        self,
        model: str,
        api_key: str,
        default_temperature: float,
        timeout_seconds: float,
    ) -> None:
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is missing in .env.")
        self.model = model
        self.api_key = api_key
        self.default_temperature = default_temperature
        self.timeout_seconds = timeout_seconds

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        system_parts: list[str] = []
        convo: list[dict[str, str]] = []
        for msg in messages:
            if msg["role"] == "system":
                system_parts.append(msg["content"])
            else:
                convo.append({"role": msg["role"], "content": msg["content"]})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": convo,
            "max_tokens": max_tokens or 1024,
            "temperature": self.default_temperature if temperature is None else temperature,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        url = "https://api.anthropic.com/v1/messages"
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            raise LLMError(f"Anthropic request failed: {exc}") from exc

        blocks = data.get("content") or []
        text_out = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        if not text_out:
            raise LLMError("Anthropic returned an empty response.")
        return text_out


def get_llm_provider(provider_name: str | None = None, model: str | None = None) -> BaseLLMProvider:
    """Instantiate the configured LLM provider from `.env` settings."""
    chosen = (provider_name or settings.llm_provider).strip().lower()
    chosen_model = (model or settings.llm_model).strip()

    builders = {
        "ollama": lambda: OllamaProvider(
            model=chosen_model,
            base_url=settings.ollama_base_url,
            default_temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        ),
        "openai": lambda: OpenAIProvider(
            model=chosen_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            default_temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        ),
        "gemini": lambda: GeminiProvider(
            model=chosen_model,
            api_key=settings.gemini_api_key,
            default_temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        ),
        "groq": lambda: OpenAIProvider(
            model=chosen_model,
            api_key=settings.groq_api_key or settings.openai_api_key,
            base_url="https://api.groq.com/openai/v1",
            default_temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        ),
        "openrouter": lambda: OpenAIProvider(
            model=chosen_model,
            api_key=settings.openrouter_api_key or settings.openai_api_key,
            base_url="https://openrouter.ai/api/v1",
            default_temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        ),
        "anthropic": lambda: AnthropicProvider(
            model=chosen_model,
            api_key=settings.anthropic_api_key,
            default_temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        ),
    }

    builder = builders.get(chosen)
    if builder is None:
        supported = ", ".join(sorted(builders))
        raise LLMError(f"Unsupported LLM_PROVIDER '{chosen}'. Supported providers: {supported}")
    return builder()
