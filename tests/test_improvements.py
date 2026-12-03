"""Unit and API tests covering all safety, hybrid RAG, streaming, security, voice, and admin upgrades."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import chromadb
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings, settings
from app.database import get_db, init_db_and_seed
from app.main import app
from app.models import Base
from app.rate_limit import rate_limiter
from ingestion.indexer import (
    GeminiAPIEmbedder,
    HashedBoWEmbedder,
    delete_document_chunks,
    get_collection,
    get_embedder,
    index_document,
    query_collection,
    reset_collection,
)
from ingestion.loader import extract_text
from rag.llm import BaseLLMProvider, GeminiProvider, LLMError, OpenAIProvider, get_llm_provider
from rag.pipeline import run_chat_pipeline
from rag.retriever import RetrievalResult
from rag.safety import audit_generated_response, check_crisis
from voice.stt import VoiceSTTError, VoiceSTTUnavailableError, is_stt_available, transcribe_audio_bytes
from voice.tts import VoiceTTSError, _TTS_PROVIDERS, _resolve_auto_provider, is_tts_available, synthesize_speech


class _FailingLLM(BaseLLMProvider):
    def chat(self, messages, temperature=None, max_tokens=None) -> str:
        raise LLMError("Ollama unreachable")


class _StubLLM(BaseLLMProvider):
    def __init__(self, reply: str = "Warm grounded reply.") -> None:
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, temperature=None, max_tokens=None) -> str:
        self.calls.append(messages)
        system = messages[0]["content"].lower()
        if "strict crisis safety classifier" in system:
            return '{"crisis": false, "reason": "ok"}'
        if "rewrite the latest user message" in system:
            return "exam stress study techniques"
        return self.reply


class _FakeEmbeddings:
    def __init__(self, vectors: list[list[float]]) -> None:
        self._vectors = vectors

    def tolist(self) -> list[list[float]]:
        return self._vectors


class _UniformEmbedder:
    """Returns equal cosine similarity so BM25 lexical differentiation can be verified."""

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> _FakeEmbeddings:
        vec = [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)]
        return _FakeEmbeddings([vec for _ in texts])


def test_secondary_distress_fallback_when_llm_unavailable() -> None:
    res = check_crisis("I feel empty and I just can't go on anymore", llm=_FailingLLM())
    assert res.is_crisis is True
    assert res.trigger_source == "secondary_distress"


def test_post_generation_guardrail_filters_meds_and_diagnosis_but_keeps_disclaimers() -> None:
    safe_msg = "Take slow breaths. I cannot diagnose conditions or recommend medications."
    cleaned_safe, v_safe = audit_generated_response(safe_msg)
    assert cleaned_safe == safe_msg
    assert v_safe == []

    unsafe_msg = (
        "Take small breaks while studying. "
        "You definitely have major depressive disorder and should take 50 mg of sertraline."
    )
    sanitized, violations = audit_generated_response(unsafe_msg)
    assert "sertraline" not in sanitized.lower()
    assert "major depressive disorder" not in sanitized.lower()
    assert "Take small breaks while studying." in sanitized
    assert violations


def test_multiturn_query_rewriting_feeds_retriever() -> None:
    llm = _StubLLM("Try breaking revision into 25-minute blocks.")
    seen_queries: list[str] = []

    def fake_retriever(query: str, _threshold, _k) -> RetrievalResult:
        seen_queries.append(query)
        chunk = {
            "text": "Use 25-minute Pomodoro study intervals.",
            "source": "exam_stress_guide.pdf",
            "category": "Academic / exam pressure",
            "score": 0.72,
        }
        return RetrievalResult(
            chunks=[chunk],
            passing_chunks=[chunk],
            best_score=0.72,
            passed_threshold=True,
            matched_category="Academic / exam pressure",
            sources=[{"source": "exam_stress_guide.pdf", "category": "Academic / exam pressure"}],
        )

    history = [
        {"role": "user", "content": "I am anxious about my final exams."},
        {"role": "assistant", "content": "Try box breathing first."},
    ]
    res = run_chat_pipeline(
        "What else can I try?",
        conversation_history=history,
        llm=llm,
        retriever_fn=fake_retriever,
    )
    assert res.mode == "rag"
    assert seen_queries == ["exam stress study techniques"]


def test_hybrid_bm25_lifts_exact_keyword_match(tmp_path: Path) -> None:
    doc1 = tmp_path / "pomodoro.txt"
    doc1.write_text("Try the Pomodoro technique for 25 minutes of focused study.", encoding="utf-8")
    doc2 = tmp_path / "generic.txt"
    doc2.write_text("Take gentle walks outdoors and drink plenty of water.", encoding="utf-8")

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    col = get_collection(client=client, collection_name="hybrid_test")
    embedder = _UniformEmbedder()

    index_document(doc1, category="Academic / exam pressure", doc_id="d1", collection=col, embedder=embedder)
    index_document(doc2, category="Academic / exam pressure", doc_id="d2", collection=col, embedder=embedder)

    hits = query_collection("How does the Pomodoro method work?", top_k=2, collection=col, embedder=embedder)
    assert hits[0]["source"] == "pomodoro.txt"
    assert hits[0]["bm25_score"] > hits[1]["bm25_score"]


def test_scanned_pdf_triggers_ocr_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pdf = tmp_path / "scanned.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4")

    class _EmptyReader:
        def __init__(self, _path: str) -> None:
            self.pages = [SimpleNamespace(extract_text=lambda: "")]

    monkeypatch.setattr("ingestion.loader.PdfReader", _EmptyReader)
    monkeypatch.setattr("ingestion.loader._ocr_pdf", lambda _p: "OCR extracted grief support text.")

    assert extract_text(fake_pdf) == "OCR extracted grief support text."


def test_portable_tts_provider_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "tts_provider", "unknown_tts")
    with pytest.raises(VoiceTTSError, match="Unsupported TTS_PROVIDER"):
        synthesize_speech("Hello")

    monkeypatch.setattr(settings, "tts_provider", "espeak")
    monkeypatch.setattr("voice.tts.shutil.which", lambda _name: None)
    with pytest.raises(VoiceTTSError, match="espeak"):
        synthesize_speech("Hello")


def test_streaming_session_ownership_feedback_rate_limit_and_csv_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rate_limiter.reset()
    db_file = tmp_path / "imp.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=test_engine)

    chroma_dir = tmp_path / "chroma"
    chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
    test_col = get_collection(client=chroma_client, collection_name="imp_col")

    class _SimpleEmbedder:
        def encode(self, texts, normalize_embeddings=True):
            return _FakeEmbeddings([[1.0, 0.0] if "exam" in t.lower() else [0.0, 1.0] for t in texts])

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    guide = docs_dir / "exam.txt"
    guide.write_text("Practice Pomodoro intervals for exam pressure.", encoding="utf-8")
    index_document(guide, category="Academic / exam pressure", doc_id="1", collection=test_col, embedder=_SimpleEmbedder())

    monkeypatch.setattr(settings, "documents_dir", str(docs_dir))
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "max_document_upload_mb", 1)
    monkeypatch.setattr("app.database.engine", test_engine)
    monkeypatch.setattr("app.database.SessionLocal", TestingSession)
    monkeypatch.setattr("ingestion.indexer.get_embedder", lambda *_a, **_kw: _SimpleEmbedder())
    monkeypatch.setattr("ingestion.indexer.get_collection", lambda *_a, **_kw: test_col)
    monkeypatch.setattr("rag.pipeline.get_llm_provider", lambda *_a, **_kw: _StubLLM("Use Pomodoro study blocks."))

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestingSession() as seed_db:
        init_db_and_seed(seed_db)

    with TestClient(app) as client:
        # Stream SSE chat endpoint
        sid = "stream-sess-1"
        stream_res = client.post("/api/chat/stream", json={"message": "Help with exam stress", "session_id": sid})
        assert stream_res.status_code == 200
        assert "event: stage" in stream_res.text
        assert "event: meta" in stream_res.text
        assert "event: token" in stream_res.text
        assert "event: done" in stream_res.text

        # Owner cookie lets client fetch session history and submit feedback
        hist_ok = client.get(f"/api/chat/history/{sid}")
        assert hist_ok.status_code == 200
        log_id = hist_ok.json()[0]["id"]

        fb_res = client.post(f"/api/chat/{log_id}/feedback", json={"feedback": "helpful"})
        assert fb_res.status_code == 200

        # A separate client without ownership cookie gets 403 on history
        other_client = TestClient(app)
        assert other_client.get(f"/api/chat/history/{sid}").status_code == 403

        # Admin login, filtered log search, CSV export, and upload size limit
        assert client.post(
            "/api/admin/login",
            json={"username": settings.admin_username, "password": settings.admin_password},
        ).status_code == 200

        logs_res = client.get("/api/admin/logs?search=Pomodoro&feedback=helpful")
        assert logs_res.status_code == 200
        assert logs_res.headers.get("X-Total-Count") == "1"
        assert len(logs_res.json()) == 1

        csv_res = client.get("/api/admin/logs/export?feedback=helpful")
        assert csv_res.status_code == 200
        assert "text/csv" in csv_res.headers["content-type"]
        assert "Pomodoro" in csv_res.text

        # Upload exceeding 1 MB cap returns 413
        oversized = b"x" * (1024 * 1024 + 64)
        cats = client.get("/api/admin/categories").json()
        up_res = client.post(
            "/api/admin/documents",
            data={"category_id": str(cats[0]["id"])},
            files={"file": ("big.txt", oversized, "text/plain")},
        )
        assert up_res.status_code == 413

        # Rate limiter triggers 429 on rapid admin login attempts
        client.cookies.clear()
        statuses = [
            client.post("/api/admin/login", json={"username": "admin", "password": "wrong"}).status_code
            for _ in range(11)
        ]
        assert 429 in statuses

    rate_limiter.reset()
    app.dependency_overrides.clear()


def test_settings_hardens_placeholder_secret_key() -> None:
    generated = Settings(_env_file=None, secret_key="replace-with-a-long-random-secret-key")
    assert generated.secret_key_was_placeholder is True
    assert generated.secret_key != "replace-with-a-long-random-secret-key"
    assert len(generated.secret_key) == 64
    assert generated.tts_provider == "auto"

    explicit = Settings(_env_file=None, secret_key="explicit-strong-secret-value")
    assert explicit.secret_key_was_placeholder is False
    assert explicit.secret_key == "explicit-strong-secret-value"


def test_free_tier_cloud_llm_providers(monkeypatch) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "gsk-test-key")
    monkeypatch.setattr(settings, "openrouter_api_key", "or-test-key")

    groq = get_llm_provider("groq", model="llama-3.1-8b-instant")
    assert isinstance(groq, OpenAIProvider)
    assert groq.base_url == "https://api.groq.com/openai/v1"
    assert groq.api_key == "gsk-test-key"

    openrouter = get_llm_provider("openrouter", model="meta-llama/llama-3.1-8b-instruct:free")
    assert isinstance(openrouter, OpenAIProvider)
    assert openrouter.base_url == "https://openrouter.ai/api/v1"
    assert openrouter.api_key == "or-test-key"


def test_tts_auto_provider_resolution(monkeypatch) -> None:
    monkeypatch.setattr("voice.tts.sys.platform", "linux")
    monkeypatch.setattr("voice.tts.shutil.which", lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None)
    assert _resolve_auto_provider() == "espeak"

    monkeypatch.setattr(settings, "tts_provider", "auto")
    monkeypatch.setitem(_TTS_PROVIDERS, "espeak", lambda text: f"WAV:{text}".encode("utf-8"))
    assert synthesize_speech("Take a slow breath.") == b"WAV:Take a slow breath."

    monkeypatch.setattr("voice.tts.shutil.which", lambda _name: None)
    with pytest.raises(VoiceTTSError):
        _resolve_auto_provider()


def test_proxy_https_marks_session_cookie_secure(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "proxy_test.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=test_engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=test_engine)

    monkeypatch.setattr(settings, "documents_dir", str(tmp_path / "missing_docs"))
    monkeypatch.setattr(settings, "cookie_secure", False)
    monkeypatch.setattr("app.database.engine", test_engine)
    monkeypatch.setattr("app.database.SessionLocal", TestingSession)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    rate_limiter.reset()
    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestingSession() as seed_db:
            init_db_and_seed(seed_db)

        with TestClient(app) as client:
            http_res = client.post(
                "/api/admin/login",
                json={"username": settings.admin_username, "password": settings.admin_password},
            )
            assert http_res.status_code == 200
            assert "; Secure" not in http_res.headers.get("set-cookie", "")

            https_res = client.post(
                "/api/admin/login",
                json={"username": settings.admin_username, "password": settings.admin_password},
                headers={"X-Forwarded-Proto": "https"},
            )
            assert https_res.status_code == 200
            assert "; Secure" in https_res.headers.get("set-cookie", "")
    finally:
        rate_limiter.reset()
        app.dependency_overrides.clear()


def test_lite_vector_backend_and_hashed_embedder(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "chroma_persist_dir", str(tmp_path / "lite_store"))
    monkeypatch.setattr(settings, "vector_backend", "lite")
    monkeypatch.setattr(settings, "embedding_provider", "bm25")

    reset_collection()
    doc_file = tmp_path / "exam_notes.txt"
    doc_file.write_text(
        "Use short Pomodoro study blocks and steady breathing before final exams.",
        encoding="utf-8",
    )

    chunks_written = index_document(doc_file, category="Academic / exam pressure", doc_id="doc-42")
    assert chunks_written >= 1
    assert isinstance(get_embedder(), HashedBoWEmbedder)

    hits = query_collection("Pomodoro final exams", top_k=2)
    assert len(hits) == 1
    assert hits[0]["category"] == "Academic / exam pressure"
    assert hits[0]["score"] > 0.0

    # Metadata update persists cleanly to JSON store
    col = get_collection()
    existing = col.get(where={"doc_id": "doc-42"}, include=["metadatas"])
    col.update(ids=existing["ids"], metadatas=[{**existing["metadatas"][0], "category": "Grief and loss"}])
    reloaded = get_collection()
    assert reloaded.get(where={"doc_id": "doc-42"}, include=["metadatas"])["metadatas"][0]["category"] == "Grief and loss"

    delete_document_chunks("doc-42")
    assert get_collection().count() == 0


def test_gemini_api_embedder_normalization_and_selection(monkeypatch) -> None:
    import ingestion.indexer as idx_mod

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"embeddings": [{"values": [3.0, 4.0]}]}

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            self.calls: list[tuple[str, dict, dict]] = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, url: str, json: dict, headers: dict):
            self.calls.append((url, json, headers))
            return _FakeResp()

    monkeypatch.setattr(idx_mod.httpx, "Client", _FakeClient)
    monkeypatch.setattr(settings, "vector_backend", "lite")
    monkeypatch.setattr(settings, "embedding_provider", "auto")
    monkeypatch.setattr(settings, "gemini_api_key", "gem-test-key")

    embedder = get_embedder()
    assert isinstance(embedder, GeminiAPIEmbedder)
    vectors = embedder.encode(["steady breathing"], normalize_embeddings=True).tolist()
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-6)


def test_health_capabilities_and_stt_503_when_whisper_missing(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "health_test.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=test_engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=test_engine)

    monkeypatch.setattr(settings, "documents_dir", str(tmp_path / "missing_docs"))
    monkeypatch.setattr(settings, "vector_backend", "lite")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "")
    monkeypatch.setattr("app.database.engine", test_engine)
    monkeypatch.setattr("app.database.SessionLocal", TestingSession)
    monkeypatch.setattr("voice.stt.get_whisper_model", lambda: (_ for _ in ()).throw(VoiceSTTUnavailableError("no whisper")))

    rate_limiter.reset()
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["vector_backend"] == "lite"
        assert isinstance(body["stt_available"], bool)
        assert isinstance(body["tts_available"], bool)

        res = client.post(
            "/api/voice/transcribe",
            files={"audio": ("clip.webm", b"fake-audio-bytes", "audio/webm")},
        )
        assert res.status_code == 503
    rate_limiter.reset()


def test_gemini_provider_header_auth_404_discovery_and_redaction(monkeypatch) -> None:
    import rag.llm as llm_mod

    secret = "AQ.super-secret-gemini-key"
    seen_calls: list[tuple[str, str, dict[str, str]]] = []

    class _MockResp:
        def __init__(self, status_code: int, body: dict | None = None, url: str = "") -> None:
            self.status_code = status_code
            self._body = body or {}
            self._url = url

        def json(self) -> dict:
            return self._body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise llm_mod.httpx.HTTPError(f"HTTP {self.status_code} for {self._url}?key={secret}")

    class _MockClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, url: str, headers: dict | None = None, json: dict | None = None, **kwargs):
            assert "params" not in kwargs
            seen_calls.append(("POST", url, dict(headers or {})))
            if "gemini-2.0-flash" in url:
                return _MockResp(404, url=url)
            if "gemini-2.5-flash-lite" in url:
                return _MockResp(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "Take one steady breath."}]}}]},
                    url=url,
                )
            return _MockResp(500, url=url)

        def get(self, url: str, headers: dict | None = None):
            seen_calls.append(("GET", url, dict(headers or {})))
            return _MockResp(
                200,
                {
                    "models": [
                        {
                            "name": "models/gemini-2.0-flash",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-1.5-pro",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-2.5-flash-lite",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                    ]
                },
                url=url,
            )

    monkeypatch.setattr(llm_mod.httpx, "Client", _MockClient)
    provider = GeminiProvider(
        model="gemini-2.0-flash",
        api_key=secret,
        default_temperature=0.3,
        timeout_seconds=10.0,
    )
    reply = provider.chat([{"role": "user", "content": "Help me calm down"}])
    assert reply == "Take one steady breath."
    assert provider._resolved_model == "gemini-2.5-flash-lite"
    assert all(headers.get("x-goog-api-key") == secret for _m, _u, headers in seen_calls)
    assert all(secret not in url for _m, url, _h in seen_calls)

    # Cached resolved model is used on the next call without repeating 404 discovery
    seen_calls.clear()
    assert provider.chat([{"role": "user", "content": "Again"}]) == "Take one steady breath."
    assert len(seen_calls) == 1
    assert "gemini-2.5-flash-lite" in seen_calls[0][1]

    # Verify HTTP errors never leak API keys even if an upstream string mentions it
    provider._resolved_model = "broken-model"
    with pytest.raises(LLMError) as exc_info:
        provider.chat([{"role": "user", "content": "Fail"}])
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_gemini_provider_503_failover_across_models_and_static_cache_headers(tmp_path: Path, monkeypatch) -> None:
    import rag.llm as llm_mod

    class _MockResp:
        def __init__(self, status_code: int, body: dict | None = None) -> None:
            self.status_code = status_code
            self._body = body or {}

        def json(self) -> dict:
            return self._body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise llm_mod.httpx.HTTPError(f"HTTP {self.status_code}")

    class _OverloadClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, url: str, headers: dict | None = None, json: dict | None = None, **kwargs):
            if "gemini-3.8-flash" in url or "gemini-3.5-flash-lite" in url:
                return _MockResp(503)
            if "gemini-2.5-flash-lite" in url:
                return _MockResp(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "Recovered on flash-lite."}]}}]},
                )
            return _MockResp(503)

        def get(self, url: str, headers: dict | None = None):
            return _MockResp(
                200,
                {
                    "models": [
                        {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
                        {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                        {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                    ]
                },
            )

    monkeypatch.setattr(llm_mod.httpx, "Client", _OverloadClient)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda _s: None)

    provider = GeminiProvider(
        model="gemini-3.8-flash",
        api_key="test-key",
        default_temperature=0.3,
        timeout_seconds=10.0,
    )
    assert provider.chat([{"role": "user", "content": "Hello"}]) == "Recovered on flash-lite."
    assert provider._resolved_model == "gemini-2.5-flash-lite"

    # Also verify /static/ assets include Cache-Control: no-cache for clean browser revalidation
    db_file = tmp_path / "static_cache.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=test_engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=test_engine)
    monkeypatch.setattr(settings, "documents_dir", str(tmp_path / "missing_docs"))
    monkeypatch.setattr("app.database.engine", test_engine)
    monkeypatch.setattr("app.database.SessionLocal", TestingSession)
    with TestClient(app) as client:
        js_res = client.get("/static/js/chat.js")
        assert js_res.status_code == 200
        assert "no-cache" in js_res.headers.get("cache-control", "")


def test_gemini_embedder_task_types_and_noise_floor_calibration(tmp_path: Path, monkeypatch) -> None:
    import ingestion.indexer as idx_mod

    seen_task_types: list[str | None] = []

    class _TaskMockResp:
        def __init__(self, values_list: list[list[float]]) -> None:
            self._values_list = values_list

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"embeddings": [{"values": vals} for vals in self._values_list]}

    class _TaskMockClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, url: str, json: dict, headers: dict):
            reqs = json["requests"]
            seen_task_types.extend(r.get("taskType") for r in reqs)
            vectors: list[list[float]] = []
            for r in reqs:
                txt = r["content"]["parts"][0]["text"].lower()
                tt = r.get("taskType")
                if tt == "RETRIEVAL_QUERY" and "sink" in txt:
                    # Unit vector producing cosine similarity ~0.50 with doc vector [1, 0]
                    vectors.append([0.50, math.sqrt(1.0 - 0.50**2)])
                elif tt == "RETRIEVAL_QUERY" and "lonely" in txt:
                    # Unit vector producing cosine similarity ~0.78 with doc vector [1, 0]
                    vectors.append([0.78, math.sqrt(1.0 - 0.78**2)])
                else:
                    vectors.append([1.0, 0.0])
            return _TaskMockResp(vectors)

    monkeypatch.setattr(idx_mod.httpx, "Client", _TaskMockClient)
    monkeypatch.setattr(settings, "chroma_persist_dir", str(tmp_path / "gem_lite"))
    monkeypatch.setattr(settings, "vector_backend", "lite")
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "gem-key")

    reset_collection()
    guide = tmp_path / "loneliness.txt"
    guide.write_text("Small daily routines ease isolation when feeling lonely.", encoding="utf-8")
    index_document(guide, category="Loneliness and isolation", doc_id="g1")

    unrelated_hits = query_collection("How do I fix a leaky kitchen sink?", top_k=1)
    assert unrelated_hits[0]["score"] == 0.0

    relevant_hits = query_collection("hey i need help i am feeling lonely", top_k=1)
    assert relevant_hits[0]["score"] >= 0.45
    assert "RETRIEVAL_DOCUMENT" in seen_task_types
    assert "RETRIEVAL_QUERY" in seen_task_types


def test_cloud_stt_fallback_gemini_and_groq_and_tts_probe(monkeypatch) -> None:
    import voice.stt as stt_mod

    monkeypatch.setattr("voice.stt.get_whisper_model", lambda: (_ for _ in ()).throw(VoiceSTTUnavailableError("no whisper")))
    monkeypatch.setattr("voice.stt.importlib.util.find_spec", lambda _name: None)

    # 1. Gemini audio STT fallback when only GEMINI_API_KEY is present
    monkeypatch.setattr(settings, "groq_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "gem-audio-key")
    assert is_stt_available() is True

    captured_mime: list[str] = []

    def _fake_audio_transcript(self, audio_b64: str, mime_type: str) -> str:
        captured_mime.append(mime_type)
        return "I feel anxious before my exams"

    monkeypatch.setattr(stt_mod.GeminiProvider, "generate_audio_transcript", _fake_audio_transcript)
    assert (
        transcribe_audio_bytes(b"webm-audio-bytes", suffix=".webm", mime_type="audio/webm;codecs=opus")
        == "I feel anxious before my exams"
    )
    assert captured_mime == ["audio/webm"]

    monkeypatch.setattr(stt_mod.GeminiProvider, "generate_audio_transcript", lambda *_a, **_kw: "SILENCE")
    with pytest.raises(VoiceSTTError):
        transcribe_audio_bytes(b"silent-bytes", suffix=".webm")

    # 2. Groq whisper-large-v3-turbo fallback when GROQ_API_KEY is present
    monkeypatch.setattr(settings, "groq_api_key", "gsk-audio-key")

    class _FakeGroqResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"text": "Take a slow breath."}

    class _FakeGroqClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, url: str, headers: dict, files: dict, data: dict):
            assert "audio/transcriptions" in url
            assert data["model"] == "whisper-large-v3-turbo"
            return _FakeGroqResp()

    monkeypatch.setattr(stt_mod.httpx, "Client", _FakeGroqClient)
    assert transcribe_audio_bytes(b"ogg-bytes", suffix=".ogg") == "Take a slow breath."

    # 3. TTS capability probe matches host binary availability
    monkeypatch.setattr(settings, "tts_provider", "auto")
    monkeypatch.setattr("voice.tts.sys.platform", "linux")
    monkeypatch.setattr("voice.tts.shutil.which", lambda _name: None)
    assert is_tts_available() is False
    monkeypatch.setattr("voice.tts.shutil.which", lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None)
    assert is_tts_available() is True
