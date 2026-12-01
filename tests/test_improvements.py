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
from ingestion.indexer import get_collection, index_document, query_collection
from ingestion.loader import extract_text
from rag.llm import BaseLLMProvider, LLMError, OpenAIProvider, get_llm_provider
from rag.pipeline import run_chat_pipeline
from rag.retriever import RetrievalResult
from rag.safety import audit_generated_response, check_crisis
from voice.tts import VoiceTTSError, _TTS_PROVIDERS, _resolve_auto_provider, synthesize_speech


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
