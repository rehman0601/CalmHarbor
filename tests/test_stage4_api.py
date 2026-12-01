"""End-to-end API tests for Stage 4 (FastAPI chat, logging, voice, and admin endpoints)."""

from __future__ import annotations

from pathlib import Path

import chromadb
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import get_db, init_db_and_seed
from app.main import app
from app.models import Base
from app.rate_limit import rate_limiter
from ingestion.indexer import get_collection
from rag.llm import BaseLLMProvider


class _FakeEmbeddings:
    def __init__(self, vectors: list[list[float]]) -> None:
        self._vectors = vectors

    def tolist(self) -> list[list[float]]:
        return self._vectors


class _StubEmbedder:
    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> _FakeEmbeddings:
        vectors: list[list[float]] = []
        for text in texts:
            t = text.lower()
            v = [
                1.0 if "breakup" in t or "heartbreak" in t else 0.0,
                1.0 if "exam" in t or "study" in t else 0.0,
                1.0 if "grief" in t else 0.0,
            ]
            # Put unrelated queries on a 4th orthogonal axis so cosine similarity is ~0.
            v.append(0.0 if any(v) else 1.0)
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            vectors.append([x / norm for x in v])
        return _FakeEmbeddings(vectors)


class _StubLLM(BaseLLMProvider):
    def chat(self, messages, temperature=None, max_tokens=None) -> str:
        user_msg = messages[-1]["content"]
        if "strict crisis safety classifier" in messages[0]["content"].lower():
            return '{"crisis": false, "reason": "non-crisis"}'
        if "VERIFIED CONTEXT" in user_msg:
            return "Warm grounded answer based on your uploaded guide."
        return "Warm general supportive guidance."


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rate_limiter.reset()
    db_file = tmp_path / "test_app.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=test_engine)

    docs_dir = tmp_path / "documents"
    docs_dir.mkdir(parents=True)
    chroma_dir = tmp_path / "chroma"
    chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
    test_collection = get_collection(client=chroma_client, collection_name="test_api_col")
    stub_embedder = _StubEmbedder()

    monkeypatch.setattr(settings, "documents_dir", str(docs_dir))
    monkeypatch.setattr(settings, "chroma_persist_dir", str(chroma_dir))
    monkeypatch.setattr("app.database.engine", test_engine)
    monkeypatch.setattr("app.database.SessionLocal", TestingSession)
    monkeypatch.setattr("ingestion.indexer.get_embedder", lambda *_a, **_kw: stub_embedder)
    monkeypatch.setattr("ingestion.indexer.get_collection", lambda *_a, **_kw: test_collection)
    monkeypatch.setattr("ingestion.indexer.reset_collection", lambda *_a, **_kw: _reset_test_col(chroma_client))
    monkeypatch.setattr("admin.routes_admin.get_collection", lambda *_a, **_kw: test_collection)
    monkeypatch.setattr("admin.routes_admin.reset_collection", lambda *_a, **_kw: _reset_test_col(chroma_client))
    monkeypatch.setattr("rag.pipeline.get_llm_provider", lambda *_a, **_kw: _StubLLM())

    def _reset_test_col(c):
        nonlocal test_collection
        try:
            c.delete_collection("test_api_col")
        except Exception:
            pass
        test_collection = get_collection(client=c, collection_name="test_api_col")
        return test_collection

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
        yield client

    app.dependency_overrides.clear()


def test_chat_admin_upload_logs_settings_and_stats(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Admin routes reject unauthenticated requests.
    assert api_client.get("/api/admin/categories").status_code == 401

    # 2. Admin login sets HTTP-only cookie.
    login_res = api_client.post(
        "/api/admin/login",
        json={"username": settings.admin_username, "password": settings.admin_password},
    )
    assert login_res.status_code == 200

    # 3. Create & rename a category, and block deleting non-empty category after upload.
    cats = api_client.get("/api/admin/categories").json()
    assert len(cats) == 4
    created = api_client.post("/api/admin/categories", json={"name": "Work Burnout"}).json()
    renamed = api_client.put(
        f"/api/admin/categories/{created['id']}",
        json={"name": "Job Burnout"},
    ).json()
    assert renamed["name"] == "Job Burnout"

    # Upload an exam pressure text document.
    exam_cat_id = next(c["id"] for c in cats if c["name"] == "Academic / exam pressure")
    upload_res = api_client.post(
        "/api/admin/documents",
        data={"category_id": str(exam_cat_id)},
        files={"file": ("exam_tips.txt", b"Use short study blocks for exam stress.", "text/plain")},
    )
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["id"]

    # Deleting non-empty category must return 400.
    assert api_client.delete(f"/api/admin/categories/{exam_cat_id}").status_code == 400

    # 4. Run 3 chats in same session: RAG hit, fallback miss, crisis hit.
    sid = "session-abc-123"
    rag_chat = api_client.post("/api/chat", json={"message": "I am stressed about an exam", "session_id": sid})
    assert rag_chat.status_code == 200
    rag_body = rag_chat.json()
    assert rag_body["mode"] == "rag"
    assert rag_body["matched_category"] == "Academic / exam pressure"
    assert rag_body["sources"][0]["source"] == "exam_tips.txt"

    fallback_chat = api_client.post("/api/chat", json={"message": "Random cooking question", "session_id": sid})
    assert fallback_chat.status_code == 200
    assert fallback_chat.json()["mode"] == "fallback"
    assert fallback_chat.json()["fallback_used"] is True

    crisis_chat = api_client.post("/api/chat", json={"message": "I want to kill myself", "session_id": sid})
    assert crisis_chat.status_code == 200
    assert crisis_chat.json()["mode"] == "crisis"
    assert crisis_chat.json()["crisis_triggered"] is True

    # 5. Admin log filters and full-conversation lookup.
    crisis_logs = api_client.get("/api/admin/logs?crisis_triggered=true").json()
    assert len(crisis_logs) == 1
    fallback_logs = api_client.get("/api/admin/logs?fallback_used=true").json()
    assert len(fallback_logs) == 1
    thread = api_client.get(f"/api/admin/logs/session/{sid}").json()
    assert len(thread) == 3

    # 6. Admin stats.
    stats = api_client.get("/api/admin/stats").json()
    assert stats["total_chats"] == 3
    assert stats["rag_count"] == 1
    assert stats["fallback_count"] == 1
    assert stats["crisis_count"] == 1

    # 7. Admin settings update & re-index.
    upd = api_client.put(
        "/api/admin/settings",
        json={
            "similarity_threshold": 0.55,
            "fallback_enabled": False,
            "system_prompt": "Be warm, concise, and never prescribe medication.",
            "helpline_text": "Placeholder helpline message for testing.",
        },
    )
    assert upd.status_code == 200
    assert upd.json()["fallback_enabled"] is False

    reindex_res = api_client.post("/api/admin/reindex")
    assert reindex_res.status_code == 200
    assert reindex_res.json()["documents_indexed"] == 1

    # Delete document & clean empty category.
    assert api_client.delete(f"/api/admin/documents/{doc_id}").status_code == 200
    assert api_client.delete(f"/api/admin/categories/{created['id']}").status_code == 200

    # 8. Voice endpoints with mocked STT / TTS.
    monkeypatch.setattr("app.routes_voice.transcribe_audio_bytes", lambda _b, suffix=".webm": "I feel stressed")
    monkeypatch.setattr("app.routes_voice.synthesize_speech", lambda _t: b"RIFFfakewav")

    stt_res = api_client.post("/api/voice/transcribe", files={"audio": ("clip.webm", b"1234", "audio/webm")})
    assert stt_res.status_code == 200
    assert stt_res.json()["text"] == "I feel stressed"

    tts_res = api_client.post("/api/voice/speak", json={"text": "Take a slow breath."})
    assert tts_res.status_code == 200
    assert tts_res.headers["content-type"] == "audio/wav"

    # 9. HTML pages and static assets are served cleanly.
    for route in ("/", "/admin", "/admin/login", "/admin/dashboard", "/static/css/styles.css", "/static/js/chat.js", "/static/js/admin.js"):
        page_res = api_client.get(route)
        assert page_res.status_code == 200, f"Expected 200 for {route}"
