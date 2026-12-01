"""Public chat endpoints: sync, SSE streaming, protected session history, and feedback."""

from __future__ import annotations

import json
import uuid
from typing import Iterator

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from admin.auth import (
    CHAT_COOKIE_NAME,
    build_chat_cookie_value,
    get_authorized_chat_sessions,
    is_admin_authenticated,
    is_https_request,
    set_chat_session_cookie,
)
import app.database as database
from app.config import settings
from app.database import get_db, get_runtime_settings
from app.models import ChatLog
from app.rate_limit import rate_limit_dependency
from app.schemas import ChatLogItem, ChatRequest, ChatResponseSchema, FeedbackRequest, SourceCitation
from rag.llm import LLMError
from rag.pipeline import ChatResponse, run_chat_pipeline, run_chat_pipeline_stream

router = APIRouter(prefix="/api", tags=["chat"])
_chat_rate_limit = rate_limit_dependency("chat", max_requests=30, window_seconds=60)


def _serialize_sources(sources: list[dict[str, str]]) -> str:
    return json.dumps(sources, ensure_ascii=False)


def _deserialize_sources(raw_json: str) -> list[SourceCitation]:
    try:
        items = json.loads(raw_json)
        if isinstance(items, list):
            return [SourceCitation(**item) for item in items if isinstance(item, dict)]
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return []


def _load_recent_history(db: Session, session_id: str, limit_turns: int = 3) -> list[dict[str, str]]:
    """Fetch recent turns for multi-turn query rewriting and LLM context."""
    rows = db.scalars(
        select(ChatLog)
        .where(ChatLog.session_id == session_id)
        .order_by(ChatLog.timestamp.desc(), ChatLog.id.desc())
        .limit(limit_turns)
    ).all()
    history: list[dict[str, str]] = []
    for row in reversed(rows):
        history.append({"role": "user", "content": row.user_message})
        history.append({"role": "assistant", "content": row.answer})
    return history


def _persist_chat_log(
    db: Session,
    session_id: str,
    user_message: str,
    result: ChatResponse,
) -> ChatLog:
    log_entry = ChatLog(
        session_id=session_id,
        user_message=user_message.strip(),
        answer=result.answer,
        matched_category=result.matched_category,
        score=result.score,
        sources_json=_serialize_sources(result.sources),
        fallback_used=result.fallback_used,
        crisis_triggered=result.crisis_triggered,
        mode=result.mode,
        safety_reason=result.safety_reason or None,
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)
    return log_entry


def _verify_session_ownership(request: Request, db: Session, session_id: str) -> None:
    if is_admin_authenticated(request, db):
        return
    if session_id in get_authorized_chat_sessions(request):
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to access this chat session.",
    )


def _sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/chat", response_model=ChatResponseSchema, dependencies=[Depends(_chat_rate_limit)])
def chat_endpoint(
    payload: ChatRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> ChatResponseSchema:
    """Process one user message through safety -> query rewrite -> retrieval -> RAG/fallback and log it."""
    session_id = (payload.session_id or "").strip() or str(uuid.uuid4())
    runtime = get_runtime_settings(db)
    history = _load_recent_history(db, session_id)

    try:
        result = run_chat_pipeline(
            payload.message,
            similarity_threshold=runtime["similarity_threshold"],
            fallback_enabled=runtime["fallback_enabled"],
            system_prompt=runtime["system_prompt"],
            helpline_text=runtime["helpline_text"],
            conversation_history=history,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    log_entry = _persist_chat_log(db, session_id, payload.message, result)
    set_chat_session_cookie(response, request, session_id)

    return ChatResponseSchema(
        log_id=log_entry.id,
        session_id=log_entry.session_id,
        timestamp=log_entry.timestamp,
        answer=log_entry.answer,
        mode=log_entry.mode,
        matched_category=log_entry.matched_category,
        score=log_entry.score,
        sources=_deserialize_sources(log_entry.sources_json),
        fallback_used=log_entry.fallback_used,
        crisis_triggered=log_entry.crisis_triggered,
        safety_reason=log_entry.safety_reason,
    )


@router.post("/chat/stream", dependencies=[Depends(_chat_rate_limit)])
def chat_stream_endpoint(
    payload: ChatRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Stream safety stages, routing metadata, and tokens over Server-Sent Events."""
    session_id = (payload.session_id or "").strip() or str(uuid.uuid4())
    runtime = get_runtime_settings(db)
    history = _load_recent_history(db, session_id)
    cookie_token = build_chat_cookie_value(request, session_id)

    def _event_generator() -> Iterator[str]:
        try:
            for item in run_chat_pipeline_stream(
                payload.message,
                similarity_threshold=runtime["similarity_threshold"],
                fallback_enabled=runtime["fallback_enabled"],
                system_prompt=runtime["system_prompt"],
                helpline_text=runtime["helpline_text"],
                conversation_history=history,
            ):
                ev = item["event"]
                if ev == "done":
                    result: ChatResponse = item["response"]
                    with database.SessionLocal() as write_db:
                        log_entry = _persist_chat_log(write_db, session_id, payload.message, result)
                    yield _sse_event(
                        "done",
                        {
                            "log_id": log_entry.id,
                            "session_id": log_entry.session_id,
                            "timestamp": log_entry.timestamp.isoformat(),
                            "answer": log_entry.answer,
                            "mode": log_entry.mode,
                            "matched_category": log_entry.matched_category,
                            "score": log_entry.score,
                            "sources": result.sources,
                            "fallback_used": log_entry.fallback_used,
                            "crisis_triggered": log_entry.crisis_triggered,
                            "safety_reason": log_entry.safety_reason,
                        },
                    )
                else:
                    payload_data = {k: v for k, v in item.items() if k != "event"}
                    yield _sse_event(ev, payload_data)
        except (ValueError, LLMError) as exc:
            yield _sse_event("error", {"detail": str(exc)})

    stream_resp = StreamingResponse(_event_generator(), media_type="text/event-stream")
    stream_resp.set_cookie(
        key=CHAT_COOKIE_NAME,
        value=cookie_token,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        max_age=30 * 86400,
        path="/",
    )
    return stream_resp


@router.post("/chat/{log_id}/feedback", dependencies=[Depends(_chat_rate_limit)])
def submit_chat_feedback(
    log_id: int,
    payload: FeedbackRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Allow the session owner to mark a reply as helpful or not helpful."""
    entry = db.get(ChatLog, log_id)
    if entry is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat log not found.")

    _verify_session_ownership(request, db, entry.session_id)
    entry.feedback = payload.feedback
    db.commit()
    return {"status": "recorded", "feedback": payload.feedback}


@router.get("/chat/history/{session_id}", response_model=list[ChatLogItem])
def get_session_history(
    session_id: str,
    request: Request,
    db: Session = Depends(get_db),
) -> list[ChatLogItem]:
    """Return logged exchanges for a session owned by the requester's signed cookie."""
    _verify_session_ownership(request, db, session_id)
    rows = db.scalars(
        select(ChatLog)
        .where(ChatLog.session_id == session_id)
        .order_by(ChatLog.timestamp.asc(), ChatLog.id.asc())
    ).all()

    return [
        ChatLogItem(
            id=row.id,
            session_id=row.session_id,
            timestamp=row.timestamp,
            user_message=row.user_message,
            answer=row.answer,
            matched_category=row.matched_category,
            score=row.score,
            sources=_deserialize_sources(row.sources_json),
            fallback_used=row.fallback_used,
            crisis_triggered=row.crisis_triggered,
            mode=row.mode,
            safety_reason=row.safety_reason,
            feedback=row.feedback,
        )
        for row in rows
    ]
