"""Pydantic request and response schemas for chat, voice, and admin APIs."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    source: str
    category: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)


class ChatResponseSchema(BaseModel):
    log_id: int
    session_id: str
    timestamp: datetime
    answer: str
    mode: str
    matched_category: str | None
    score: float | None
    sources: list[SourceCitation]
    fallback_used: bool
    crisis_triggered: bool
    safety_reason: str | None = None


class ChatLogItem(BaseModel):
    id: int
    session_id: str
    timestamp: datetime
    user_message: str
    answer: str
    matched_category: str | None
    score: float | None
    sources: list[SourceCitation]
    fallback_used: bool
    crisis_triggered: bool
    mode: str
    safety_reason: str | None = None
    feedback: str | None = None


class FeedbackRequest(BaseModel):
    feedback: str = Field(..., pattern="^(helpful|not_helpful)$")


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=1, max_length=200)


class CategoryCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=150)


class CategoryRenameRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=150)


class CategoryOut(BaseModel):
    id: int
    name: str
    document_count: int
    created_at: datetime


class DocumentOut(BaseModel):
    id: int
    filename: str
    file_type: str
    category_id: int
    category_name: str
    chunk_count: int
    uploaded_at: datetime


class DocumentReassignRequest(BaseModel):
    category_id: int


class SettingsOut(BaseModel):
    similarity_threshold: float
    fallback_enabled: bool
    system_prompt: str
    helpline_text: str


class SettingsUpdateRequest(BaseModel):
    similarity_threshold: float = Field(..., ge=0.0, le=1.0)
    fallback_enabled: bool
    system_prompt: str = Field(..., min_length=10, max_length=8000)
    helpline_text: str = Field(..., min_length=10, max_length=8000)


class StatsOut(BaseModel):
    total_chats: int
    rag_count: int
    fallback_count: int
    crisis_count: int
    no_answer_count: int
    rag_percentage: float
    fallback_percentage: float
    crisis_percentage: float
    chats_per_category: dict[str, int]


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
