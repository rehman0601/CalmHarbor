"""Admin API routes: login/logout, categories, documents, re-index, logs, settings, and stats."""

from __future__ import annotations

import csv
import io
import json
import re
import uuid
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from admin.auth import (
    clear_session_cookie,
    create_session_token,
    require_admin,
    set_session_cookie,
    verify_password,
)
from app.config import BASE_DIR, settings
from app.database import get_db, get_runtime_settings, upsert_runtime_settings
from app.models import AdminUser, Category, ChatLog, Document
from app.rate_limit import rate_limit_dependency
from app.schemas import (
    CategoryCreateRequest,
    CategoryOut,
    CategoryRenameRequest,
    ChatLogItem,
    DocumentOut,
    DocumentReassignRequest,
    LoginRequest,
    SettingsOut,
    SettingsUpdateRequest,
    SourceCitation,
    StatsOut,
)
from ingestion.indexer import (
    delete_document_chunks,
    get_collection,
    index_document,
    reset_collection,
)
from ingestion.loader import is_supported_file

router = APIRouter(prefix="/api/admin", tags=["admin"])
_login_rate_limit = rate_limit_dependency("admin_login", max_requests=10, window_seconds=60)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "category"


def _parse_sources(raw_json: str) -> list[SourceCitation]:
    try:
        items = json.loads(raw_json)
        if isinstance(items, list):
            return [SourceCitation(**item) for item in items if isinstance(item, dict)]
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return []


def _resolve_doc_path(stored_path: str) -> Path:
    path = Path(stored_path)
    return path if path.is_absolute() else (BASE_DIR / path)


def _to_stored_path(file_path: Path) -> str:
    try:
        return str(file_path.relative_to(BASE_DIR))
    except ValueError:
        return str(file_path)


def _update_chromadb_category_for_doc(doc_id: int, new_category_name: str) -> None:
    """Keep ChromaDB chunk metadata in sync when a category is renamed or doc reassigned."""
    collection = get_collection()
    existing = collection.get(where={"doc_id": str(doc_id)}, include=["metadatas"])
    ids = existing.get("ids") or []
    metas = existing.get("metadatas") or []
    if not ids:
        return
    updated_metas = [{**(meta or {}), "category": new_category_name} for meta in metas]
    collection.update(ids=ids, metadatas=updated_metas)


# --- Authentication -----------------------------------------------------------


@router.post("/login", dependencies=[Depends(_login_rate_limit)])
def admin_login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Authenticate admin credentials and set an HTTP-only signed session cookie."""
    admin = db.scalar(select(AdminUser).where(AdminUser.username == payload.username.strip()))
    if admin is None or not verify_password(payload.password, admin.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")

    token = create_session_token(admin)
    set_session_cookie(response, token, request=request)
    return {"status": "ok", "username": admin.username}


@router.post("/logout")
def admin_logout(response: Response) -> dict[str, str]:
    """Clear the admin session cookie."""
    clear_session_cookie(response)
    return {"status": "logged_out"}


@router.get("/me")
def admin_me(current_admin: AdminUser = Depends(require_admin)) -> dict[str, Any]:
    """Verify active admin session and return profile metadata."""
    return {"id": current_admin.id, "username": current_admin.username}


# --- Categories CRUD ----------------------------------------------------------


@router.get("/categories", response_model=list[CategoryOut])
def list_categories(
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[CategoryOut]:
    rows = db.scalars(select(Category).order_by(Category.name.asc())).all()
    counts = dict(
        db.execute(select(Document.category_id, func.count(Document.id)).group_by(Document.category_id)).all()
    )
    return [
        CategoryOut(
            id=cat.id,
            name=cat.name,
            document_count=int(counts.get(cat.id, 0)),
            created_at=cat.created_at,
        )
        for cat in rows
    ]


@router.post("/categories", response_model=CategoryOut, status_code=status.HTTP_201_CREATED)
def create_category(
    payload: CategoryCreateRequest,
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> CategoryOut:
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Category name cannot be empty.")

    existing = db.scalar(select(Category).where(func.lower(Category.name) == name.lower()))
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Category '{name}' already exists.")

    cat = Category(name=name)
    db.add(cat)
    db.commit()
    db.refresh(cat)
    return CategoryOut(id=cat.id, name=cat.name, document_count=0, created_at=cat.created_at)


@router.put("/categories/{category_id}", response_model=CategoryOut)
def rename_category(
    category_id: int,
    payload: CategoryRenameRequest,
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> CategoryOut:
    cat = db.get(Category, category_id)
    if cat is None:
        raise HTTPException(status_code=404, detail="Category not found.")

    new_name = payload.name.strip()
    if not new_name:
        raise HTTPException(status_code=400, detail="Category name cannot be empty.")

    duplicate = db.scalar(
        select(Category).where(func.lower(Category.name) == new_name.lower(), Category.id != category_id)
    )
    if duplicate is not None:
        raise HTTPException(status_code=409, detail=f"Category '{new_name}' already exists.")

    cat.name = new_name
    db.commit()
    db.refresh(cat)

    # Sync ChromaDB chunk metadata for every document in this category.
    docs = db.scalars(select(Document).where(Document.category_id == cat.id)).all()
    for doc in docs:
        _update_chromadb_category_for_doc(doc.id, new_name)

    return CategoryOut(id=cat.id, name=cat.name, document_count=len(docs), created_at=cat.created_at)


@router.delete("/categories/{category_id}")
def delete_category(
    category_id: int,
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    cat = db.get(Category, category_id)
    if cat is None:
        raise HTTPException(status_code=404, detail="Category not found.")

    doc_count = db.scalar(select(func.count(Document.id)).where(Document.category_id == category_id)) or 0
    if doc_count > 0:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot delete '{cat.name}' because {doc_count} document(s) are assigned to it. "
            "Reassign or delete those documents first.",
        )

    db.delete(cat)
    db.commit()
    return {"status": "deleted", "category": cat.name}


# --- Documents Management & Re-index ------------------------------------------


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(
    category_id: int | None = None,
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[DocumentOut]:
    stmt = select(Document).order_by(Document.uploaded_at.desc(), Document.id.desc())
    if category_id is not None:
        stmt = stmt.where(Document.category_id == category_id)
    docs = db.scalars(stmt).all()
    return [
        DocumentOut(
            id=doc.id,
            filename=doc.filename,
            file_type=doc.file_type,
            category_id=doc.category_id,
            category_name=doc.category.name if doc.category else "Unknown",
            chunk_count=doc.chunk_count,
            uploaded_at=doc.uploaded_at,
        )
        for doc in docs
    ]


@router.post("/documents", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    category_id: int = Form(...),
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> DocumentOut:
    original_name = Path(file.filename or "").name.strip()
    if not original_name:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")
    if not is_supported_file(Path(original_name)):
        raise HTTPException(status_code=400, detail="Only .pdf, .html, .htm, and .txt files are supported.")

    category = db.get(Category, category_id)
    if category is None:
        raise HTTPException(status_code=404, detail="Selected category does not exist.")

    cat_dir = settings.documents_path / _slugify(category.name)
    cat_dir.mkdir(parents=True, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex[:8]}_{original_name}"
    dest_path = cat_dir / unique_name

    max_bytes = settings.max_document_upload_mb * 1024 * 1024
    chunks_in: list[bytes] = []
    total_size = 0
    while True:
        block = await file.read(65536)
        if not block:
            break
        total_size += len(block)
        if total_size > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Document exceeds {settings.max_document_upload_mb} MB limit.",
            )
        chunks_in.append(block)
    content = b"".join(chunks_in)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    dest_path.write_bytes(content)

    rel_stored = _to_stored_path(dest_path)
    doc = Document(
        filename=original_name,
        stored_path=rel_stored,
        file_type=Path(original_name).suffix.lower().lstrip("."),
        category_id=category.id,
        chunk_count=0,
    )
    db.add(doc)
    db.flush()

    try:
        chunks = index_document(
            file_path=dest_path,
            category=category.name,
            source_name=original_name,
            doc_id=str(doc.id),
        )
        doc.chunk_count = chunks
        db.commit()
        db.refresh(doc)
    except Exception as exc:
        db.rollback()
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to index document: {exc}") from exc

    return DocumentOut(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        category_id=doc.category_id,
        category_name=category.name,
        chunk_count=doc.chunk_count,
        uploaded_at=doc.uploaded_at,
    )


@router.patch("/documents/{doc_id}", response_model=DocumentOut)
def reassign_document_category(
    doc_id: int,
    payload: DocumentReassignRequest,
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> DocumentOut:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    category = db.get(Category, payload.category_id)
    if category is None:
        raise HTTPException(status_code=404, detail="Target category not found.")

    doc.category_id = category.id
    db.commit()
    db.refresh(doc)
    _update_chromadb_category_for_doc(doc.id, category.name)

    return DocumentOut(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        category_id=doc.category_id,
        category_name=category.name,
        chunk_count=doc.chunk_count,
        uploaded_at=doc.uploaded_at,
    )


@router.delete("/documents/{doc_id}")
def delete_document(
    doc_id: int,
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    delete_document_chunks(str(doc.id))

    file_path = _resolve_doc_path(doc.stored_path).resolve()
    docs_root = settings.documents_path.resolve()
    if file_path.is_relative_to(docs_root) and file_path.exists():
        file_path.unlink(missing_ok=True)

    filename = doc.filename
    db.delete(doc)
    db.commit()
    return {"status": "deleted", "filename": filename}


@router.post("/reindex")
def reindex_all_documents(
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Rebuild the entire ChromaDB collection from every Document in SQLite."""
    collection = reset_collection()
    docs = db.scalars(select(Document).order_by(Document.id.asc())).all()

    total_chunks = 0
    indexed_count = 0
    errors: list[dict[str, str]] = []

    for doc in docs:
        file_path = _resolve_doc_path(doc.stored_path)
        if not file_path.exists():
            doc.chunk_count = 0
            errors.append({"filename": doc.filename, "error": "Source file missing on disk."})
            continue
        try:
            count = index_document(
                file_path=file_path,
                category=doc.category.name,
                source_name=doc.filename,
                doc_id=str(doc.id),
                collection=collection,
            )
            doc.chunk_count = count
            total_chunks += count
            indexed_count += 1
        except Exception as exc:
            doc.chunk_count = 0
            errors.append({"filename": doc.filename, "error": str(exc)})

    db.commit()
    return {
        "status": "reindexed",
        "documents_indexed": indexed_count,
        "total_chunks": total_chunks,
        "errors": errors,
    }


# --- Chat Logs & Thread Inspection --------------------------------------------


def _apply_log_filters(
    stmt,
    *,
    fallback_used: bool | None = None,
    crisis_triggered: bool | None = None,
    category: str | None = None,
    feedback: str | None = None,
    search: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
):
    if fallback_used is not None:
        stmt = stmt.where(ChatLog.fallback_used == fallback_used)
    if crisis_triggered is not None:
        stmt = stmt.where(ChatLog.crisis_triggered == crisis_triggered)
    if category:
        stmt = stmt.where(ChatLog.matched_category == category)
    if feedback:
        stmt = stmt.where(ChatLog.feedback == feedback)
    if search and search.strip():
        term = f"%{search.strip()}%"
        stmt = stmt.where(or_(ChatLog.user_message.ilike(term), ChatLog.answer.ilike(term)))
    if date_from:
        try:
            dt_from = datetime.combine(datetime.fromisoformat(date_from).date(), time.min, tzinfo=timezone.utc)
            stmt = stmt.where(ChatLog.timestamp >= dt_from)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid date_from format (use YYYY-MM-DD).") from exc
    if date_to:
        try:
            dt_to = datetime.combine(datetime.fromisoformat(date_to).date(), time.max, tzinfo=timezone.utc)
            stmt = stmt.where(ChatLog.timestamp <= dt_to)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid date_to format (use YYYY-MM-DD).") from exc
    return stmt


def _to_chat_log_item(row: ChatLog) -> ChatLogItem:
    return ChatLogItem(
        id=row.id,
        session_id=row.session_id,
        timestamp=row.timestamp,
        user_message=row.user_message,
        answer=row.answer,
        matched_category=row.matched_category,
        score=row.score,
        sources=_parse_sources(row.sources_json),
        fallback_used=row.fallback_used,
        crisis_triggered=row.crisis_triggered,
        mode=row.mode,
        safety_reason=row.safety_reason,
        feedback=row.feedback,
    )


@router.get("/logs", response_model=list[ChatLogItem])
def list_chat_logs(
    response: Response,
    fallback_used: bool | None = None,
    crisis_triggered: bool | None = None,
    category: str | None = None,
    feedback: str | None = None,
    search: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[ChatLogItem]:
    base_stmt = _apply_log_filters(
        select(ChatLog),
        fallback_used=fallback_used,
        crisis_triggered=crisis_triggered,
        category=category,
        feedback=feedback,
        search=search,
        date_from=date_from,
        date_to=date_to,
    )
    total_count = int(db.scalar(select(func.count()).select_from(base_stmt.subquery())) or 0)
    response.headers["X-Total-Count"] = str(total_count)

    rows = db.scalars(
        base_stmt.order_by(ChatLog.timestamp.desc(), ChatLog.id.desc()).offset(offset).limit(limit)
    ).all()
    return [_to_chat_log_item(row) for row in rows]


@router.get("/logs/export")
def export_chat_logs_csv(
    fallback_used: bool | None = None,
    crisis_triggered: bool | None = None,
    category: str | None = None,
    feedback: str | None = None,
    search: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Response:
    """Export filtered chat logs as a downloadable CSV report."""
    stmt = _apply_log_filters(
        select(ChatLog),
        fallback_used=fallback_used,
        crisis_triggered=crisis_triggered,
        category=category,
        feedback=feedback,
        search=search,
        date_from=date_from,
        date_to=date_to,
    ).order_by(ChatLog.timestamp.desc(), ChatLog.id.desc())

    rows = db.scalars(stmt).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "session_id",
            "timestamp",
            "mode",
            "matched_category",
            "score",
            "fallback_used",
            "crisis_triggered",
            "safety_reason",
            "feedback",
            "user_message",
            "answer",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.id,
                r.session_id,
                r.timestamp.isoformat(),
                r.mode,
                r.matched_category or "",
                r.score if r.score is not None else "",
                r.fallback_used,
                r.crisis_triggered,
                r.safety_reason or "",
                r.feedback or "",
                r.user_message,
                r.answer,
            ]
        )

    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="chat_logs.csv"'},
    )


@router.get("/logs/session/{session_id}", response_model=list[ChatLogItem])
def get_conversation_by_session(
    session_id: str,
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[ChatLogItem]:
    rows = db.scalars(
        select(ChatLog)
        .where(ChatLog.session_id == session_id)
        .order_by(ChatLog.timestamp.asc(), ChatLog.id.asc())
    ).all()
    if not rows:
        raise HTTPException(status_code=404, detail="Conversation session not found.")

    return [_to_chat_log_item(row) for row in rows]


# --- Settings & Stats ---------------------------------------------------------


@router.get("/settings", response_model=SettingsOut)
def get_admin_settings(
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> SettingsOut:
    return SettingsOut(**get_runtime_settings(db))


@router.put("/settings", response_model=SettingsOut)
def update_admin_settings(
    payload: SettingsUpdateRequest,
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> SettingsOut:
    updated = upsert_runtime_settings(
        db,
        {
            "similarity_threshold": str(round(payload.similarity_threshold, 4)),
            "fallback_enabled": "true" if payload.fallback_enabled else "false",
            "system_prompt": payload.system_prompt.strip(),
            "helpline_text": payload.helpline_text.strip(),
        },
    )
    return SettingsOut(**updated)


@router.get("/stats", response_model=StatsOut)
def get_admin_stats(
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
) -> StatsOut:
    total = int(db.scalar(select(func.count(ChatLog.id))) or 0)
    rag_count = int(db.scalar(select(func.count(ChatLog.id)).where(ChatLog.mode == "rag")) or 0)
    fallback_count = int(
        db.scalar(select(func.count(ChatLog.id)).where(ChatLog.fallback_used.is_(True))) or 0
    )
    crisis_count = int(
        db.scalar(select(func.count(ChatLog.id)).where(ChatLog.crisis_triggered.is_(True))) or 0
    )
    no_answer_count = int(db.scalar(select(func.count(ChatLog.id)).where(ChatLog.mode == "no_answer")) or 0)

    def _pct(count: int) -> float:
        return round((count / total) * 100.0, 1) if total > 0 else 0.0

    cat_rows = db.execute(
        select(ChatLog.matched_category, func.count(ChatLog.id))
        .where(ChatLog.matched_category.is_not(None))
        .group_by(ChatLog.matched_category)
    ).all()
    chats_per_category = {str(cat): int(cnt) for cat, cnt in cat_rows}

    return StatsOut(
        total_chats=total,
        rag_count=rag_count,
        fallback_count=fallback_count,
        crisis_count=crisis_count,
        no_answer_count=no_answer_count,
        rag_percentage=_pct(rag_count),
        fallback_percentage=_pct(fallback_count),
        crisis_percentage=_pct(crisis_count),
        chats_per_category=chats_per_category,
    )
