"""SQLite database engine, session dependency, and startup seeding helpers."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

import logging

import bcrypt
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import (
    BASE_DIR,
    DEFAULT_CATEGORIES,
    DEFAULT_SYSTEM_PROMPT,
    format_helplines_text,
    settings,
)
from app.models import AdminUser, AppSetting, Base, Category, Document
from ingestion.indexer import index_document, resolve_category_name
from ingestion.loader import is_supported_file


def _build_engine(database_url: str | None = None):
    url = database_url or settings.resolved_database_url
    if url.startswith("sqlite:///"):
        db_file = url[len("sqlite:///") :]
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    return create_engine(
        url,
        connect_args={"check_same_thread": False} if url.startswith("sqlite") else {},
    )


engine = _build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_db() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session per FastAPI request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _default_settings_map() -> dict[str, str]:
    return {
        "similarity_threshold": str(settings.default_similarity_threshold),
        "fallback_enabled": "true" if settings.default_fallback_enabled else "false",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "helpline_text": format_helplines_text(),
    }


def get_runtime_settings(db: Session) -> dict[str, Any]:
    """Read configurable RAG/safety settings from SQLite, falling back to defaults."""
    defaults = _default_settings_map()
    rows = {row.key: row.value for row in db.scalars(select(AppSetting)).all()}

    raw_threshold = rows.get("similarity_threshold", defaults["similarity_threshold"])
    try:
        threshold = max(0.0, min(1.0, float(raw_threshold)))
    except ValueError:
        threshold = settings.default_similarity_threshold

    raw_fallback = rows.get("fallback_enabled", defaults["fallback_enabled"]).strip().lower()
    fallback_enabled = raw_fallback in {"true", "1", "yes", "on"}

    return {
        "similarity_threshold": threshold,
        "fallback_enabled": fallback_enabled,
        "system_prompt": rows.get("system_prompt", defaults["system_prompt"]),
        "helpline_text": rows.get("helpline_text", defaults["helpline_text"]),
    }


def upsert_runtime_settings(db: Session, updates: dict[str, str]) -> dict[str, Any]:
    """Persist updated runtime settings into SQLite `app_settings`."""
    for key, val in updates.items():
        existing = db.get(AppSetting, key)
        if existing is None:
            db.add(AppSetting(key=key, value=val))
        else:
            existing.value = val
    db.commit()
    return get_runtime_settings(db)


def _seed_existing_documents(db: Session) -> None:
    """Register pre-existing files in `data/documents/<category>/` on an empty DB."""
    if db.scalars(select(Document).limit(1)).first() is not None:
        return

    docs_dir = settings.documents_path
    if not docs_dir.exists():
        return

    categories_by_name = {cat.name: cat for cat in db.scalars(select(Category)).all()}
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or not is_supported_file(path):
            continue
        rel_parts = path.relative_to(docs_dir).parts
        if len(rel_parts) < 2:
            continue

        cat_name = resolve_category_name(rel_parts[0])
        category = categories_by_name.get(cat_name)
        if category is None:
            category = Category(name=cat_name)
            db.add(category)
            db.flush()
            categories_by_name[cat_name] = category

        try:
            rel_stored = str(path.relative_to(BASE_DIR))
        except ValueError:
            rel_stored = str(path)
        doc = Document(
            filename=path.name,
            stored_path=rel_stored,
            file_type=path.suffix.lower().lstrip("."),
            category_id=category.id,
            chunk_count=0,
        )
        db.add(doc)
        db.flush()

        try:
            doc.chunk_count = index_document(
                file_path=path,
                category=category.name,
                source_name=doc.filename,
                doc_id=str(doc.id),
            )
        except Exception:
            doc.chunk_count = 0

    db.commit()


def _ensure_chat_log_columns(target_engine) -> None:
    """Safely add newer audit/feedback columns to pre-existing SQLite databases."""
    inspector = inspect(target_engine)
    if "chat_logs" not in inspector.get_table_names():
        return
    existing_cols = {col["name"] for col in inspector.get_columns("chat_logs")}
    statements: list[str] = []
    if "safety_reason" not in existing_cols:
        statements.append("ALTER TABLE chat_logs ADD COLUMN safety_reason VARCHAR(255)")
    if "feedback" not in existing_cols:
        statements.append("ALTER TABLE chat_logs ADD COLUMN feedback VARCHAR(20)")
    if statements:
        with target_engine.begin() as conn:
            for stmt in statements:
                conn.execute(text(stmt))


def init_db_and_seed(db_session: Session | None = None) -> None:
    """Create tables and seed default categories, settings, admin user, and docs."""
    target_engine = db_session.get_bind() if db_session is not None else engine
    Base.metadata.create_all(bind=target_engine)
    _ensure_chat_log_columns(target_engine)

    if settings.secret_key_was_placeholder or settings.admin_password.startswith("replace-with-"):
        logging.getLogger(__name__).warning(
            "Placeholder SECRET_KEY or ADMIN_PASSWORD detected; set strong secrets in .env or host secrets before public deployment."
        )

    own_session = db_session is None
    db = db_session or SessionLocal()
    try:
        # 1. Seed default 4 categories if categories table is empty.
        if db.scalars(select(Category).limit(1)).first() is None:
            for name in DEFAULT_CATEGORIES:
                db.add(Category(name=name))
            db.commit()

        # 2. Seed initial admin user from .env if no admin exists yet.
        if db.scalars(select(AdminUser).limit(1)).first() is None:
            pw_hash = bcrypt.hashpw(
                settings.admin_password.encode("utf-8"),
                bcrypt.gensalt(),
            ).decode("utf-8")
            db.add(AdminUser(username=settings.admin_username, password_hash=pw_hash))
            db.commit()

        # 3. Seed default AppSettings without overwriting admin customizations.
        for key, value in _default_settings_map().items():
            if db.get(AppSetting, key) is None:
                db.add(AppSetting(key=key, value=value))
        db.commit()

        # 4. Sync pre-existing files in data/documents/ on initial startup.
        _seed_existing_documents(db)
    finally:
        if own_session:
            db.close()
