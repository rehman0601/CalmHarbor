"""Admin password verification and HTTP-only signed session cookie auth."""

from __future__ import annotations

from typing import Any

import bcrypt
from fastapi import Depends, HTTPException, Request, Response, status
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import AdminUser

SESSION_COOKIE_NAME = "psych_admin_session"
CHAT_COOKIE_NAME = "psych_chat_sessions"


def hash_password(plain_password: str) -> str:
    """Hash an admin password with bcrypt."""
    return bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))


def _get_serializer(salt: str = "psych-admin-session") -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(settings.secret_key, salt=salt)


def create_session_token(admin_user: AdminUser) -> str:
    """Sign a compact session payload for the HTTP-only cookie."""
    return _get_serializer().dumps({"uid": admin_user.id, "username": admin_user.username})


def decode_session_token(token: str) -> dict[str, Any] | None:
    """Validate signature and expiry of a session token."""
    max_age = settings.session_expire_hours * 3600
    try:
        data = _get_serializer().loads(token, max_age=max_age)
        return data if isinstance(data, dict) else None
    except (BadSignature, SignatureExpired):
        return None


def is_https_request(request: Request | None) -> bool:
    """Detect HTTPS directly or behind reverse proxies (HF Spaces, Render, etc.)."""
    if settings.cookie_secure:
        return True
    if request is None:
        return False
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return forwarded == "https" or request.url.scheme == "https"


def set_session_cookie(response: Response, token: str, request: Request | None = None) -> None:
    """Attach the signed HTTP-only session cookie to the login response."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        max_age=settings.session_expire_hours * 3600,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    """Remove the admin session cookie on logout."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def get_authorized_chat_sessions(request: Request) -> list[str]:
    """Read signed chat session IDs owned by this browser cookie."""
    raw = request.cookies.get(CHAT_COOKIE_NAME)
    if not raw:
        return []
    try:
        data = _get_serializer("psych-chat-session").loads(raw, max_age=30 * 86400)
        if isinstance(data, list):
            return [str(s) for s in data]
    except (BadSignature, SignatureExpired):
        pass
    return []


def build_chat_cookie_value(request: Request, session_id: str) -> str:
    """Return a newly signed cookie value including `session_id` (capped to last 10)."""
    existing = get_authorized_chat_sessions(request)
    if session_id not in existing:
        existing.append(session_id)
    trimmed = existing[-10:]
    return _get_serializer("psych-chat-session").dumps(trimmed)


def set_chat_session_cookie(response: Response, request: Request, session_id: str) -> None:
    """Set signed HTTP-only ownership cookie for the user's chat session IDs."""
    token = build_chat_cookie_value(request, session_id)
    response.set_cookie(
        key=CHAT_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        max_age=30 * 86400,
        path="/",
    )


def is_admin_authenticated(request: Request, db: Session) -> bool:
    """Return True if the request carries a valid admin session cookie."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return False
    payload = decode_session_token(token)
    if not payload or "uid" not in payload:
        return False
    return db.get(AdminUser, int(payload["uid"])) is not None


def require_admin(
    request: Request,
    db: Session = Depends(get_db),
) -> AdminUser:
    """FastAPI dependency enforcing an authenticated admin session."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin authentication required.",
        )

    payload = decode_session_token(token)
    if not payload or "uid" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired or invalid. Please log in again.",
        )

    admin = db.get(AdminUser, int(payload["uid"]))
    if admin is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin account not found.",
        )
    return admin
