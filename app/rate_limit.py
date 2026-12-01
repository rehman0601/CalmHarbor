"""Lightweight in-memory sliding-window rate limiter (zero extra dependencies)."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Callable

from fastapi import HTTPException, Request, status

from app.config import settings


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window request limiter."""

    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, max_requests: int, window_seconds: int) -> tuple[bool, int]:
        """Record a request for `key`; return `(allowed, retry_after_seconds)`."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            bucket = self._events[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= max_requests:
                retry_after = max(1, int(bucket[0] + window_seconds - now) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all tracked request timestamps (useful in tests)."""
        with self._lock:
            self._events.clear()


rate_limiter = SlidingWindowRateLimiter()


def client_ip_from_request(request: Request) -> str:
    """Resolve best-effort client IP respecting `X-Forwarded-For` if present."""
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


def rate_limit_dependency(scope: str, max_requests: int, window_seconds: int = 60) -> Callable[[Request], None]:
    """Create a FastAPI dependency enforcing `max_requests` per `window_seconds` per IP."""

    def _dependency(request: Request) -> None:
        if not settings.rate_limit_enabled:
            return
        ip = client_ip_from_request(request)
        allowed, retry_after = rate_limiter.check(f"{scope}:{ip}", max_requests, window_seconds)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded for {scope}. Please retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

    return _dependency
