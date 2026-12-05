"""Tiny in-memory sliding-window rate limiter, one counter per client."""
import math
import threading
import time
from collections import deque

from . import config
from .errors import AppError


class RateLimiter:
    """Allow `limit` calls per `window_seconds` for each key. A limit of 0 turns it off."""

    def __init__(self, limit: int, window_seconds: int, clock=time.monotonic):
        self.limit = limit
        self.window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        if self.limit <= 0:
            return
        now = self._clock()
        with self._lock:
            if len(self._hits) > 5000:  # forget clients that went quiet
                for k in [k for k, h in self._hits.items() if not h or now - h[-1] >= self.window]:
                    del self._hits[k]
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                wait = max(1, math.ceil(self.window - (now - hits[0])))
                raise AppError(
                    "TOO_MANY_REQUESTS",
                    f"Too many requests. Try again in {wait} seconds.",
                    429,
                )
            hits.append(now)


def client_ip(request) -> str:
    """Caller's IP. Behind one trusted reverse proxy, use the address that proxy appended."""
    if config.TRUST_PROXY:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"