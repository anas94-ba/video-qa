from types import SimpleNamespace

import pytest

from app import config
from app.errors import AppError
from app.ratelimit import RateLimiter, client_ip


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def request(headers, host="1.2.3.4"):
    return SimpleNamespace(headers=headers, client=SimpleNamespace(host=host) if host else None)


def test_allows_up_to_the_limit_then_blocks():
    limiter = RateLimiter(2, 60, Clock())
    limiter.check("a")
    limiter.check("a")
    with pytest.raises(AppError) as exc:
        limiter.check("a")
    assert exc.value.code == "TOO_MANY_REQUESTS"
    assert exc.value.status == 429


def test_window_slides_and_allows_again():
    clock = Clock()
    limiter = RateLimiter(1, 60, clock)
    limiter.check("a")
    clock.now += 61
    limiter.check("a")


def test_clients_are_counted_separately():
    limiter = RateLimiter(1, 60, Clock())
    limiter.check("a")
    limiter.check("b")


def test_message_says_how_long_to_wait():
    clock = Clock()
    limiter = RateLimiter(1, 60, clock)
    limiter.check("a")
    clock.now += 10
    with pytest.raises(AppError) as exc:
        limiter.check("a")
    assert "50 seconds" in exc.value.message


def test_zero_limit_turns_it_off():
    limiter = RateLimiter(0, 60, Clock())
    for _ in range(100):
        limiter.check("a")


def test_forwarded_header_is_ignored_by_default(monkeypatch):
    monkeypatch.setattr(config, "TRUST_PROXY", False)
    assert client_ip(request({"x-forwarded-for": "6.6.6.6"})) == "1.2.3.4"


def test_trusted_proxy_uses_the_address_it_appended(monkeypatch):
    monkeypatch.setattr(config, "TRUST_PROXY", True)
    assert client_ip(request({"x-forwarded-for": "6.6.6.6, 9.9.9.9"}, "10.0.0.1")) == "9.9.9.9"


def test_missing_client_is_unknown(monkeypatch):
    monkeypatch.setattr(config, "TRUST_PROXY", False)
    assert client_ip(request({}, host=None)) == "unknown"