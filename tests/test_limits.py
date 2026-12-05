import subprocess
from types import SimpleNamespace

import pytest

from app import transcript
from app.errors import AppError
from app.utils import ensure_within_limit


def test_within_limit_passes():
    ensure_within_limit(60 * 60, 60)  # exactly at the limit is allowed


def test_over_limit_raises_with_code_and_numbers():
    with pytest.raises(AppError) as exc:
        ensure_within_limit(61 * 60, 60)
    assert exc.value.code == "VIDEO_TOO_LONG"
    assert exc.value.status == 422
    assert "61" in exc.value.message and "60" in exc.value.message


def test_zero_disables_the_limit():
    ensure_within_limit(10**7, 0)


def test_video_seconds_parses_yt_dlp_output(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="5400\n"))
    assert transcript._video_seconds("dQw4w9WgXcQ") == 5400.0


def test_unknown_duration_is_unsupported(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="NA\n"))
    with pytest.raises(AppError) as exc:
        transcript._video_seconds("dQw4w9WgXcQ")
    assert exc.value.code == "VIDEO_UNSUPPORTED"