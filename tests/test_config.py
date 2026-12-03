import pytest

from app import config


def test_blank_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("TOP_K", "")
    monkeypatch.setenv("GEMINI_CHAT_MODEL", "   ")
    assert config._env_int("TOP_K", 6) == 6
    assert config._env("GEMINI_CHAT_MODEL", "gemini-2.5-flash") == "gemini-2.5-flash"


def test_env_value_is_used(monkeypatch):
    monkeypatch.setenv("TOP_K", "9")
    assert config._env_int("TOP_K", 6) == 9


def test_non_integer_gives_clear_error(monkeypatch):
    monkeypatch.setenv("TOP_K", "many")
    with pytest.raises(RuntimeError, match="TOP_K must be an integer"):
        config._env_int("TOP_K", 6)