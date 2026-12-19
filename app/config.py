"""Settings read from environment / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str) -> str:
    """Env var, or the default when it is unset or blank (e.g. `TOP_K=` in a .env file)."""
    value = os.getenv(name, "").strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    value = _env(name, str(default))
    try:
        return int(value)
    except ValueError:
        raise RuntimeError(f"{name} must be an integer, got {value!r}") from None


ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
STATIC_DIR = ROOT / "static"
DEMO_MODE = _env("DEMO_MODE", "0").lower() in ("1", "true", "yes")  # offline: sample videos, no Gemini
CHAT_MODEL = _env("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = "demo-hash-v1" if DEMO_MODE else _env("GEMINI_EMBED_MODEL", "gemini-embedding-001")
CHUNK_SECONDS = _env_int("CHUNK_SECONDS", 45)
TOP_K = _env_int("TOP_K", 6)
MAX_VIDEO_MINUTES = _env_int("MAX_VIDEO_MINUTES", 180)  # 0 = no limit
MAX_AUDIO_MINUTES = _env_int("MAX_AUDIO_MINUTES", 60)  # videos without captions; 0 = no limit
RATE_LIMIT_INDEX_PER_HOUR = _env_int("RATE_LIMIT_INDEX_PER_HOUR", 10)  # per IP; 0 = off
RATE_LIMIT_ASK_PER_MINUTE = _env_int("RATE_LIMIT_ASK_PER_MINUTE", 10)  # per IP; 0 = off
TRUST_PROXY = _env("TRUST_PROXY", "0").lower() in ("1", "true", "yes")  # behind one reverse proxy
MAX_HISTORY = 4
MAX_QUESTION_CHARS = 1000


def api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()