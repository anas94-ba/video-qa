"""Offline demo mode (DEMO_MODE=1): sample transcripts, a hashing embedder and an extractive answer.

Nothing here needs the network or a Gemini key, so the app and the tests run anywhere.
It is a stand-in for the real pipeline, not a quality benchmark.
"""
import json
import re
import unicodedata
import zlib

import numpy as np

from . import config
from .errors import AppError
from .utils import fmt

DIMS = 4096  # wide enough that accidental hash collisions are rare
MIN_SCORE = 0.12  # below this similarity the "answer" says the transcript has nothing relevant
SAMPLES_DIR = config.ROOT / "data" / "samples"

_WORD = re.compile(r"\w+", re.UNICODE)
_ARABIC = re.compile(r"[\u0600-\u06FF]")
_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "and", "or", "for", "with",
    "what", "how", "why", "does", "do", "did", "it", "this", "that", "as", "by", "at", "be", "can", "from",
    "should", "would", "could", "which", "who", "when", "where", "about", "you", "we", "they", "there",
    "ما", "ماذا", "هو", "هي", "في", "من", "على", "إلى", "عن", "هذا", "هذه", "كيف", "لماذا", "هل", "أو",
    "أن", "التي", "الذي", "كان", "مع", "ثم", "قبل", "بعد",
}


def _strip_marks(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.replace("\u0640", "").replace("ى", "ي").replace("ة", "ه")


def _strip_article(word: str) -> str:
    return word[2:] if len(word) > 4 and word.startswith("ال") else word


def _token(word: str) -> str:
    return _strip_article(_strip_marks(word))


_STOP = {_token(w) for w in _STOP}


def tokens(text: str) -> list[str]:
    """Lower-case words without Arabic diacritics, the leading 'ال', or common stop words."""
    words = _WORD.findall(_strip_marks(text or ""))  # strip marks first: they would split words
    return [t for t in map(_strip_article, words) if t not in _STOP]


def embed(texts: list[str]) -> np.ndarray:
    """Deterministic bag-of-words vectors (signed hashing), L2-normalised like the real embedder."""
    out = np.zeros((len(texts), DIMS), dtype=np.float32)
    for row, text in enumerate(texts):
        for tok in tokens(text):
            h = zlib.crc32(tok.encode("utf-8"))
            out[row, h % DIMS] += 1.0 if (h >> 16) & 1 else -1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return out / norms


def sample_ids() -> list[str]:
    return sorted(p.stem for p in SAMPLES_DIR.glob("*.json"))


def sample_segments(video_id: str) -> list[dict]:
    """Transcript of a bundled sample video. The id is already validated as 11 safe characters."""
    path = SAMPLES_DIR / f"{video_id}.json"
    if not path.is_file():
        raise AppError(
            "DEMO_ONLY_SAMPLES",
            "Demo mode only has sample videos. Paste one of these ids: " + ", ".join(sample_ids()),
            404,
        )
    return json.loads(path.read_text("utf-8"))["segments"]


def answer(question: str, ranked: list[tuple[float, dict]]) -> str:
    """Quote the best excerpts with their [MM:SS] timestamps, as the real prompt asks the model to."""
    arabic = bool(_ARABIC.search(question))
    best = max((s for s, _ in ranked), default=0.0)
    good = [(s, c) for s, c in ranked if s >= MIN_SCORE and s >= best * 0.6]  # drop weak runners-up
    if not good:
        if arabic:
            return "لم أجد في النص ما يجيب عن هذا السؤال. (وضع تجريبي بدون نموذج لغوي)"
        return "I could not find this in the transcript. (Demo mode: no language model is used.)"
    head = ("وضع تجريبي بدون نموذج لغوي. أقرب مقاطع النص:" if arabic
            else "Demo mode (no language model). Closest transcript excerpts:")
    lines = []
    for _, c in good:
        text = c["text"] if len(c["text"]) <= 300 else c["text"][:300] + "…"
        lines.append(f"- {text} [{fmt(c['start'])}]")
    return head + "\n" + "\n".join(lines)
