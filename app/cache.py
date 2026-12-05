"""On-disk embedding cache: one JSON file per video, plus metadata to spot stale entries."""
import json
import logging
import os
from pathlib import Path

import numpy as np

from . import config

log = logging.getLogger("askvideo")
CACHE_VERSION = 1


def meta() -> dict:
    """Settings the cached vectors depend on. A different value means the cache is stale."""
    return {
        "version": CACHE_VERSION,
        "embed_model": config.EMBED_MODEL,
        "chunk_seconds": config.CHUNK_SECONDS,
    }


def path_for(video_id: str) -> Path:
    return config.CACHE_DIR / f"{video_id}.json"


def load(video_id: str):
    """Return {"chunks", "vecs"}, or None when missing, corrupt or built with other settings."""
    path = path_for(video_id)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text("utf-8"))
        if data.get("meta") != meta():
            log.info("Cache for %s was built with other settings; it will be rebuilt", video_id)
            return None
        vecs = np.array(data["vecs"], dtype=np.float32)
        chunks = data["chunks"]
        if vecs.ndim != 2 or len(vecs) != len(chunks) or not chunks:
            raise ValueError("cache shape mismatch")
        return {"chunks": chunks, "vecs": vecs}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.warning("Corrupt cache for %s (%s); rebuilding", video_id, e)
        path.unlink(missing_ok=True)
        return None


def save(video_id: str, chunks: list[dict], vecs: np.ndarray) -> None:
    """Write via a temp file and rename, so a crash never leaves a half-written cache."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = path_for(video_id)
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(
            json.dumps({"meta": meta(), "chunks": chunks, "vecs": vecs.tolist()}), "utf-8")
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise