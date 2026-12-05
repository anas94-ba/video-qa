import json

import numpy as np
import pytest

from app import cache, config

CHUNKS = [{"start": 0.0, "text": "a"}, {"start": 50.0, "text": "b"}]
VECS = np.array([[1, 0], [0, 1]], dtype=np.float32)


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")


def test_roundtrip():
    cache.save("vid", CHUNKS, VECS)
    got = cache.load("vid")
    assert got["chunks"] == CHUNKS
    assert np.allclose(got["vecs"], VECS)


def test_missing_returns_none():
    assert cache.load("nope") is None


def test_changed_embed_model_invalidates_cache(monkeypatch):
    cache.save("vid", CHUNKS, VECS)
    monkeypatch.setattr(config, "EMBED_MODEL", "another-model")
    assert cache.load("vid") is None


def test_changed_chunk_seconds_invalidates_cache(monkeypatch):
    cache.save("vid", CHUNKS, VECS)
    monkeypatch.setattr(config, "CHUNK_SECONDS", config.CHUNK_SECONDS + 15)
    assert cache.load("vid") is None


def test_legacy_cache_without_meta_is_rebuilt():
    config.CACHE_DIR.mkdir(parents=True)
    legacy = {"chunks": CHUNKS, "vecs": VECS.tolist()}
    (config.CACHE_DIR / "vid.json").write_text(json.dumps(legacy), "utf-8")
    assert cache.load("vid") is None


def test_corrupt_file_is_deleted():
    config.CACHE_DIR.mkdir(parents=True)
    path = config.CACHE_DIR / "vid.json"
    path.write_text("{not json", "utf-8")
    assert cache.load("vid") is None
    assert not path.exists()


def test_save_leaves_no_temp_file():
    cache.save("vid", CHUNKS, VECS)
    assert [p.name for p in config.CACHE_DIR.iterdir()] == ["vid.json"]