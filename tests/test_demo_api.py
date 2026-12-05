import pytest
from fastapi.testclient import TestClient

from app import config, rag
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    rag.INDEX.clear()
    return TestClient(app)


def test_health_reports_demo_mode(client):
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["demo_mode"] is True


def test_index_then_ask_over_http(client):
    r = client.post("/api/index", json={"url": "demoRagEn01"})
    assert r.status_code == 200
    assert r.json()["chunks"] == 10

    r = client.post("/api/ask", json={
        "video_id": "demoRagEn01",
        "question": "What is hybrid search?",
        "history": [],
    })
    assert r.status_code == 200
    assert [s["label"] for s in r.json()["sources"]] == ["03:00"]


def test_ask_before_index_is_a_clean_error(client):
    r = client.post("/api/ask", json={"video_id": "demoRagEn01", "question": "hi"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "NOT_INDEXED"


def test_non_sample_video_is_rejected_with_a_clear_code(client):
    r = client.post("/api/index", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "DEMO_ONLY_SAMPLES"
