import json

import pytest

from eval import run_eval


def test_question_file_is_well_formed():
    questions = run_eval.load_questions()
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)) and len(questions) >= 20
    for q in questions:
        assert q["type"] in {"direct", "multi", "unanswerable", "injection"}
        assert bool(q["answer_at"]) == (q["type"] != "unanswerable")
    assert {q["lang"] for q in questions} == {"ar", "en"}


def test_demo_run_end_to_end(tmp_path):
    report = run_eval.run(cache_dir=tmp_path / "cache", log=lambda *a: None)
    s = report["summary"]
    assert report["mode"] == "demo"
    assert s["errors"] == 0 and s["skipped"] == 2          # injection needs a real model
    assert s["hit_at_k"] >= 0.8                             # catches a broken retriever
    assert s["correct_refusal_rate"] == 1.0
    json.dumps(report, ensure_ascii=False)                  # the report must be serialisable


def test_only_filter_runs_selected_questions(tmp_path):
    report = run_eval.run(only={"en-04", "ar-03"}, cache_dir=tmp_path / "cache", log=lambda *a: None)
    assert [r["id"] for r in report["results"]] == ["en-04", "ar-03"]


def test_repeat_runs_every_question_n_times(tmp_path):
    report = run_eval.run(only={"en-04", "ar-03"}, repeat=3, cache_dir=tmp_path / "cache", log=lambda *a: None)
    assert len(report["results"]) == 6 and report["settings"]["repeat"] == 3
    assert report["summary"]["questions"] == 2 and report["summary"]["runs"] == 6
    assert report["stability"]["flaky"] == {}          # demo mode is deterministic


def test_price_lookup(tmp_path):
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"checked": "2026-12-10", "source": "test",
                                  "models": {"m1": {"input": 1.0, "output": 2.0}}}), "utf-8")
    assert run_eval.load_price("m1", prices) == {"input": 1.0, "output": 2.0, "checked": "2026-12-10", "source": "test"}
    assert run_eval.load_price("unknown", prices) is None
    assert run_eval.load_price("m1", tmp_path / "missing.json") is None


def test_shipped_price_file_covers_the_default_comparison_models():
    for model in ("gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"):
        price = run_eval.load_price(model)
        assert price and price["input"] > 0 and price["output"] > price["input"]


def test_gemini_mode_reports_tokens_and_cost(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app import config, demo, rag

    class FakeModels:
        def generate_content(self, model, contents):
            meta = SimpleNamespace(prompt_token_count=1000, candidates_token_count=50, thoughts_token_count=10)
            return SimpleNamespace(text="Answer [01:00]", usage_metadata=meta)

    monkeypatch.setattr(config, "DEMO_MODE", False)
    monkeypatch.setattr(config, "api_key", lambda: "test-key")
    monkeypatch.setattr(config, "EMBED_MODEL", "fake-embed")
    monkeypatch.setattr(rag, "embed", lambda texts, task: demo.embed(texts))
    monkeypatch.setattr(rag, "client", lambda: SimpleNamespace(models=FakeModels()))

    model_before = config.CHAT_MODEL
    report = run_eval.run(only={"en-01", "en-02"}, chat_model="gemini-3.5-flash-lite", delay=0,
                          cache_dir=tmp_path / "cache", log=lambda *a: None)
    s = report["summary"]
    assert report["mode"] == "gemini" and report["settings"]["chat_model"] == "gemini-3.5-flash-lite"
    assert s["input_tokens_mean"] == 1000 and s["output_tokens_mean"] == 60 and s["thinking_tokens_mean"] == 10
    assert abs(s["cost_per_question_usd"] - (1000 * 0.30 + 60 * 2.50) / 1_000_000) < 1e-6
    assert s["retries_total"] == 0 and s["generate_ms_p50"] is not None
    assert config.CHAT_MODEL == model_before                         # run() restores the setting


def test_run_stops_after_repeated_errors(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app import config, demo, rag
    from app.errors import AppError

    class FailingModels:
        def generate_content(self, model, contents):
            raise AppError("RATE_LIMITED", "Gemini free-tier limit reached.", 429)

    monkeypatch.setattr(config, "DEMO_MODE", False)
    monkeypatch.setattr(config, "api_key", lambda: "test-key")
    monkeypatch.setattr(config, "EMBED_MODEL", "fake-embed")
    monkeypatch.setattr(rag, "embed", lambda texts, task: demo.embed(texts))
    monkeypatch.setattr(rag, "client", lambda: SimpleNamespace(models=FailingModels()))

    ids = {"en-01", "en-02", "en-03", "en-04", "en-05", "en-06"}
    report = run_eval.run(only=ids, delay=0, max_consecutive_errors=3, cache_dir=tmp_path / "cache",
                          log=lambda *a: None)
    assert len(report["results"]) == 3 and "3 errors in a row" in report["aborted"]
    assert report["summary"]["errors"] == 3 and report["summary"]["hit_at_k"] is None