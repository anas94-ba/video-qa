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
