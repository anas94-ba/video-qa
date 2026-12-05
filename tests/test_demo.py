import numpy as np
import pytest

from app import cache, config, demo, rag
from app.errors import AppError


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(config, "EMBED_MODEL", "demo-hash-v1")
    rag.INDEX.clear()


def labels(result):
    return [s["label"] for s in result["sources"]]


def test_tokens_drop_stop_words_and_arabic_marks():
    assert demo.tokens("What is the Overlap?") == ["overlap"]
    assert demo.tokens("الإطارُ المنطقيّ") == demo.tokens("إطار منطقي")


def test_arabic_marks_do_not_split_words():
    assert demo.tokens("خطّط") == ["خطط"]


def test_embeddings_are_deterministic_and_normalised():
    a = demo.embed(["chunk overlap", "chunk overlap"])
    assert np.allclose(a[0], a[1])
    assert np.isclose(np.linalg.norm(a[0]), 1.0)


def test_unknown_video_lists_the_samples():
    with pytest.raises(AppError) as exc:
        rag.index_video("abcdefghijk")
    assert exc.value.code == "DEMO_ONLY_SAMPLES"
    assert "demoRagEn01" in exc.value.message


def test_english_question_cites_the_right_minute():
    rag.index_video("demoRagEn01")
    result = rag.answer_question("demoRagEn01", "What overlap between chunks does the speaker suggest?", [])
    assert labels(result) == ["01:00"]
    assert "[01:00]" in result["answer"]


def test_second_english_question():
    rag.index_video("demoRagEn01")
    result = rag.answer_question("demoRagEn01", "Which metrics measure retrieval quality?", [])
    assert labels(result) == ["05:00"]


def test_arabic_question_cites_the_right_minute():
    rag.index_video("demoMealAr1")
    result = rag.answer_question("demoMealAr1", "ما هي آلية الشكاوى؟", [])
    assert labels(result) == ["05:00"]
    assert "وضع تجريبي" in result["answer"]


def test_unanswerable_question_cites_nothing():
    rag.index_video("demoRagEn01")
    result = rag.answer_question("demoRagEn01", "What is the capital of France?", [])
    assert result["sources"] == []
    assert "could not find" in result["answer"]


def test_demo_index_is_cached_with_the_demo_model():
    rag.index_video("demoRagEn01")
    rag.INDEX.clear()
    assert cache.load("demoRagEn01") is not None
    assert rag.get_index("demoRagEn01") is not None


def test_arabic_baseline_question():
    rag.index_video("demoMealAr1")
    result = rag.answer_question("demoMealAr1", "ما هو خط الأساس؟", [])
    assert labels(result) == ["02:00"]


def test_arabic_unanswerable_question_cites_nothing():
    rag.index_video("demoMealAr1")
    result = rag.answer_question("demoMealAr1", "كم عدد سكان اليابان؟", [])
    assert result["sources"] == []
    assert "لم أجد" in result["answer"]
