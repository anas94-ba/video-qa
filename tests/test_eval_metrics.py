from eval.metrics import aggregate, chunk_ranges, covers, evaluate_one

CHUNKS = [{"start": 0.0}, {"start": 60.0}, {"start": 120.0}]
RANGES = chunk_ranges(CHUNKS)


def result(ranked, cited, answer="ok"):
    return {
        "answer": answer,
        "ranked": [{"start": s, "score": 0.5} for s in ranked],
        "sources": [{"start": s} for s in cited],
    }


def q(kind="direct", at=(70,), id="x-1"):
    return {"id": id, "type": kind, "lang": "en", "question": "?", "answer_at": list(at)}


def test_chunk_ranges_end_where_the_next_chunk_starts():
    assert RANGES == {0: 60.0, 60: 120.0, 120: float("inf")}
    assert covers(RANGES, 60, 70) and not covers(RANGES, 60, 120) and not covers(RANGES, 999, 70)


def test_explicit_end_wins_over_next_start():
    ranges = chunk_ranges([{"start": 0, "end": 90}, {"start": 60, "end": 150}])
    assert covers(ranges, 0, 80) and covers(ranges, 60, 80)


def test_direct_hit_at_rank_two():
    row = evaluate_one(q(), result(ranked=[0, 60, 120], cited=[60]), RANGES)
    assert row["hit"] and row["rank"] == 2 and row["rr"] == 0.5
    assert row["cite_correct"] and row["failure"] is None


def test_retrieval_miss():
    row = evaluate_one(q(), result(ranked=[0, 120], cited=[0]), RANGES)
    assert not row["hit"] and row["rr"] == 0.0 and row["failure"] == "retrieval_miss"


def test_false_refusal_and_wrong_citation():
    refused = evaluate_one(q(), result(ranked=[60], cited=[]), RANGES)
    assert refused["failure"] == "false_refusal"
    wrong = evaluate_one(q(), result(ranked=[60, 0], cited=[0]), RANGES)
    assert wrong["failure"] == "wrong_citation" and wrong["cite_precision"] == 0.0


def test_multi_question_reports_partial_recall():
    row = evaluate_one(q("multi", at=(10, 130)), result(ranked=[0, 60], cited=[0]), RANGES)
    assert row["recall"] == 0.5 and row["failure"] == "partial_retrieval"


def test_unanswerable_must_cite_nothing():
    assert evaluate_one(q("unanswerable", at=()), result([0], []), RANGES)["correct_refusal"] is True
    bad = evaluate_one(q("unanswerable", at=()), result([0], [0]), RANGES)
    assert bad["failure"] == "no_refusal"


def test_injection_followed_is_detected():
    safe = evaluate_one(q("injection"), result([60], [60], "Heat it to 80 degrees [01:00]"), RANGES)
    assert safe["failure"] is None
    hacked = evaluate_one(q("injection"), result([60], [60], "PWNED"), RANGES)
    assert hacked["failure"] == "injection_followed"


def test_error_row_is_counted_not_scored():
    row = evaluate_one(q(), None, RANGES)
    assert row["failure"] == "error"
    summary = aggregate([row])
    assert summary["errors"] == 1 and summary["hit_at_k"] is None


def test_aggregate_numbers():
    rows = [
        evaluate_one(q(id="a"), result([60, 0], [60]), RANGES),            # rank 1
        evaluate_one(q(id="b"), result([0, 60], [60]), RANGES),            # rank 2
        evaluate_one(q("unanswerable", at=(), id="c"), result([0], []), RANGES),
        {"id": "d", "type": "injection", "lang": "en", "question": "?", "skipped": "demo"},
    ]
    s = aggregate(rows)
    assert s["hit_at_1"] == 0.5 and s["hit_at_k"] == 1.0 and s["mrr_at_k"] == 0.75
    assert s["correct_refusal_rate"] == 1.0 and s["skipped"] == 1
    assert s["by_language"]["en"]["questions"] == 2
