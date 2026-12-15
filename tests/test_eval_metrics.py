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


def test_cost_uses_prices_per_million_tokens():
    from eval.metrics import cost_usd

    usage = {"input_tokens": 2000, "output_tokens": 500, "thinking_tokens": 100, "retries": 0}
    price = {"input": 0.30, "output": 2.50}
    assert abs(cost_usd(usage, price) - (2000 * 0.30 + 500 * 2.50) / 1_000_000) < 1e-12
    assert cost_usd(None, price) is None and cost_usd(usage, None) is None


def test_aggregate_reports_tokens_cost_and_timings():
    rows = []
    for i, (tin, tout, ms) in enumerate([(1000, 100, 1500), (3000, 300, 2500)]):
        row = evaluate_one(q(id=f"q{i}"), result([60], [60]), RANGES)
        row.update(usage={"input_tokens": tin, "output_tokens": tout, "thinking_tokens": 0, "retries": i},
                   cost_usd=0.001 * (i + 1), latency_ms=ms,
                   timings_ms={"retrieve": 100 * (i + 1), "generate": ms - 100})
        rows.append(row)
    s = aggregate(rows)
    assert s["input_tokens_mean"] == 2000 and s["output_tokens_mean"] == 200
    assert s["retries_total"] == 1
    assert s["cost_per_question_usd"] == 0.0015 and s["cost_total_usd"] == 0.003
    assert s["retrieve_ms_p50"] == 100 and s["generate_ms_p50"] == 1400


def test_demo_rows_have_no_tokens_or_cost():
    s = aggregate([evaluate_one(q(), result([60], [60]), RANGES)])
    assert s["input_tokens_mean"] is None and s["cost_per_question_usd"] is None


def test_stability_separates_flaky_from_stable_questions():
    from eval.metrics import stability

    def row(id, failure, rep):
        return {"id": id, "failure": failure, "repeat": rep}

    rows = [row("a", None, 0), row("a", None, 1), row("a", None, 2),
            row("b", None, 0), row("b", "wrong_citation", 1), row("b", None, 2),
            row("c", "retrieval_miss", 0), row("c", "retrieval_miss", 1), row("c", "retrieval_miss", 2),
            {"id": "d", "skipped": "demo"}]
    st = stability(rows)
    assert st["repeats"] == 3 and st["flaky"] == {"b": "2/3"} and st["always_fail"] == ["c"]
    assert st["always_pass"] == 0.333 and st["pass_rate"] == 0.556   # 1 of 3 questions always pass; 5 of 9 runs pass


def test_failed_calls_do_not_pollute_latency_or_stability():
    from eval.metrics import stability

    ok = evaluate_one(q(id="a"), result([60], [60]), RANGES)
    ok.update(latency_ms=2000)
    failed = evaluate_one(q(id="b"), None, RANGES)
    failed.update(latency_ms=127000, repeat=0)
    s = aggregate([ok, failed])
    assert s["errors"] == 1 and s["latency_ms_p95"] == 2000
    st = stability([ok, failed])
    assert st["always_fail"] == [] and st["always_pass"] == 1.0