"""Evaluate retrieval, citations, refusals and prompt-injection resistance on the sample videos.

    python -m eval.run_eval --demo      # offline, no key: a smoke test, its numbers are NOT benchmarks
    python -m eval.run_eval             # real Gemini (needs GEMINI_API_KEY in .env): the numbers to report

Each question says where its answer lives (`answer_at`, in seconds), so the scores stay valid when
chunk size, overlap or retrieval change. Results are saved to eval/results/ (ignored by git).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .metrics import aggregate, chunk_ranges, cost_usd, evaluate_one, stability

HERE = Path(__file__).resolve().parent
QA_PATH = HERE / "qa.json"
RESULTS_DIR = HERE / "results"
CACHE_DIR = HERE / ".cache"
PRICES_PATH = HERE / "prices.json"


def load_questions(path: Path = QA_PATH, only: set[str] | None = None) -> list[dict]:
    questions = json.loads(Path(path).read_text("utf-8"))["questions"]
    return [q for q in questions if not only or q["id"] in only]


def load_price(model: str, path: Path = PRICES_PATH) -> dict | None:
    """Price per million tokens for a model, or None when the model is not in the price file."""
    try:
        data = json.loads(Path(path).read_text("utf-8"))
    except (OSError, ValueError):
        return None
    entry = data.get("models", {}).get(model)
    return {**entry, "checked": data.get("checked"), "source": data.get("source")} if entry else None


def run(qa_path: Path = QA_PATH, only: set[str] | None = None, top_k: int | None = None,
        delay: float | None = None, cache_dir: Path = CACHE_DIR, chat_model: str | None = None,
        repeat: int = 1, prices_path: Path = PRICES_PATH, max_consecutive_errors: int = 5,
        log=print) -> dict:
    # imported here so --demo can set DEMO_MODE before app.config reads the environment
    from app import config, demo, rag
    from app.errors import AppError

    mode = "demo" if config.DEMO_MODE else "gemini"
    if mode == "gemini" and not config.api_key():
        raise SystemExit("GEMINI_API_KEY is missing. Add it to .env, or use --demo for an offline smoke test.")
    if delay is None:
        delay = 0.0 if mode == "demo" else 6.0   # stay under the free-tier requests per minute

    saved = (config.CACHE_DIR, config.TOP_K, config.CHAT_MODEL)
    config.CACHE_DIR = Path(cache_dir)
    if top_k:
        config.TOP_K = top_k
    if chat_model:
        config.CHAT_MODEL = chat_model
    try:
        questions = load_questions(qa_path, only)
        chunks_of = {}
        for vid in sorted({q["video_id"] for q in questions}):
            rag.INDEX.pop(vid, None)
            item = rag.get_index(vid) or rag.index_segments(vid, demo.sample_segments(vid))
            chunks_of[vid] = chunk_ranges(item["chunks"])
            log(f"indexed {vid}: {len(item['chunks'])} chunks")

        price = load_price(config.CHAT_MODEL, prices_path) if mode == "gemini" else None
        if mode == "gemini" and not price:
            log(f"no price for {config.CHAT_MODEL} in {Path(prices_path).name}: cost will not be reported")

        rows, first, in_a_row, aborted = [], True, 0, None
        for rep in range(max(1, repeat)):
            for q in questions:
                if q["type"] == "injection" and mode == "demo":
                    rows.append({"id": q["id"], "type": q["type"], "lang": q.get("lang"), "repeat": rep,
                                 "question": q["question"], "skipped": "needs a real language model"})
                    continue
                if not first and delay:
                    time.sleep(delay)
                first = False
                started = time.perf_counter()
                try:
                    result, error = rag.answer_question(q["video_id"], q["question"], []), None
                except AppError as e:
                    result, error = None, f"{e.code}: {e.message}"
                row = evaluate_one(q, result, chunks_of[q["video_id"]])
                row["repeat"] = rep
                row["latency_ms"] = round((time.perf_counter() - started) * 1000)
                row["cost_usd"] = cost_usd(row.get("usage"), price)
                if error:
                    row["error"] = error
                rows.append(row)
                log(f"{q['id']:6} {row['failure'] or 'ok'}" + (f"  (run {rep + 1})" if repeat > 1 else ""))
                in_a_row = in_a_row + 1 if row["failure"] == "error" else 0
                if max_consecutive_errors and in_a_row >= max_consecutive_errors:
                    aborted = f"stopped after {in_a_row} errors in a row, last: {error}"
                    break
            if aborted:
                break

        return {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "settings": {"chat_model": config.CHAT_MODEL if mode == "gemini" else "demo-extractive",
                         "embed_model": config.EMBED_MODEL, "chunk_seconds": config.CHUNK_SECONDS,
                         "top_k": config.TOP_K, "repeat": max(1, repeat)},
            "pricing": price,
            "aborted": aborted,
            "summary": aggregate(rows),
            "stability": stability(rows) if repeat > 1 else None,
            "results": rows,
        }
    finally:
        config.CACHE_DIR, config.TOP_K, config.CHAT_MODEL = saved


def print_report(report: dict) -> None:
    s, cfg = report["summary"], report["settings"]
    if report.get("aborted"):
        print(f"\nABORTED: {report['aborted']}\nThe numbers below cover only the calls that completed. "
              "Try a larger --delay, wait for the quota to reset, or pick another model.")
    print(f"\nmode={report['mode']}  chunk={cfg['chunk_seconds']}s  top_k={cfg['top_k']}  "
          f"embed={cfg['embed_model']}  chat={cfg['chat_model']}")
    for key in ("hit_at_1", "hit_at_3", "hit_at_k", "mrr_at_k", "recall_at_k_multi", "citation_correct", "citation_precision",
                "false_refusal_rate", "correct_refusal_rate", "injection_pass_rate",
                "latency_ms_p50", "latency_ms_p95", "retrieve_ms_p50", "generate_ms_p50",
                "input_tokens_mean", "output_tokens_mean", "thinking_tokens_mean", "retries_total",
                "cost_per_question_usd", "cost_total_usd"):
        print(f"  {key:22} {s[key]}")
    if s["cost_per_question_usd"] is not None:
        print(f"  (about ${s['cost_per_question_usd'] * 1000:.2f} per 1,000 questions at paid-tier prices "
              f"checked {report['pricing']['checked']}; free-tier calls cost nothing)")
    if report.get("stability"):
        st = report["stability"]
        print(f"  stability over {st['repeats']} runs: pass_rate={st['pass_rate']} "
              f"passes_every_run={st['always_pass']} always_fail={st['always_fail']} flaky={st['flaky']}")
    for lang, g in s["by_language"].items():
        print(f"  [{lang}] hit@k={g['hit_at_k']} mrr@k={g['mrr_at_k']} ({g['questions']} questions)")
    print(f"  questions={s['questions']} skipped={s['skipped']} errors={s['errors']}")
    failures = [r for r in report["results"] if r.get("failure") and r["failure"] != "error"]
    errors = [r for r in report["results"] if r.get("failure") == "error"]
    if failures:
        print("\nFailures:")
        for r in failures[:20]:
            print(f"  {r['id']:6} {r['failure']:18} expected={r['expected']} retrieved={r.get('retrieved')} "
                  f"cited={r.get('cited')}  {r['question']}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more (see the saved report)")
    if errors:
        print(f"\nErrors: {len(errors)} calls failed and are left out of the quality, latency and cost figures. "
              f"First: {errors[0].get('error')}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="offline demo mode (no key, not a benchmark)")
    ap.add_argument("--top-k", type=int, help="override TOP_K for this run")
    ap.add_argument("--delay", type=float, help="seconds between questions (default 6 with Gemini, 0 in demo)")
    ap.add_argument("--chat-model", help="chat model for this run only, e.g. gemini-3.6-flash")
    ap.add_argument("--repeat", type=int, default=1, help="run every question N times to measure variation")
    ap.add_argument("--max-errors", type=int, default=5,
                    help="stop after this many failed calls in a row (0 = never stop), e.g. when the quota is used up")
    ap.add_argument("--only", help="comma-separated question ids, e.g. en-01,ar-02")
    ap.add_argument("--out", help="where to save the JSON report")
    args = ap.parse_args(argv)
    if args.demo:
        os.environ["DEMO_MODE"] = "1"
    report = run(only=set(args.only.split(",")) if args.only else None, top_k=args.top_k, delay=args.delay,
                 chat_model=args.chat_model, repeat=args.repeat, max_consecutive_errors=args.max_errors)
    print_report(report)
    out = Path(args.out) if args.out else RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{report['mode']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())