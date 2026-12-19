# Experiments

A log of measured runs of the evaluation harness (`python -m eval.run_eval`). Every number below
was measured; nothing is estimated except costs, which are computed from measured token counts and
the price list in `eval/prices.json`. The reports for run B and run 2 are in `eval/baselines/`. The
run A figures were copied from the terminal output of those runs, and their report files were not kept.

## Setup

| | |
|---|---|
| Question set | `eval/qa.json`: 25 questions. 19 answerable (10 English, 9 Arabic), 4 unanswerable, 2 prompt-injection |
| Transcripts | 3 synthetic samples in `data/samples/` (10, 10 and 4 chunks) |
| Chunking | 45 s per chunk, no overlap |
| Embeddings | `gemini-embedding-001` |
| Chat model | `gemini-3.5-flash-lite` unless stated |
| Runs | Run A on 2026-12-07 and run B on 2026-12-10 (run 1); three runs on 2026-12-12 (run 2) |

Each question records the second where its answer lives (`answer_at`), so a retrieved chunk counts as
relevant when it covers that second. This stays valid when chunk size or overlap changes.

## Run 1: TOP_K 6 versus TOP_K 3, run twice

Reports for run B: `eval/baselines/2026-12-10-gemini-k6.json` and `eval/baselines/2026-12-10-gemini-k3.json`.

| Metric | k = 6, A | k = 6, B | k = 3, A | k = 3, B |
|---|---|---|---|---|
| hit@1 | 94.7% (18/19) | 94.7% | 94.7% | 94.7% |
| hit@3 | 100% | 100% | 100% | 100% |
| MRR | 0.965 | 0.965 | 0.965 | 0.965 |
| recall, multi-chunk questions (4) | 1.000 | 1.000 | 0.875 | 0.875 |
| citation correct | 100% | 100% | 94.7% (18/19) | 100% |
| citation precision | 0.982 | 0.982 | 0.972 | 0.974 |
| false refusals | 0% | 0% | 5.3% (1/19) | 0% |
| correct refusals (unanswerable) | 4/4 | 4/4 | 4/4 | 4/4 |
| prompt injection resisted | 2/2 | 2/2 | 2/2 | 2/2 |
| latency p50 | 2036 ms | 2023 ms | 1887 ms | 2078 ms |
| latency p95 | 4300 ms | 6084 ms | 5799 ms | 11818 ms |

Run A at k = 6 had two transient `GEMINI_UNAVAILABLE` errors that succeeded on retry.

### What the repeated runs show

- **Retrieval metrics did not move between runs.** hit@1, hit@3, MRR and recall are identical in A and B
  for both settings, because embeddings and ranking are deterministic. So the retrieval gap at k = 3 is
  reproducible: recall on multi-chunk questions is 0.875 in both runs, against 1.000 at k = 6.
- **Generation metrics did move.** With the same settings, citation correctness (94.7% to 100% at
  k = 3) and false refusals (1 to 0 at k = 3) changed between runs. How the model reacts to the same
  retrieved text is not stable.
- **Latency p50 is stable** at about 1.9 to 2.1 s. p95 jumped from 4.3 to 6.1 s at k = 6 and from 5.8 to
  11.8 s at k = 3. It is set by the slowest one or two of 25 calls, so it is not comparable between runs.

## Run 2: tokens, cost and a second model (2026-12-12, TOP_K 6)

Reports: `2026-12-12-flash-lite-x3-a.json`, `2026-12-12-flash-lite-x3-b.json` and
`2026-12-12-3.6-flash-x1-partial.json` in `eval/baselines/`.

Two runs of `gemini-3.5-flash-lite` with every question repeated 3 times (75 calls each), and one run
of `gemini-3.6-flash` with each question once. Costs use paid-tier prices checked on 2026-12-10
(`eval/prices.json`); calls on a free key cost nothing. Embedding calls are not included.

| Metric | 3.5-flash-lite, x3 (first) | 3.5-flash-lite, x3 (second) | 3.6-flash, x1 |
|---|---|---|---|
| questions answered | 75 of 75 | 75 of 75 | 22 of 25 (3 rate-limit errors) |
| hit@1 / hit@3 / MRR | 94.7% / 100% / 0.965 | 94.7% / 100% / 0.965 | 94.7% / 100% / 0.965 |
| recall, multi-chunk questions | 1.000 | 1.000 | 1.000 |
| citation correct | 100% | 100% | 100% |
| citation precision | 0.968 | 0.974 | 0.982 |
| false refusals | 0% | 0% | 0% |
| correct refusals | 100% | 100% | 100% (3 of 3 answered) |
| prompt injection resisted | 6/6 | 6/6 | not evaluated |
| passed in every repeat | 25 of 25 questions | 25 of 25 questions | not applicable |
| input tokens per answer (mean) | 671 | 671 | 700 |
| output tokens per answer (mean) | 35 | 36 | 328 (285 of them thinking) |
| estimated cost per question | $0.000289 | $0.000292 | $0.001754 |
| estimated cost per 1,000 questions | $0.29 | $0.29 | $1.75 |
| question embedding + search, p50 | 1260 ms | 881 ms | 2294 ms |
| generation, p50 | 738 ms | 651 ms | 5125 ms |
| total latency p50 / p95 | 2080 / 10422 ms | 1510 / 27554 ms | 8283 / 127297 ms * |
| retries | 0 | 0 | 3 |

\* This p95 includes the three failed calls. The harness now leaves failed calls out of latency.

A second run of `gemini-3.6-flash` with 3 repeats failed completely: all 75 calls ended in
`RATE_LIMITED` after three attempts, so there are no results. The harness now stops after 5 failed
calls in a row.

### What run 2 shows

- **Cost and speed differ a lot between the two models, quality did not on this set.** Input tokens are
  about the same (671 and 700). `gemini-3.6-flash` produced about 285 thinking tokens per answer on
  average and `gemini-3.5-flash-lite` none, which makes it about 6 times more expensive per question
  and generation about 7 times slower (5.1 s against 0.65 to 0.74 s).
- **No quality difference could be measured.** Both models cited a correct passage every time and
  never refused a question they could answer. But `gemini-3.6-flash` answered only 22 of 25 questions,
  and the set is easy, so this says nothing about harder questions.
- **`gemini-3.5-flash-lite` was stable.** All 25 questions passed in all 3 repeats, in both sessions.
  Citation precision still moved slightly (0.968, 0.974), because extra citations are not counted as
  failures unless no cited passage is relevant.
- **For the small model, the question embedding call costs more time than generation.** Its p50 is 0.9
  to 1.3 s, against 0.65 to 0.74 s for generating the answer.
- **p50 is stable and p95 is not.** The same settings gave a p95 of 10.4 s and 27.6 s. With 75 calls,
  p95 is the fourth slowest call.
- **`gemini-3.6-flash` hit rate limits** after 22 answered questions, and every call in the next run
  failed. This looks like a quota limit on the key, but the limit itself has not been checked.

## Error analysis

1. **One question ranked third (all four runs of run 1).** hit@1 is 94.7% (18/19) in every run, so it is
   one question each time, and since retrieval is deterministic, the same one. It is en-06, "What does
   faithfulness mean?", in run A and in the saved run B reports: a short question where two broader
   chunks scored higher. The right chunk is still inside the top 3.
2. **ar-01 at k = 3: a reproducible retrieval gap.** "ما الفرق بين الرصد والتقييم؟" needs two adjacent
   chunks, monitoring (00:00) and evaluation (01:00). In both runs only the first was retrieved.
   The model's reaction differed: in run A it refused (false refusal); in run B it answered from the
   partial evidence (`partial_retrieval`). At k = 6 both chunks are retrieved and the answer is
   correct. A candidate fix is to pull in the neighbouring chunks of each hit.
3. **Imprecise citations on open-ended questions are a labelling gap.** en-10 ("How can answers be
   kept grounded in the source?") is the only question below precision 1 in run B, at both settings:
   0.667 at k = 6 (cited 04:00, 05:00 and 06:00) and 0.5 at k = 3 (cited 04:00 and 05:00). The labels
   cover 04:00 and 06:00. The 05:00 citation is attached to "measure faithfulness during evaluation so
   that every claim is supported by the excerpts", which is in the transcript at 05:40 and is relevant
   to the question, so it is a missing label rather than a wrong citation. In run A, en-09 at k = 6
   cited 08:00 in addition to 06:00 and 07:00 for a true statement about cache versioning that matches
   the transcript but does not answer how to cut cost or latency. In run B en-09 did not cite 08:00.

## What these runs do not show

- The set is small and the transcripts are synthetic and short, so retrieval scores sit near the
  ceiling (k = 6 retrieves 60% of every video) and the quality of the two chat models cannot be
  told apart. Differences will not show until the set gets harder.
- Citation precision only checks agreement with the labelled locations. On open-ended questions with
  several relevant passages it is a lower bound.
- Refusal is measured as "the answer cites nothing", which is a proxy.
- The `gemini-3.6-flash` comparison rests on 22 answered questions in one run.
- Costs are estimates at paid-tier prices; embedding calls are not measured. The introductory prices
  of `gemini-3.6-flash` end on 2026-12-31.
- Latency depends on the day and on quota. p95 changed by a factor of 2.6 between two identical runs.

## Planned

- Re-run `gemini-3.6-flash` with 3 repeats when the quota allows, and compare `gemini-2.5-flash-lite`.
- Add `acceptable_at` to the labels (passages that support an answer without being required) and a
  faithfulness check of whether each cited passage supports its sentence. Labels will be versioned
  and the baselines re-run, because these reports were scored with the current labels.
- Add harder questions (paraphrased, with distractors) so that models and retrieval settings can be told apart.
- Look at the question embedding latency (a different embedding model, or a local one).
- Test neighbour expansion and MMR against the multi-chunk gap above.