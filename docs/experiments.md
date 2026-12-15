# Experiments

A log of measured runs of the evaluation harness (`python -m eval.run_eval`). Every number below
was measured; nothing is estimated. The reports for run B are in `eval/baselines/`. The run A figures
were copied from the terminal output of those runs, and their report files were not kept.

## Setup

| | |
|---|---|
| Question set | `eval/qa.json`: 25 questions. 19 answerable (10 English, 9 Arabic), 4 unanswerable, 2 prompt-injection |
| Transcripts | 3 synthetic samples in `data/samples/` (10, 10 and 4 chunks) |
| Chunking | 45 s per chunk, no overlap |
| Embeddings | `gemini-embedding-001` |
| Chat model | `gemini-3.5-flash-lite` |
| Runs | Run A on 2026-12-07 and run B on 2026-12-10, each with `TOP_K` 6 and 3 |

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

## What the repeated runs show

- **Retrieval metrics did not move between runs.** hit@1, hit@3, MRR and recall are identical in A and B
  for both settings, because embeddings and ranking are deterministic. So the retrieval gap at k = 3 is
  reproducible: recall on multi-chunk questions is 0.875 in both runs, against 1.000 at k = 6.
- **Generation metrics did move.** With the same settings, citation correctness (94.7% to 100% at
  k = 3) and false refusals (1 to 0 at k = 3) changed between runs. How the model reacts to the same
  retrieved text is not stable.
- **Latency p50 is stable** at about 1.9 to 2.1 s. p95 jumped from 4.3 to 6.1 s at k = 6 and from 5.8 to
  11.8 s at k = 3. It is set by the slowest one or two of 25 calls, so it is not comparable between runs.

## Error analysis

1. **One question ranked third (all four runs).** hit@1 is 94.7% (18/19) in every run, so it is one
   question each time, and since retrieval is deterministic, the same one. It is en-06 in both run A and
   the saved run B reports,
   "What does faithfulness mean?": a short question where two broader chunks scored higher. The right
   chunk is still inside the top 3.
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

- **Two runs per setting is still too few to measure variation.** The generation metrics changed
  between A and B, so a single run cannot separate a real difference from model variation.
- The set is small and the transcripts are synthetic and short, so retrieval scores sit near the
  ceiling (k = 6 retrieves 60% of every video). Differences between retrieval settings will not show
  until the set gets harder.
- Citation precision only checks agreement with the labelled locations. On open-ended questions with
  several relevant passages it is a lower bound.
- Refusal is measured as "the answer cites nothing", which is a proxy.
- Token usage and cost are not measured yet.

## Planned

- Record input and output tokens and estimated cost per question; add a `--repeat N` option and report
  the share of repeats that pass, so variation is measured instead of guessed.
- Compare chat models with the same set.
- Add `acceptable_at` to the labels (passages that support an answer without being required) and a
  faithfulness check of whether each cited passage supports its sentence. Labels will be versioned
  and the baselines re-run, because these reports were scored with the current labels.
- Add harder questions (paraphrased, with distractors).
- Test neighbour expansion and MMR against the multi-chunk gap above.