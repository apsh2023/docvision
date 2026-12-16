# DocVision retrieval evaluation

## Task 8H — Agent A integration

Local smoke test using the five synthetic PDFs with known document types supplied
manually. Each question used three Nomic candidates, up to three BM25 candidates
and three final RRF hits (k = 60). Qwen2.5:3b selected passages. Times cover one
analysis call including chunking, any indexing, retrieval and generation, excluding
PDF parsing and processing. The final overview prompt was retested separately.

| PDF | Request | Status | Cited pages | Seconds |
|---|---|---|---|---:|
| Annual report | How much cash did operations generate? | answered | 4 | 3.08 |
| Annual report | Who is the chief scientist? | insufficient_information | none | 1.90 |
| Annual report | Compare operating profit for 2024 and 2025 | partial_answer | 2 | 10.88 |
| Business plan | What sales channels does the company plan to use? | answered | 3 | 2.22 |
| Investment memo | What is the proposed pre-money valuation? | answered | 3 | 2.27 |
| Due diligence | What legal risks appear in customer agreements? | answered | 4 | 2.39 |
| Pitch deck | How much capital is the company raising? | answered | 7 | 2.22 |
| Pitch deck | Summary across all eight chunks | answered | 1, 2, 3, 4, 6, 7, 8 | 2.93 |
| Pitch deck | Key information across three topic searches | answered | 7, 8 | 9.09 |

All 20 returned source quotations matched the selected original chunks and pages.
This checks provenance only. The table comparison returned both periods but also
marked the question unresolved. The abstention applies to the selected evidence
only. Key information selected six distinct chunks but cited only two pages.

Earlier runs rejected a paraphrased table quote, missed the sales answer and
rejected quoted numeric IDs in a summary. Numbered passages, explicit table
columns and an example JSON format improved those cases. Invalid IDs still
produce errors. Outputs can vary. Long passages may exceed the request budget.
No unseen-document or independent evaluator testing was performed.

Regression suite completed with 254 passes in 14.59 seconds.

## Task 8G — Controlled retrieval benchmark

**Recommendation:** keep three candidates per retriever, RRF k = 60 and
three returned chunks for the prototype. This preserved all 20 target chunks
in the first three results and placed 19 first. No runtime settings changed.

### Full rankings

Each method could search all chunks in the selected document (4–8 chunks).
Hybrid used the full lists from both retrievers. BM25 returns positive matches only.

| Method | Top-1 | Top-3 | MRR | Mean ms | Median ms |
|---|---:|---:|---:|---:|---:|
| Semantic | 18/20 (90%) | 20/20 (100%) | 0.9500 | 47.382 | 45.603 |
| BM25 | 18/20 (90%) | 18/20 (90%) | 0.9063 | 0.096 | 0.093 |
| Hybrid RRF | 19/20 (95%) | 19/20 (95%) | 0.9625 | 46.010 | 44.927 |

### Three candidates per method

Follow-up with each input list and final output capped at three, as in 8F.
MRR@3 counts a target outside the first three as zero.

| Method | Top-1 | Top-3 | MRR@3 | Mean ms | Median ms |
|---|---:|---:|---:|---:|---:|
| Semantic | 18/20 (90%) | 20/20 (100%) | 0.950 | 49.734 | 48.783 |
| BM25 | 18/20 (90%) | 18/20 (90%) | 0.900 | 0.096 | 0.094 |
| Hybrid RRF | 19/20 (95%) | 20/20 (100%) | 0.975 | 50.496 | 48.391 |

### Method and interpretation

- Five synthetic PDFs, 27 chunks, four answerable questions each. Before retrieval,
  manual inspection identified one supporting chunk per question by page and kind.
  The profit comparison required the table. The other chunk on the same page
  lacked the comparison. No answer key was loaded.
- The offline runner passes only questions and chunks to measurement. It resolves
  locators to chunk IDs after retrieval. Top-N is the fraction with a target
  in the first N. MRR averages 1/rank over all questions, with zero for misses.
- Local Nomic v1.5 via Ollama, existing BM25, equal-weight RRF k = 60.
  Warm indexes, three independent timed calls per method and question, rotating
  order. The table aggregates per-question median times. Hybrid includes both
  searches and fusion. Excludes parsing, indexing, warm-up, scoring and generation.
  Rankings were stable across repeats. Small latency differences between semantic
  and hybrid can reflect timing noise.
- Semantic ranked workforce and sales channels second. BM25 put both first
  but missed the competitor paraphrase entirely. Hybrid recovered all three
  at rank one. On the capital question, semantic ranked funding first and BM25
  ranked it eighth. Full fusion put it fourth. Limiting candidates removed
  low-ranked matches and put it second behind a tied market chunk.
- One question changes a rate by five percentage points. These short development
  documents and the follow-up on the same questions cannot establish the best
  settings for unseen PDFs, answer accuracy or abstention quality. No k sweep.
- Regression suite passed all 242 tests in 12.99 seconds. The manual benchmark
  is separate from pytest and requires a running local embedding model.

### Repeating the run

Keep the label JSON outside the repository. Use PDF stems as keys and arrays of
[question, one-based page number, chunk kind] triples as values. Use text or
table for the kind. A locator must match exactly one chunk. Output rank 0 means
no hit. Columns appear in semantic, BM25, hybrid order.

```powershell
$env:HF_HUB_OFFLINE = '1'
Get-Content -Raw $offlineLabels | .\.venv\Scripts\python.exe -B -m tests.benchmark_retrieval
Get-Content -Raw $offlineLabels | .\.venv\Scripts\python.exe -B -m tests.benchmark_retrieval 3
```

Questions in run order (no reference answers):

- **annual_report** — Compare operating profit for 2024 and 2025 / How much cash did operations generate? / What were total liabilities at 31 December 2025? / How large was the workforce at year-end?
- **business_plan** — What sales channels does the company plan to use? / What are the revenue forecasts for 2026 and 2027? / Which businesses compete with the firm? / What must happen before entry into Norway?
- **due_diligence_report** — What legal risks appear in customer agreements? / What share of revenue came from the largest customer? / Which external technology dependency poses an operational risk? / Does the review constitute an audit?
- **investment_memo** — What is the proposed pre-money valuation? / What is the investment thesis? / How many clients were paying at year-end? / What could go wrong with overseas expansion?
- **pitch_deck** — How much capital is the company raising? / How do customers pay for the product? / Who controls the building equipment? / Which country is the initial market focus?

## Task 8F — Reciprocal Rank Fusion

Local smoke test on the five synthetic PDFs (27 chunks). Each query used the
selected document only, local Nomic v1.5, up to three candidates per retriever,
RRF k = 60 and three output slots. Pages are listed in fused order.

| Document | Query | Pages | Search + fusion (ms) | Fusion only (ms) |
|---|---|---|---:|---:|
| Annual report | Compare operating profit for 2024 and 2025 | 2 table, 2 text, 4 | 44.03 | 0.106 |
| Annual report | How much cash did operations generate? | 4, 2 table, 2 text | 45.16 | 0.123 |
| Annual report | Who is the chief scientist? | 1, 5, 3 | 52.28 | 0.108 |
| Business plan | What sales channels does the company plan to use? | 3, 4, 5 | 46.13 | 0.101 |
| Due diligence | What legal risks appear in customer agreements? | 4, 1, 3 | 48.72 | 0.097 |
| Due diligence | 22% | 2, 3, 4 | 40.26 | 0.089 |
| Due diligence | change-of-control consent clauses | 4, 1, 3 | 44.43 | 0.062 |
| Investment memo | What is the proposed pre-money valuation? | 3, 4, 1 | 44.26 | 0.080 |
| Investment memo | SEK 40 million | 3, 2, 4 | 39.65 | 0.083 |
| Pitch deck | How much capital is the company raising? | 4, 7, 6 | 49.36 | 0.067 |
| Pitch deck | funding request SEK 8 million | 7, 8, 4 | 40.46 | 0.092 |

All 33 returned results matched the original chunks and raw page spans.
Each query returned three distinct IDs. Timings are single observations
excluding parsing and index construction. The capital question tied market
page 4 with funding page 7. Earlier source order put the unrelated page first.
The chief scientist query had no BM25 hits and still returned semantic candidates.
Ranks alone cannot establish answer support. No answers were generated.

Regression suite completed with 242 passes in 12.56 seconds, including 20 RRF tests.
