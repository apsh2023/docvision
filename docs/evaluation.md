# Task 8F — Reciprocal Rank Fusion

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
