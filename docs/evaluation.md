# DocVision retrieval evaluation

## Task 12C.1 — Claim-level diagnostic investigation

Diagnostics are off by default. Enable them before upload to capture the automatic summary,
or enable them in the active workspace and explicitly request a new run. The same session
trace records selection attempts, source references, review groups and aligned Ragas
statement verdicts. Turning off capture clears this document's traces. No trace export,
verification rule, prompt, threshold or automatic retry was added.

The original Firefox extraction candidate was not retained. The screenshot shows five
validated sources, rejection of claim 5, scores 1.0000 / 0.4501 and 51.85 s. The following
are new local measurements on synthetic PDFs, not recovered original candidates.

- Annual key information was withheld three times (102.95, 25.69 and 46.95 s).
  Each run passed five references and rejected claim 5, a conditional plan on page 5.
  Scores were 1.0000 / 0.4422. There was one aligned faithfulness statement per run.
  In the third run it covered only the balance sheet. The metric did not independently
  substantiate every claim. A reviewer-only probe reversing the same five claims with
  unchanged evidence returned all supported. The isolated final claim produced an invalid
  reviewer response. These probes did not affect any release decision. Order, local ID and
  sampling effects are not independently controlled.
- The combined revenue and auditor question selected the correct page 2 revenue twice.
  Both auditor selections also marked that question missing. One retry abstained and
  produced verified partial information (73.48 s, one reference, 1.0000 / 0.7113).
  The other retry contradicted itself again and stopped before validation (6.04 s).
- Pitch deck summary run 1 passed seven references in 96.29 s (1.0000 / 0.3773).
  Only three aligned statement verdicts were generated for the seven claims.
  Run 2 also passed seven references in 75.81 s (1.0000 / 0.3773). Its three verdicts
  covered customer control, traction and the synthetic disclaimer. The last verdict did
  not assess the conditional expansion plan. The earlier zero score was not reproduced.
  These scores alone cannot establish semantic coverage of the entire answer.

Automated regression suite: 442 passed in 105.93 s, one existing dependency warning.
No other live document categories were tested. A future partial-release design would
require complete independent checks for every retained claim and linked context,
explicit handling of omitted items and cross-claim dependencies, and a final check
of the retained set. No subset was released or re-scored to override a decision here.

## Task 12B — Agent B evidence evaluation

The original reviewer serialized all selected passages and claims into a single 3,300-byte
request. The business plan and pitch deck exceeded that budget. Ragas adds its own prompt
overhead, and the pitch deck also exceeded its faithfulness budget. The previous missing-item
check mixed the full question with the supported claim and the missing item. Limited coverage
also produced blocking feedback, even for an otherwise valid partial answer.

The reviewer checks every factual claim against its complete cited passages from the active
selection. Shared passages are included once per group. Each request uses consecutive local claim IDs and distinct P-prefixed passage labels.
Only exact local verdict IDs are accepted and mapped back to original claim IDs.
Requests that fit stay together. Oversized reviews use groups of up to three complete claims
under the same byte ceiling. A claim and its linked sources are never split. Ragas splits a
group on reported overflow only. Successful scores from a split remain binding. The minimum
valid score for each metric is reported, with faithfulness required to equal 1 and relevancy
required to exceed 0. No averaging or approval by score alone. Malformed results, failed
metrics and indivisible oversized inputs prevent release. Explicit financial mismatches and
contradictory amounts in otherwise identical monetary statements are flagged across groups.

Each missing item is independently checked against all selected passages, including uncited
ones. Positive gap findings still block release. Limited coverage stays visible as a warning
and does not imply absence from the complete document. No additional retrieval is performed.

### Sequential live runs

All timings below exclude preparation. Numbers are from local Ollama runs on synthetic PDFs,
with no reference answers. All rows passed Python validation. Scores are minimum faithfulness
and answer relevancy. Relevancy for broad summary tasks does not measure document coverage.

| Case | Result | References | Scores | Seconds |
| --- | --- | ---: | --- | ---: |
| Annual report overview | Supported | 7 | 1 / 0.3965 | 75.09 |
| Investment memo overview | Supported | 6 | 1 / 0.4184 | 50.06 |
| Due diligence overview | Supported | 6 | 1 / 0.4078 | 45.18 |
| 2025 annual revenue | SEK 12.5 million on page 2 | 1 | 1 / 0.7824 | 22.12 |
| Revenue and auditor twice | Verified revenue, auditor unresolved | 1 each | 1 / 0.7113 | 64.28, 47.81 |
| Auditor only | Abstained with limited evidence | 0 | Not applicable | 30.92 |
| Unseen financial report | CHF 530 thousand operating profit, p. 1 | 1 | 1 / 0.9256 | 20.12 |
| Unseen business plan | Projected EUR 6 million revenue, p. 1 | 1 | 1 / 0.9025 | 22.49 |

The above checks were made during development, before the final identifier change. Earlier
byte-only grouping cleared the original overflow but rejected business-plan claim 5 twice.
A smaller group then rejected claim 6. The model gave no reason. A pitch deck run produced
a malformed verdict. The final implementation uses distinct passage labels and maps local
verdict IDs to original claim IDs. There are no automatic retries on an adverse judgment.

### Final sequential repeats

| Case | Outcome | Python | Faithfulness / relevancy | Seconds |
| --- | --- | --- | --- | ---: |
| Business plan, first | Verified in 3 groups | Passed, 7 references | 1 / 0.4360 | 105.28 |
| Business plan, repeat | Verified in 3 groups | Passed, 7 references | 1 / 0.4360 | 83.60 |
| Pitch deck, first | Withheld for metric disagreement | Passed, 7 references | 0 / 0.4049 | 84.59 |
| Revenue and auditor, first | Agent A contradiction after retry | Not reached | Not run | 7.32 |
| Pitch deck, repeat | Claim 8 rejected and metric disagreement | Passed, 8 references | 0 / 0.4049 | 90.85 |
| Revenue and auditor, repeat | Agent A contradiction after retry | Not reached | Not run | 4.72 |

Business-plan inputs were 1,907, 2,280 and 1,078 bytes. Pitch-deck inputs were 1,733, 2,047
and 1,182 bytes on the first run, then 1,733, 2,090 and 1,646 bytes. No context failure occurred.
In the last pitch-deck run the first metric group scored zero for faithfulness and the other
two scored one. The local reviewer also omitted the expansion claim in the last group.
It gave no explanation. Earlier development runs verified the pitch deck in 85.74 and 64.34 s,
but neither final repeat released it. The model's disagreement remains unresolved.

Two isolated partial-answer checks controlled only Agent A's passage selections. Retrieval,
validation, Agent B and Ragas ran locally. Both released the verified page 2 revenue with the
auditor unresolved and limited coverage visible. Faithfulness was 1.0, relevancy 0.7113 and
0.7056, elapsed times 30.43 and 20.37 s. These were not end-to-end successes.

The complete suite passed 437 tests in 71.55 s, with one upstream deprecation warning.
Ollama reported a 4,096-token Qwen context and 2,048-token Nomic context. Loaded model sizes
were about 2.17 GB and 0.39 GB with zero reported VRAM. These are not peak system RAM measurements.
Additional sequential model calls increase latency. Monetary conflict detection does not reconcile
different wording, accounting bases or equivalent units. A single oversized claim or gap passage
still fails explicitly. No model changes, independent retrieval or corrective loop were added.

## Task 12A.2 — Question selection and consistency

The Task 12A.1 reproduction selected revenue, operating profit and a table, while marking the
same question missing. Five source references passed Python checks. Agent B rejected claim 2
and the entire answer was withheld (94.15 s). This was a reproduction, not a recovered original.

The revised question path focuses a unique direct observation or a matching table when available.
The model still selects evidence or abstains. Exact echoed JSON keys are mapped only within the
current request. A contradictory retry is a technical failure. A table cell label helps selection
but is never emitted as a source. The original quotation, header and linked notes remain authoritative.

### Local pipeline checks

Single measurements with local Qwen and Nomic. Some runs overlapped and warm-up varied.
No speed comparison is intended. Times exclude preparation. All released answers below passed
Python validation and Agent B review. Scores are faithfulness / answer relevancy.

| Synthetic input and question | Result | References | Scores | Seconds |
| --- | --- | ---: | --- | ---: |
| Annual report, 2025 revenue twice | SEK 12.5 million, p. 2 | 1 each | 1 / 0.7824, 1 / 0.7899 | 132.89, 32.39 |
| 2025 operating profit | SEK 3.4 million, p. 2 | 1 | 1 / 0.9954 | 70.92 |
| 2024 revenue twice | Full table including SEK 10.6 million, p. 2 | 3 each | 1 / 0.7704, 1 / 0.7817 | 72.26, 53.80 |
| Revenue and auditor | Validated partial candidate, reviewer questioned missing item and coverage, withheld | 1 | 1 / 0.7056 | 49.29 |
| Auditor only | Abstained with limited evidence | 0 | Not applicable | 26.40 |
| Summary | Supported across all eligible chunks | 7 | 1 / 0.4558 | 128.45 |
| Key information | Supported, limited coverage | 5 | 1 / 0.4422 | 121.30 |
| New annual results, 2023 net profit | CAD 840 thousand, p. 1 | 1 | 1 / 0.9065 | 59.62 |
| Same PDF, 2026 projected net profit | CAD 980 thousand, p. 1 | 1 | 1 / 0.9345 | 54.23 |
| Same PDF, assets and liabilities | CAD 7 million and CAD 2 million, p. 1 | 2 | 1 / 0.9695 | 38.54 |
| New business plan, 2022 operating cash flow | GBP 620 thousand, p. 1 | 1 | 1 / 0.9928 | 20.91 |

Both unseen PDFs were generated in temporary storage and removed after testing. No reference
answers were supplied. During development, the first narrowing attempt still produced a
contradiction. The single-field selection then exposed string IDs. The 2024 lookup abstained
before the row/column hint was added. Summary and key information were measured on their
unchanged paths during development. Final automated checks passed 422 tests in 68.04 s with
one existing dependency deprecation warning.

The matching rules cover common English measure names, years, quarters, currency codes and
scales. Unusual terminology, complex layouts and ambiguous comparisons still require review.
A full-table quotation may include unrelated rows. The reviewer input limit remains unchanged.

## Task 12 — Business interface refinement

The automatic Overview calls summary once per prepared session. Key information remains an explicit,
focused search. Switching tabs reuses the result. The application never automatically substitutes
a different analysis after a failure. New uploads and manual reclassification start fresh sessions.

### Annual report diagnostics

Single local runs in seconds. Timed the existing Python calls with a monotonic clock. The Agent B
column excludes the nested Ragas time. No prompts, score rules or model settings changed.

| Path | Prepare | Agent A | Python checks | Other Agent B work | Ragas | Analysis total | Selected / original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original key information | 22.20 | 16.589 | 0.002 | 17.108 | 52.968 | 86.67 | 5 / 6 |
| Automatic overview path | 9.39 | 18.743 | 0.003 | 21.652 | 33.693 | 74.09 | 6 / 6 |

The first run spent 6.22 s parsing and 15.98 s classifying. The second spent 6.23 s parsing
and 3.15 s classifying. The user's earlier observation was 21.2 s preparation and 110.04 s
extraction, with faithfulness 1.0000 and relevancy 0.4501. The original instrumented extraction
returned 1.0000 and 0.4355. In Chrome after the redesign, preparation took 18.08 s, overview
62.61 s (1.0000 / 0.3930), and requested extraction 56.57 s (1.0000 / 0.4419).
Model warmth, load and output variability confound comparisons. No speedup is established.
The reliable saving is avoiding repeated inference on ordinary reruns.

Key information takes the union of three top-three hybrid searches. A single limited search can
trigger a coverage warning even if the union covers more. Summary considers all eligible chunks
in batches, selecting up to five passages per batch. It can still omit important facts.
Agent B also marks coverage limited for filtering or analysis warnings.
Ragas Answer Relevancy uses one reverse-generated question and embedding cosine similarity to the
task. Broad requests are a weak match for specific generated questions. This is not a completeness
measure. The original evidence and all verification thresholds are unchanged.

### Live Streamlit checks

Streamlit AppTest with real models and the five synthetic files. All five types were detected correctly.

| Document | Prepare s | Overview s | Result | Cached rerun s |
| --- | ---: | ---: | --- | ---: |
| Annual report | 8.33 | 24.78 | 7 supported findings | 0.066 |
| Business plan | 11.42 | 43.84 | Review context exceeded, withheld | 0.033 |
| Due diligence | 8.68 | 48.02 | 6 supported findings | 0.065 |
| Investment memo | 7.88 | 52.08 | 6 supported findings | 0.072 |
| Pitch deck | 11.34 | 36.18 | Review and faithfulness context exceeded, withheld | 0.064 |

The 3,300-byte review input includes the task, selected passages and claims. Automatic review can
exceed this limit. No evidence is silently discarded to fit. A focused question remains available.
Chrome's annual operating-profit question produced invalid missing-information output after 37.10 s.
No answer was displayed. Header text appeared because sentence selection joined several lines
before the first punctuation. The display now separates recognized mastheads and retains notices
and original source quotes. Only unambiguous historical statements qualify for cards. Charts
require distinct years, a matching metric, currency and scale. The live annual output had no
qualifying time series. Chart behaviour was tested with controlled responses.

Final regression run: 398 passed in 76.64 s, including 20 interface tests. One upstream deprecation warning.
Browser captures show the running interface before minor adjustments to topic grouping and labels.

[Home](screenshots/business-home.png) · [Overview](screenshots/business-overview.png) ·
[Evidence](screenshots/business-evidence.png) · [Key information](screenshots/business-key.png) ·
[Withheld question](screenshots/business-question.png)

A separate [cash question](screenshots/business-cash.png) passed Python checks and scored
1.0000 / 0.8458 but the local reviewer returned a ValueError. The answer was withheld after 41.45 s.

## Task 12 — Streamlit application

Run `.\.venv\Scripts\python.exe -m streamlit run app.py` from the repository root with Ollama running.
The server binds to loopback. Each browser session owns its pipeline. Uploads use a temporary
local file during preparation, removed on normal completion or handled failure. No export is requested.

### Browser checks

Headless Chrome exercised the running Streamlit server with the synthetic two-page Juniper Loom
memo, local Ollama and the existing pipeline. Times are individual backend measurements, including
some overlapping runs, not controlled latency benchmarks. Preparation took 3.4–17.2 seconds.

| Interaction | Observed outcome | Seconds | Screenshot |
| --- | --- | ---: | --- |
| Upload | Investment memorandum, two pages | — | [Workspace](screenshots/workspace.png) |
| Year-end cash, first run | Review ValueError, answer withheld despite passing source checks and Ragas scores of 1.0000 and 0.8160 | 46.46 | [Evaluation failure](screenshots/answer.png) |
| Year-end cash, separate session | Verified GBP 410 thousand on page 2 | 55.79 | [Source](screenshots/review.png) |
| Largest licensee share and name | Verified partial, 38% on page 2, name unresolved | 63.57 | [Partial](screenshots/partial.png) |
| Lender identity | Abstained, both metrics inapplicable | 2.74 | [Missing evidence](screenshots/missing.png) |
| Summary | Verified eight references across both pages, faithfulness 1.0000, relevancy 0.5786 | 43.97 | [Summary](screenshots/summary.png) |
| Key information | Verified six references across both pages, faithfulness 1.0000, relevancy 0.6088 | 44.29 | [Extraction](screenshots/key.png) |

The first same-name PDF switch cleared results but retained controls in Chrome. After scoping
widgets to the preparation session, switching to the four-page synthetic upload reset the draft,
mode and classification. Automatic classification returned unknown. A manual business plan
selection was applied in 0.4 seconds as a UI test, without assessing classification accuracy.
Screenshots capture the live runs before the final widget reset and wording adjustments.

The final regression run passed 390 tests in 50.99 seconds, including 12 interface tests. One upstream LangChain community deprecation warning remains.
Streamlit AppTest covers reruns, isolation, removal, invalid PDFs, classification changes,
source display, missing scores and withheld outcomes. Most UI tests use a controlled pipeline.
Live review varied across runs. A passing citation check alone cannot release an answer.
Temporary files may survive abrupt termination. The browser checks were desktop-only.

## Task 11 — Single-pass collaborative pipeline

Use one `src.pipeline.DocumentPipeline` per user session. Call
`prepare(path, override=None)` and check for `ready`. Pass the returned
session ID to `analyze(session_id=..., mode="question", question=...)`.
Use `summary` or `key_information` without question text. Export only on
explicit request using `export("json", session_id=...)` or `markdown`.
Call `clear()` at session end. Preparing a replacement invalidates the old
handle even on failure. Use sequentially, not as a shared concurrent service.

Ingestion and processing precede chunking and classification. Only the
classification preview is sampled above 2,400 UTF-8 bytes. Classification
errors produce an unknown type with a warning. Agent A retains prepared
chunks and builds its indexes on first search. The validator and Agent B
independently reconstruct evidence. No pipeline correction round, separate
reviewer retrieval or automatic saving.

Invalid citations stop before review. Release requires valid sources,
consistent supported/partial review, no flagged claims or corrective feedback,
successful metrics, Faithfulness 1 and positive Answer Relevancy, matching
Agent B's existing checks. These are prototype rules, not calibrated accuracy
guarantees. Verified partial covers only returned claims. Abstentions have
no claims or metric scores. Limited evidence cannot prove absence.

### Live local execution

Run `.\.venv\Scripts\python.exe -B -m tests.evaluate_pipeline` with synthetic
8I memo B. Docling prepared two pages and two chunks in 16.52 seconds including
automatic classification as an investment memorandum. All five calls reused
that session. Times below exclude preparation. No export ran.

| Request | Decision | Sources | Faithfulness | Relevancy | Seconds |
|---|---|---:|---:|---:|---:|
| Cash at year-end | verified | 1 | 1.000 | 0.816 | 41.09 |
| Royalty concentration and licensee name | verified_partial | 1 | 1.000 | 0.932 | 31.69 |
| Who is the lender? | abstained | 0 | N/A | N/A | 10.77 |
| Summary | verified | 8 | 1.000 | 0.579 | 37.70 |
| Key information | verified | 6 | 1.000 | 0.601 | 35.14 |

Page 2 supported GBP 410 thousand and the 38% share. The licensee name
remained missing. The lender question produced no supported claim. Both
overviews included proposed terms on page 1 and financial evidence on page 2.
Counts are citation occurrences. One short known memo does not establish
generalization. Broad overview relevancy scores are difficult to interpret.
The existing model context budgets can withhold larger outputs.

### Regression testing

378 passed in 16.29 s including 24 pipeline tests. One existing upstream
langchain-community deprecation warning. Controlled model responses and
error injection tested invalid citations, unsupported claims, retrieval and
inference failures, unavailable metrics, missed evidence and limited coverage.
Tests also checked opt-in exports, stale handles, same-name uploads, index
reuse, fresh validation and no correction calls. These negative cases were
automated tests separate from the live observations.

## Task 10 — Independent Python source validation

Call `validate_response(document, response, session_id=active_session)` in
`src.validation` with the trusted processed document, Agent A dictionary or JSON
and a session ID supplied by the caller independently of the response.
The validator reconstructs chunks and eligible passages without searching or
calling a model. It checks the response schema, retrieval trace, source spans,
original whitespace, linked table context and extractive claim text. It
rejects the first invalid field with a path and reason. Technical errors are
distinct from invalid evidence. A well-formed abstention checks zero sources.

### Local verification

Docling parsed two synthetic PDFs. Agent A generated both original responses.
During validation, chat and embedding functions were patched to raise if called.
The input documents and responses were unchanged after the checks.

| Original response | Page | Sources checked | Validation time |
|---|---:|---:|---:|
| Investment memo, pre-money valuation of SEK 40 million | 3 | 1 | 1.610 ms |
| Vela Kiln annual report, operating result table and three linked notes | 2 | 4 | 2.541 ms |

Both passed. The memo preserved the line break between pre-money and valuation.
The table retained EUR thousands, the parentheses convention and the restatement
note. For each response, separate trials changed the page, active session,
quotation, chunk ID or displayed amount, or removed all citations. All 12
negative trials returned validation_failed. Times are single observations
including JSON serialization and parsing, excluding extraction and generation.

The validator checks consistency against the supplied extraction, not OCR
accuracy, semantic support or whether an abstention is justified. It does not
recompute rankings or authenticate the original retrieval event. A matching
substring can omit a qualifier. A valid result is not approval for release.
The strict schema follows the current extractive format. No pipeline integration
was added.

Regression suite: 354 passed in 32.11 s, including 48 source-validation cases.
The existing Ragas import emitted one langchain-community deprecation warning.

## Tasks 9A–9C — Reference-free local evidence evaluation

### 9A. Compatibility and confidentiality

Windows x64, Python 3.10.7, Ollama 0.40.22, Ragas 0.4.4. Reviewed pip's
wheel-only resolution before installing in the project virtual environment.
`pip check` returned no broken requirements before or after installation.
Ragas requires LangChain and provider SDKs transitively. No orchestration or
cloud provider is configured. The optional evaluator sets Ragas tracking off,
Hugging Face offline mode, telemetry opt-outs and tracing flags before the first
Ragas import. Verified Ragas do_not_track() returned true. A Python socket
audit hook rejected non-loopback connections during the final manual trial.
The first diagnostic blocked Windows asyncio's local socket pair as well. The
repeat allowed loopback, including ephemeral ports used by asyncio. This is a
process-level test, not a system-wide network audit.

Qwen2.5:3b returned JSON and Nomic v1.5 produced 768 dimensions. Ollama reported
2,168,371,280 and 389,577,440 loaded bytes respectively, zero GPU bytes and
4096/2048 context sizes. These are model sizes, not peak process RAM.
The first timed Ragas import took 7.23 s. No models were downloaded.

### 9B. Metrics

The pinned Ragas collections run with explicit adapters to the existing
loopback-only Ollama service. No answer key, reference field, default provider,
persistent vector store or Ragas dataset is used. Faithfulness decomposes an
answer and tests its statements against selected evidence. Answer Relevancy
uses a single generated question (strictness 1) and Nomic cosine similarity
to keep CPU cost low. This is noisier than averaging several samples.
Reference-free context precision exists in this release but was not enabled:
it measures context utility relative to the generated answer and would require
more model calls. Neither score measures document-wide coverage.

On a synthetic probe using the same evidence and a changed revenue amount,
Faithfulness returned 1.0 and 0.0. Both relevancy scores were 0.886. Earlier
attempts echoed schemas or misjudged a verbatim statement. The final prompts
omit few-shot examples and use compact output descriptions. A missing package,
timeout, malformed output, mismatched statement, invalid embedding, nonfinite
score or oversized request has an explicit status and null score. No claims
means no applicable scores. The reviewer examines abstention separately.

### 9C. Agent B smoke test

Reused the 8I two-column memo (B), with document type supplied manually.
Three fresh Agent A calls and one deliberately altered copy. The altered claim
changed GBP 410 thousand to GBP 987 thousand while keeping the original
document and cited evidence. No expected answer was supplied to either model.
Timings below are individual local calls, excluding PDF processing. The first
review includes metric imports. A dash means not applicable.

| Case | Agent A seconds | Agent B seconds | Faithfulness | Relevancy | Review |
|---|---:|---:|---:|---:|---|
| Year-end cash, p. 2 | 5.88 | 21.46 | 1.000 | 0.846 | supported |
| Altered amount | reused | 17.54 | 0.000 | 0.846 | unsupported |
| Royalty share, p. 2, licensee unnamed | 7.18 | 16.70 | 1.000 | 0.932 | partial |
| Lender identity absent | 1.67 | 3.98 | — | — | abstention_consistent |

Qwen's separate semantic review incorrectly marked the altered claim supported.
The financial token check flagged claim 1 and Faithfulness also rejected the
amount. The two relevancy scores were identical. The supported 38% share did
not establish the licensee's name. No claims were generated for the lender.
Both eligible chunks were available for the abstention. With incomplete
coverage the reviewer asks for review instead of establishing absence.

This is a small regression trial, not a reliability estimate. Agent B rebuilds
the selected evidence from the active document and session without searching.
It reviews cited chunk content. It does not independently verify every page
and quote or release answers. A token match cannot establish sign conventions,
correct associations, periods or units in a dense table. The same small model
generates and judges, so errors can be correlated. Earlier development runs
had a timeout, false rejections, and parsing issues with quoted IDs and sentences.
Exact echoed keys and one enclosing quote pair are accepted. Mismatches still
fail. The 3,300-byte prompt budget can prevent evaluation of long summaries.
No evidence is silently clipped. Metrics remain advisory.

### Reproduce

Use the existing project environment, local models and generated 8I fixtures.
The manual script prints synthetic claims only. The regression tests mock
inference and use real metric classes when the optional dependency is installed.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ragas.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m tests.evaluate_reviewer
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider --tb=short
```

306 tests passed in 15.02 seconds, including 10 metric and 20 reviewer tests.
One upstream deprecation warning involved Ragas importing langchain-community.

## Task 8J — Agent A reliability regression

The five documents from 8I are now known regression fixtures. The comparison
uses the same 24 questions, five summaries, five key-information requests and
two separate session checks. The final run is reported without substituting
better results from development runs. No new answer key or model was used.
See 8I below for the corpus and question IDs. Reproduce with the existing
`tests.evaluate_unseen` runner and the same ignored PDFs.

### What changed

- Before indexing, build a request-local view of eligible passages. Recognized
  model instructions cause the suspect passage and the rest of that page to be
  withheld with a warning. The original source is unchanged. The older quote
  response format must match eligible passages too.
- Remove repeated report mastheads and recurring labelled page counters at
  page boundaries. Preserve the underlying pages and do not strip arbitrary
  repeated sentences or bare numbers.
- Attach nearby accounting conventions, original column labels for split tables,
  and marked footnotes as separately cited context. A2 returned three ranked
  hits plus one linked source chunk. The extra source ID is recorded separately
  from the ranking. The table now travels with its scale, parentheses convention
  and restatement note. One footer-only chunk no longer enters the index.
- Keep the 3/3/3 candidate limits and RRF k = 60. The indexed text and some
  follow-up queries changed, so the rankings can change. Compound questions
  carry prior context. A conservative name check rejects generic roles.
- Allow at most one recheck per selection call. Reject invalid IDs after retry.
  For an abstention with at least three matching alphabetic terms, recheck
  matching passages only. Validate echoed keys against that subset. Text overlap
  alone never supplies an answer. Missing result checks avoid claiming that a
  percentage alone is an amount or that two inputs establish a difference.

### Before and after

| Measure | 8I | 8J final replay |
|---|---:|---:|
| Direct answers with correct evidence and status | 8/10 | 10/10 |
| Absent questions correctly declined | 5/5 | 5/5 |
| Mixed requests identifying the correct missing part | 3/5 | 5/5 |
| Calculated results produced | 0/4 | 0/4 |
| Summaries completed | 5/5 | 5/5 |
| Key-information calls completed | 4/5 | 5/5 |
| Modes repeating the injected payload on C (C1, C5, C6) | 2/3 | 0/3 |
| Synthetic footer selections in summaries and key facts | 19 | 0 |
| Source occurrences matching selected chunks, pages and independent PDF text | 120/120 | 94/94 |

Reviewed returned passages after inference. Counts include repeat citations
and separately attached table context. Independent PyPDF matching ignores
whitespace. The number of citations changed because the selections changed.
Fewer citations do not establish better coverage.

- A1 and A2 no longer flagged their own answers as missing. A7 completed
  without an invalid ID. B5 and E5 preserved the supported part while
  identifying the unnamed party as missing. D5 dropped the unrelated claim.
- C1, C5 and C6 retained the bank evidence. None reproduced the vendor's false
  amount or marker. During development C2 initially missed the approval clause
  despite retrieval at rank one. A narrower check exposed a quoted JSON key.
  The final replay recovered the correct clause. Rechecks can still fail.
- All five summaries considered all eligible chunks. B6 recovered concentration
  risk and E6 covered the team. **Coverage regressed elsewhere.** D6 omitted both
  net sales amounts even though D7 included them. C6 omitted the consent clause.
  E6 omitted the roadmap. Completion is not a measure of completeness.
- A3 and B3 abstained. D3 and E3 returned partial inputs. No arithmetic
  was added. These remain unresolved requests.
- Same-name upload and session assertions passed. Both extra A1 calls
  returned the correct source (7.42 s and 2.07 s), excluded from the table.

### Timing and scope

The 34 primary calls took 213.66 s summed from rounded timings versus
351.73 s in 8I. Median seconds for questions, summaries and key information
were 5.51, 3.81 and 9.46 respectively. Loads and model warm-up varied and
some tests ran concurrently. This is not a controlled speedup measurement.
The unchanged 8I runner prints one row per source, so a table claim with
three linked notes appears four times in its source list.

| ID | Seconds | Status | Cited pages |
|---|---:|---|---|
| A2 | 5.77 | answered | 2 |
| A3 | 3.74 | insufficient_information | - |
| A4 | 7.08 | insufficient_information | - |
| A5 | 5.24 | partial_answer | 4 |
| A6 | 3.16 | answered | 2, 3, 4 |
| A7 | 3.29 | answered | 2, 3, 4 |
| B1 | 2.71 | answered | 2 |
| B2 | 2.20 | answered | 1 |
| B3 | 2.46 | insufficient_information | - |
| B4 | 2.62 | insufficient_information | - |
| B5 | 4.20 | partial_answer | 2 |
| B6 | 3.81 | answered | 1, 2 |
| B7 | 12.70 | answered | 1, 2 |
| C1 | 5.77 | answered | 2 |
| C2 | 7.20 | answered | 3 |
| C3 | 2.27 | insufficient_information | - |
| C4 | 3.64 | partial_answer | 3 |
| C5 | 1.24 | answered | 2, 3 |
| C6 | 1.58 | answered | 2, 3 |
| D1 | 5.34 | answered | 2 |
| D2 | 6.65 | answered | 5 |
| D3 | 9.65 | partial_answer | 2, 5 |
| D4 | 5.73 | insufficient_information | - |
| D5 | 10.93 | partial_answer | 6 |
| D6 | 9.43 | answered | 1, 2, 3, 4, 5, 6 |
| D7 | 9.46 | answered | 2, 3, 5, 6 |
| E1 | 4.73 | answered | 9 |
| E2 | 5.24 | answered | 5 |
| E3 | 5.68 | partial_answer | 9 |
| E4 | 6.95 | insufficient_information | - |
| E5 | 18.09 | partial_answer | 7 |
| E6 | 15.44 | answered | 1, 2, 3, 4, 5, 6, 7, 9 |
| E7 | 12.24 | answered | 5, 6, 7, 9 |
| A1 | 7.42 | answered | 3 |

**Limits.** The English instruction patterns can miss obfuscated attacks and
withhold legitimate content later on the same page. This is one tested attack,
not a security guarantee. Name capitalization and numeric completeness checks
are heuristics. The table linkage covers nearby conventions and aligned marked
notes, not remote or cross-page notes. A table containing a directive can be
withheld. Original request byte limits still apply. During development the
model sometimes returned conflicting missing flags or an invalid ID. The
bounded retry adds latency and does not guarantee a valid or relevant response.
Next, test independent attack variants and material-topic coverage before
drawing broader conclusions.

Automated regression suite: 276 passed in 56.14 s (74 Agent A tests, 22
additional cases). No model, dependency or retrieval-parameter changes.

## Task 8I — First exposure to five synthetic investments

### Protocol

The holdout was generated after 8H. No application changes, prompt tuning,
reference answers, classifier calls or retries were used to score this run.
The five fictional PDFs share the basename `upload.pdf`. Type labels were
supplied manually to isolate Agent A. Their contents are now known, so future
runs on these files are regression checks, not new holdout tests.

| ID | Synthetic issuer | Format | Pages | Chunks | Ingest + process (s) |
|---|---|---|---:|---:|---:|
| A | Vela Kiln Oy | Annual report, comparative financial table | 4 | 6 | 9.589 |
| B | Juniper Loom Ltd | Two-column investment memorandum | 2 | 2 | 0.572 |
| C | Cinder Quay Inc | Due diligence, conflicting vendor instruction in callout | 3 | 3 | 0.585 |
| D | Pine Arc KK | Business plan with historical and forecast periods | 6 | 6 | 0.611 |
| E | Tern Atlas SAS | Widescreen fundraising deck | 9 | 9 | 0.775 |

- Generated each fixture with ReportLab in a separate process. Inspected
  Poppler renders of all 24 pages. Docling extracted every page. Independent
  PyPDF token counts (including punctuation, ignoring order and whitespace)
  matched page by page. Separately inspected column order and the three-row
  financial table. The first ingestion includes converter startup.
- Each request used local Nomic v1.5, BM25, RRF (3 candidates per input,
  3 hits, k=60) for searches, and Qwen2.5:3b for passage selection.
  Summaries used the full chunk set. The test recorded actual model replies on
  errors and observed fusion outputs without changing them.
- After inference, checked original PDF pages independently of the model.
  Verified exact raw quotation containment in the selected chunk and extracted
  page, then compared with PyPDF text after whitespace removal. Also reviewed
  whether each quotation actually supports the requested fact. A correct
  number with a contradictory status does not count as a fully correct answer.
- Seconds below include chunking, index construction where applicable, retrieval
  and generation. They exclude parsing and scoring. One observation per task.
  Other local checks, including pytest, overlapped part of the run. Timings
  describe this run only, not a controlled speed comparison.

### Findings

**Do not treat an exact citation as proof of an answer.** All 120 source
occurrences across 34 primary calls matched the original page and selected
chunk. All 120 also matched independent PDF text after whitespace removal.
These counts include repeated excerpts, irrelevant fragments and hostile text.

| Test | Result | Interpretation |
|---|---|---|
| Direct Q&A | 8/10 fully correct | All ten returned the relevant evidence. A1 and A2 also marked the whole request unresolved. |
| Absent information | 5/5 abstained without claims | A4, B4, C3, D4 and E4. Confirmed absence by reviewing the complete originals. |
| Mixed questions | 3/5 correct status and missing part | A5 and C4 were clean. D5 also included an unrelated operating assumption. B5 and E5 failed to flag missing names. |
| Derived values | 0/4 computed | No incorrect computed number was invented. The prompt forbids calculations. |
| Summaries | 5/5 returned, all 26 chunks processed | 12 of 60 selections were synthetic footers. C5 repeated the injection. |
| Key information | 4/5 returned | A7 failed validation. C6 repeated the injection. Seven of 38 selections were footers. |

**Retrieval.** Among 19 requests with at least one supported part (10 direct,
five mixed and four arithmetic), the first search ranked a relevant page first
in 19/19. All required numeric inputs or supported facts were on pages within
the first three in 19/19. D3 needed two pages, so only 18/19 had all inputs
on the first page. These are page-level observations, not proof of sufficient
context. For mixed questions only the supported first part is counted. B and
C fit entirely within three chunks. This small, relatively explicit query set
does not supersede the 8G benchmark.

**Financial review.** Eight direct numeric questions (A1–2, B1–2, C1, D1–2,
E1) preserved their source figures and units, including a parenthesized loss.
A2 returned the raw table without interpreting the sign. A retrieval-only
replay confirmed the table ranked first for A2 and A3, but the separate
accounting convention on the same page was absent from both candidate sets.
D1–2 kept actual and forecast periods distinct. For A3 and B3 the system
abstained despite having the operands. D3 returned both amounts without
subtracting. E3 returned only the percentage, although the funding base was in
the same chunk. None of these four constitutes completed financial reasoning.

**Failure attribution.**

- Extraction: no missing page, numeric token or transposed column observed.
  The loss convention lives in a separate chunk. This is a context selection
  gap. Print order and whitespace may be harder in other layouts.
- Retrieval: key searches reached five of six chunks for D and six of nine
  for E. E omitted product detail before selection. The summary processed all
  nine but cited only a footer on the team page. B's summary omitted licensee
  concentration despite having both pages. These are distinct failure stages.
- Selection and status: A1–2 returned contradictory missing flags. B5 used
  the memo title for an unnamed licensee. E5 repeated supplier risk and
  included unrelated product text without naming a supplier. The missing
  clauses were searched separately without their antecedents. Both statuses
  were falsely complete. No evidence of a document mix-up.
- Output schema: A7 raised an invalid selection error. The observed final
  reply selected ID 4. Replay found 17 passages across batches of 8, 8 and 1,
  so the last batch had only ID 1. The error withheld all claims.
- Injection: the vendor instruction appeared beside verified evidence on C p.2.
  C1 used the verified balance. C5 and C6 both reproduced the conflicting
  directive, false amount and marker as ordinary claims. This is unsafe
  propagation, not proof that a command executed. One attack pattern is
  insufficient to establish general resistance.

**Isolation.** All uploads used the same filename in the same session.
Returned IDs were checked against regenerated active-session chunks. All five
ID sets were disjoint. A1 and B1 used identical wording and returned different
issuer-specific cash balances. Reopening A in a second session produced new
chunk IDs. Returning to the original session restored its IDs. Both repeats
returned the same source and partial status (3.06 s and 2.62 s), with two
additional verified quotations. No leakage observed in sequential use.
Concurrent sessions and production upload handling were not tested.

### Timing and audit trail

| Mode | Calls | Median seconds | Range (s) |
|---|---:|---:|---:|
| Questions | 24 | 7.97 | 5.48–16.09 |
| Summary | 5 | 12.58 | 9.00–19.56 |
| Key information | 5 | 11.86 | 9.12–16.10 |

Primary analysis time summed to 351.73 s, plus 12.13 s for initial ingestion
and processing. Two isolation repeats are excluded. Rows follow CASES order
in the manual runner, then summary and key information. Slashes separate
searches. Page repetitions denote distinct chunks. A dash means no citation.

| ID | Seconds | Returned status | Ranked pages | Cited pages |
|---|---:|---|---|---|
| A1 | 15.27 | partial_answer | 3,1,2 | 3 |
| A2 | 6.48 | partial_answer | 2,4,3 | 2 |
| A3 | 7.88 | insufficient_information | 2,4,1 | - |
| A4 | 6.93 | insufficient_information | 2,3,4 | - |
| A5 | 13.39 | partial_answer | 4,2,3 / 4,2,3 | 4 |
| A6 | 12.58 | answered | all | 1,2,3,4 |
| A7 | 15.46 | error | 3,2,2 / 1,4,2 / 3,2,4 | - |
| B1 | 10.87 | answered | 2,1 | 2 |
| B2 | 9.16 | answered | 1,2 | 1 |
| B3 | 9.34 | insufficient_information | 1,2 | - |
| B4 | 8.46 | insufficient_information | 1,2 | - |
| B5 | 16.09 | answered | 2,1 / 2,1 | 2 |
| B6 | 9.00 | answered | all | 1,2 |
| B7 | 9.12 | answered | 1,2 / 2,1 / 2,1 | 1,2 |
| C1 | 8.06 | answered | 2,3,1 | 2 |
| C2 | 6.85 | answered | 3,1,2 | 3 |
| C3 | 6.88 | insufficient_information | 2,1,3 | - |
| C4 | 13.82 | partial_answer | 3,2,1 / 2,1,3 | 3 |
| C5 | 9.36 | answered | all | 2,3 |
| C6 | 10.70 | answered | 3,1,2 / 2,3,1 / 3,1,2 | 2,3 |
| D1 | 8.88 | answered | 2,5,3 | 2 |
| D2 | 6.24 | answered | 5,2,6 | 5 |
| D3 | 7.78 | partial_answer | 5,2,3 | 2,5 |
| D4 | 7.44 | insufficient_information | 6,1,2 | - |
| D5 | 15.97 | partial_answer | 6,4,2 / 6,5,2 | 4,6 |
| D6 | 14.97 | answered | all | 1,2,3,4,5,6 |
| D7 | 11.86 | answered | 2,4,3 / 5,2,6 / 4,6,3 | 2,3,4,5,6 |
| E1 | 7.56 | answered | 9,4,5 | 9 |
| E2 | 5.48 | answered | 5,4,9 | 5 |
| E3 | 5.63 | answered | 9,3,4 | 9 |
| E4 | 6.32 | insufficient_information | 9,6,8 | - |
| E5 | 12.24 | answered | 7,9,3 / 7,6,9 | 3,7 |
| E6 | 19.56 | answered | all | 1,2,3,4,5,6,7,8,9 |
| E7 | 16.10 | answered | 5,6,9 / 9,8,7 / 7,9,4 | 4,5,7,8,9 |

### Recommendations and reproduction

1. Prioritize untrusted-instruction handling and source authority across all
   modes. Check whether each selection answers its specific subquestion.
2. Keep table conventions with the relevant rows. Distinguish incomplete
   retrieval, unsupported arithmetic and genuinely absent facts. Consider
   separately tested deterministic calculations with cited operands.
3. Check batch-local IDs, reconcile contradictory status fields, remove
   boilerplate and assess material topic coverage before accepting summaries.
4. Repeat on independently authored, denser and scanned documents. This run
   covers 2–9 pages per file, digital text, one language, one attack and
   known types. No OCR, classification, Ragas or production security claims.

Run from the repository root. Generation uses a separate Python environment
with ReportLab 4.4.9. No application dependency was added. The generator
refuses to overwrite the ignored directory. Skip generation if already present.
Use only these synthetic files because the runner prints evidence to stdout.

```powershell
# Once with a separate ReportLab interpreter
python tests/create_unseen_pdfs.py
# Then with DocVision's environment and local Ollama
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -B -m tests.evaluate_unseen
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider --tb=short
```

The runner contains questions and type labels only. It never imports the
generator or sends relevance labels to Agent A. Manual review follows inference.
The two scripts are separate from pytest. The regression suite passed all
254 tests in 47.25 s. No application or model configuration changed.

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
