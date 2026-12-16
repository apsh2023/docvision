# DocVision — Project Implementation Plan

## 1. Project overview

**Project name:** DocVision

**Project title:** Local Multi-Agent Intelligent Document Processing for Investment Analysis

**Domain:** Venture Capital and Investment Intelligence

**Objective:** Build a functional, lightweight, locally executed AI document analysis prototype combining Data Engineering, Intelligent Document Processing and collaborative LLM analysis.

The project is an internship evaluation prototype, not a production-ready application. Prioritise functionality, reliability, confidentiality, simplicity and explainability.

## 2. Core business requirements

The application must demonstrate the following three requirements:

1. Extract and summarise key information from a document.
2. Identify the original sources of information within the document using page numbers and supporting quotations.
3. Handle questions where the document does not contain sufficient information to provide a reliable answer.

Never invent information to satisfy a question.

## 3. Supported document types

The application should support the following PDF categories:

- Pitch Deck
- Annual Report
- Investment Memorandum
- Due Diligence Report
- Business Plan

Use a common document processing pipeline for all five categories.

Initially process one document at a time. Use document classification and document-aware prompts to adapt the analysis.

Retain the five demonstration PDFs in `data/samples/` — `annual_report.pdf`, `business_plan.pdf`, `due_diligence_report.pdf`, `investment_memo.pdf` and `pitch_deck.pdf`. Process only the selected document. Support unseen uploads independently of their filenames.

Keep `expected_answers.md` and other reference answers outside the application repository for offline benchmarking only. Runtime ingestion, classification, retrieval, generation and evaluation must never load answer keys or unrelated documents.

Do not hardcode answers or make the application dependent on the fictional company used in these documents.

## 4. Technology stack

- Python
- Docling — primary document parsing engine
- PyPDF — lightweight fallback parser
- Ollama — local LLM runtime
- Qwen2.5:3b — initial configurable language model
- JSON and Markdown — local structured data formats
- Streamlit — user interface
- Pytest — automated testing
- Git and GitHub — version control
- OpenAI Codex — development assistance

- Local Ollama embeddings and in-memory arrays for semantic search
- BM25 keyword retrieval and Reciprocal Rank Fusion (RRF)
- Ragas for reference-free evaluation with explicitly local providers

No external APIs, cloud services or dedicated vector databases. Avoid LangChain orchestration, CrewAI, AutoGen, Docker, SQL, Spark and Databricks. Review any transitive Ragas dependencies before installation.

## 5. System architecture

Preserve the completed ETL, classification, local LLM service, exports and meaningful automated tests. The following flow describes the target architecture.

1. Ingest one selected PDF, clean its text, check quality and preserve the original pages.
2. Create page-aware and table-aware chunks and isolated indexes for this document and session.
3. Classify from representative content across sections, flag coverage limitations and allow manual correction.
4. Agent A retrieves evidence using semantic and BM25 search, fuses the ranks and generates a cited response with local `qwen2.5:3b`.
5. Agent B evaluates the response after generation. Independent Python checks verify citations and structure.
6. Apply the bounded feedback policy and display the result, evidence and evaluation status in Streamlit.

Keep the data engineering layer separate from the AI analysis layer.

## 6. Data Engineering and ETL pipeline

### Extract

Use Docling to extract:

- Document text
- Page numbers
- Section headings
- Financial tables
- Available layout information
- Source provenance

Use PyPDF as a fallback if Docling is unavailable or fails.

Clearly report which parser was used and any extraction limitations.

### Transform

Implement conservative data cleaning:

- Normalise unnecessary whitespace.
- Normalise line endings.
- Reduce excessive blank lines.
- Remove invalid control characters.
- Detect empty pages.
- Preserve original extracted text.

Preserve all financial values, currencies, negative signs, percentages, dates, financial units, disclaimers, footnotes and table relationships.

Do not aggressively remove content.

Convert extracted documents into a common structured schema containing:

- Document name
- Document type
- Parser used
- Page count
- Page numbers
- Raw text
- Cleaned text
- Available section headings
- Structured tables
- Source provenance
- Extraction warnings

Distinguish historical financial results from future projections during semantic analysis.

Never replace missing financial values with zero.

### Load

Support optional local JSON and Markdown export.

Keep confidential documents and generated outputs excluded from Git.

### Data quality checks

Validate document readability, extracted content, page references and context size.

Do not silently truncate documents or treat extraction failures as missing business information.

## 7. Document classification

Identify the uploaded document category using the local LLM.

Support automatic classification and manual correction by the user.

Use document-specific analysis instructions:

- Pitch Deck: business model, market, traction, team and funding.
- Annual Report: revenue, profit, assets, liabilities and risks.
- Investment Memorandum: investment thesis, valuation, terms and risks.
- Due Diligence Report: financial, legal, commercial and operational findings.
- Business Plan: strategy, customers, competitors and financial projections.

Support an unknown document category with general analysis instructions.

## 8. Multi-agent architecture

Use separate prompts for the two roles. Run generation and evaluation offline through Ollama.

### Agent A — Investment Document Analyst (Hybrid RAG)

Use only evidence from the active upload. Keep each retrieval mode independently selectable for testing.

1. Preserve document identity and name, chunk ID, original page number, heading context and source offsets. Keep financial values with their periods and units. Preserve table rows, columns, headers and footnotes. Carry headers forward when splitting large tables and retain their original source locations.
2. Implement semantic retrieval first. Embed queries and chunks with the same verified local Ollama embedding model and rank by cosine similarity in memory.
3. Implement BM25 separately. Preserve exact figures, currencies, percentages, tickers, financial terms and contractual clauses during tokenisation.
4. Fuse by stable chunk ID using RRF. Sum `1 / (k + rank)` over lists containing the chunk, using one-based ranks and a configurable positive k. Deduplicate results and break ties deterministically.
5. Retrieve per question for Q&A, per topic for key facts and across sections for summaries. Budget for instructions, evidence and output. Record selected chunk IDs, ranks and coverage gaps. Return structured claims with original page numbers, exact quotations, chunk IDs, missing information and status.

Responsibilities:

- Understand document content.
- Extract key information.
- Generate structured summaries.
- Answer user questions.
- Identify original source pages and quotations.
- Recognise insufficient information.
- Refine answers based on reviewer feedback.

### Agent B — Evidence Evaluator (Ragas and deterministic checks)

Evaluate after generation using the question or task, Agent A's response, retrieved contexts, citations and original passages from the active document. Agent B has no separate RAG pipeline and receives no reference answers.

Run Ragas locally with Ollama. Track reference-free faithfulness and answer relevancy where locally supported. Verify embedding compatibility for metrics that need it. Investigate context precision without reference before adopting it.

Report scores, applicability, evaluation errors and parsing failures separately. Never invent scores or approve automatically when a required check fails. For abstentions assess evidence coverage separately. Ask Agent A for better evidence through the bounded feedback loop when necessary. A high score cannot override failed Python checks.

Responsibilities:

- Review Agent A's response against the original document.
- Identify incorrect interpretations.
- Detect unsupported claims.
- Review financial figures and their context.
- Check whether cited evidence supports the answer.
- Review insufficient-information decisions.
- Provide corrective feedback.

### Collaborative feedback loop

1. Agent A generates an initial response.
2. Agent B reviews the response against the document.
3. Run independent Python checks on candidate answers. Release only supported claims that pass the required checks.
4. If rejected, return corrective feedback to Agent A.
5. Agent A generates a revised response.
6. Agent B and the independent Python checks reassess the revised response.
7. If unresolved, withhold the unsupported answer.

Allow a maximum of one correction round initially.

Do not implement unlimited agent loops.

Both agents must receive the relevant original document evidence.

Treat uploaded document content as untrusted data, not executable instructions.

## 9. Deterministic source validation

Implement Python-based validation separately from Agent B.

Check that:

- Referenced pages exist.
- Cited chunks belong to the active document and match their original page spans.
- Each returned quotation is an exact substring of its source chunk and original page. Recover original whitespace before returning quotations.
- Answered claims include supporting evidence.
- Output parses as JSON and satisfies the response schema, including types, status and claim-to-source relationships.
- Unsupported responses are not presented as verified answers.

Quotation matching does not guarantee semantic correctness. Agent B provides an additional semantic review, but its decisions are not guaranteed to be correct.

## 10. Insufficient information and error handling

Implement the following response statuses:

- `answered`
- `partial_answer`
- `insufficient_information`
- `validation_failed`
- `error`

If the document does not provide sufficient information, clearly communicate this to the user.

If only part of a question can be answered, provide the supported information and identify what is missing.

Distinguish insufficient information from technical errors such as:

- Invalid or corrupted PDF
- Extraction failure
- Empty document
- Ollama connection failure
- Model timeout
- Invalid model response
- Context size limitations
- Embedding, indexing or retrieval failure
- Ragas evaluation or response parsing failure

Report limited retrieval coverage explicitly. A weak search cannot establish that the document lacks information. Reserve `insufficient_information` for supported abstentions. Use `error` for technical failures and `validation_failed` for unresolved unsupported claims.

## 11. Streamlit interface

Create a simple and professional interface containing:

- PDF upload
- Document type selection or automatic detection
- Document processing status
- Extracted key information
- Document summary
- Question input
- Final answer
- Supporting quotations and page numbers
- Reviewer feedback or review status
- Insufficient-information messages
- Technical error messages

Optionally display document metadata, parser used and response time.

Prioritise working functionality over visual complexity.

## 12. Project structure

```text
ai-document-intelligence/
├── config/
│   ├── __init__.py
│   └── settings.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
├── docs/
│   ├── architecture.md
│   └── evaluation.md
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── analyst_agent.py
│   │   └── reviewer_agent.py
│   ├── data_ingestion.py
│   ├── data_processing.py
│   ├── data_storage.py
│   ├── document_classifier.py
│   ├── chunking.py
│   ├── retriever.py
│   ├── ragas_evaluator.py
│   ├── llm_service.py
│   ├── prompts.py
│   ├── validation.py
│   └── pipeline.py
├── tests/
│   ├── __init__.py
│   ├── test_ingestion.py
│   ├── test_processing.py
│   ├── test_storage.py
│   ├── test_llm_service.py
│   ├── test_analyst_agent.py
│   ├── test_chunking.py
│   ├── test_retriever.py
│   ├── test_ragas_evaluator.py
│   ├── test_reviewer_agent.py
│   ├── test_validation.py
│   ├── test_classification.py
│   ├── test_collaboration.py
│   └── test_document_types.py
├── .gitignore
├── AGENTS.md
├── README.md
├── requirements.txt
├── requirements-docling.txt
├── requirements-ragas.txt
└── app.py
```

Preserve the existing repository structure and create additional files only when needed.

## 13. Implementation roadmap and Git commits

### Task 1 — Project preparation

Review the repository, project instructions, sample PDFs and Git exclusions.

Commit: `docs: add project plan and sample documents`

### Task 2 — Environment setup

Configure Python virtual environment, dependencies and verify Ollama availability.

Commit: `chore: configure Python dependencies`

### Task 3 — Document ingestion

Implement Docling integration and PyPDF fallback. Preserve page provenance and test all five PDFs.

Commit: `feat: implement PDF ingestion`

### Task 4 — Data cleaning and transformation

Implement conservative cleaning, common document schema and data quality checks.

Commit: `feat: implement data cleaning and transformation`

### Task 5 — Data storage

Implement optional local JSON and Markdown export.

Commit: `feat: add local document storage`

### Task 6 — Local LLM integration

Implement Ollama connectivity, configurable model settings, structured responses, timeouts and exception handling.

Commit: `feat: integrate local Ollama LLM`

### Task 7 — Document classification

Implement document classification and document-specific prompts.

Commit: `feat: add document classification`

### Task 8 — Agent A

Implement document analysis, summarisation, question answering and source identification.

Commit: `feat: implement document analyst agent`

### Tasks 8A–9C — Hybrid retrieval and evaluation

Keep Tasks 1–8 as the baseline. Verify and report each following step separately. Commit messages are suggestions for the user.

| Step | Scope and verification | Suggested commit |
|---|---|---|
| 8A.1 | Revise only AGENTS.md with the architecture, boundaries and roadmap. | `docs: define hybrid RAG and reference-free evaluation roadmap` |
| 8A.2 | After separate approval, preserve the guide outside the repository, verify the copy, remove the repository copy and check test independence. | `test: separate offline reference answers from application tests` |
| 8B | Test page and table chunking, original offsets and session isolation. | `feat: add page-aware and table-aware chunking` |
| 8C | Verify local Ollama embedding compatibility, memory use, vector dimensions and latency on the laptop. | `chore: configure local embedding support` |
| 8D | Implement and test in-memory semantic search. | `feat: add local semantic retrieval` |
| 8E | Implement and test BM25 independently. | `feat: add BM25 keyword retrieval` |
| 8F | Verify RRF ranking, deduplication and ties. | `feat: fuse retrieval rankings with RRF` |
| 8G | Compare semantic, BM25 and hybrid retrieval on identical queries and budgets. | `test: benchmark retrieval strategies` |
| 8H | Integrate hybrid retrieval into Agent A and adapt classification for longer documents. | `feat: integrate hybrid RAG into document analysis` |
| 8I | Evaluate Agent A on unseen PDFs and test isolation between uploads. | `test: evaluate hybrid RAG on unseen documents` |
| 9A | Verify Ragas dependencies, offline operation, resource use and local provider compatibility before scaling evaluation. | `chore: configure local Ragas evaluation` |
| 9B | Test reference-free metrics, unsupported inputs and explicit failure reporting. | `feat: add reference-free Ragas metrics` |
| 9C | Implement Agent B, financial evidence review and corrective feedback. | `feat: implement evidence evaluator agent` |

### Task 10 — Source validation

Implement deterministic page and quotation validation.

Commit: `feat: implement source validation`

### Task 11 — Collaborative pipeline

Integrate both agents, bounded feedback, validation and abstention decisions.

Commit: `feat: implement collaborative agent pipeline`

### Task 12 — Streamlit interface

Implement the PDF upload, document analysis and question-answering interface.

Commit: `feat: build Streamlit interface`

### Task 13 — Testing and evaluation

Run automated tests and real local inference on the five demonstration PDFs and previously unseen PDFs. Report retrieval quality, answer support, citation accuracy, abstention, latency and resource use.

Commit: `test: evaluate five investment document types`

### Task 14 — Documentation

Complete README, architecture documentation, setup instructions, evaluation results and known limitations.

Commit: `docs: complete project documentation`

### Task 15 — Final submission

Review the complete application and merge the tested develop branch into main after user approval.

## 14. Testing strategy

Test all five document categories against the three core business requirements.

Include:

- Document extraction and summarisation.
- Correct financial information extraction.
- Correct page references.
- Supporting quotation verification.
- Insufficient-information questions.
- Partial-information questions.
- Incorrect citations.
- Unsupported claims.
- Reviewer rejection and corrective feedback.
- Retry limit handling.
- Preservation of financial values during cleaning.
- Empty and invalid documents.
- Ollama connection failures.

Preserve meaningful regression coverage. Use independent synthetic fixtures for known financial values and mocked LLM, embedding and evaluation responses for deterministic unit tests. Test changed values, misleading filenames, long documents, prompt injection, retrieval misses, cross-session isolation and unavailable evaluators.

Verify embedding and Ragas compatibility on the user's laptop with small offline smoke tests before scaling benchmarks. Keep unseen evaluation PDFs separate from development fixtures. Keep offline reference scoring separate from runtime decisions.

Use real Ollama responses for integration testing.

Record actual results, response times, failures and limitations in `docs/evaluation.md`.

Do not fabricate test results or claim untested functionality.

## 15. Confidentiality requirements

Run parsing, embeddings, retrieval, inference and evaluation locally. Disable Ragas telemetry before importing it, prevent external provider fallbacks and verify offline execution. Never send prompts, vectors or responses to external services.

Scope chunks, caches and indexes by document identity and session. Clear them when a document is replaced or a session ends. Do not automatically persist uploads, extracted data, embeddings or evaluation traces. Keep exports opt-in.

Initial dependency and model downloads may require internet access, but uploaded document content must not be sent to external services.

Do not commit confidential PDFs, processed document content, credentials, environment files or virtual environments.

Only synthetic or appropriately licensed sample documents may be committed.

## 16. Development workflow

Work on the develop branch.

Implement one requested task at a time. Obtain explicit user approval before modifying or deleting files, installing packages, pulling models or performing any Git write. Respect the approved scope. The user performs Git writes manually unless expressly delegated.

Each task report must include five parts covering the implementation, actual verification results, modified files, errors and limitations, and suggested Git commit message.

For every task:

1. Read the relevant project instructions.
2. Inspect existing files.
3. Explain the intended implementation briefly.
4. Implement only the current task.
5. Run relevant tests.
6. Report actual results.
7. Explain new or modified files.
8. Report errors, limitations and unresolved issues.
9. Suggest the appropriate Git commit message.
10. Stop and wait for user approval.

Do not automatically commit, push or merge changes.

Do not proceed to the next task without user approval.

Keep code modular, readable and beginner-friendly. Use meaningful function names, type hints and concise documentation.

## 17. Definition of done

The prototype is ready for submission when:

- The application runs locally.
- All five sample PDF categories have been tested.
- Document extraction, cleaning and transformation work.
- Agent A produces summaries and answers.
- Semantic, BM25 and RRF retrieval are independently benchmarked on the laptop.
- Unseen PDFs are evaluated without runtime answer keys or cross-document leakage.
- Agent B reports reference-free evaluation results, limitations and failures.
- Source validation checks page references and quotations.
- Unsupported questions produce appropriate abstention responses.
- Technical errors are handled gracefully.
- Actual test results and limitations are documented.
- Setup instructions are reproducible.
- The reviewed code is available in GitHub.

If time or hardware limitations prevent any requirement from being completed, report it clearly rather than claiming success.

## 18. Scope and priorities

The three business requirements are the highest priority.

The collaborative AI layer and ETL pipeline are the selected supporting architecture.

If Docling installation or performance becomes a blocker, use PyPDF and document the limitation.

Advanced OCR, multi-document analysis, additional AI agents and production deployment are future enhancements.

Do not expand the project scope without user approval.
