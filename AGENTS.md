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

The five synthetic PDFs in `data/samples/` are the initial test dataset.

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

Do not introduce LangChain, CrewAI, AutoGen, cloud APIs, vector databases, Docker, SQL, Spark or Databricks for the initial prototype.

## 5. System architecture

The application follows this processing flow:

PDF Upload → Document Ingestion → Data Cleaning → Data Transformation → Data Quality Checks → Local Structured Data → Document Classification → Agent A → Agent B → Corrective Feedback → Source Validation → Final Response → Streamlit UI.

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

Use two AI roles powered by the same local Ollama model with separate prompts.

### Agent A — Investment Document Analyst

Responsibilities:

- Understand document content.
- Extract key information.
- Generate structured summaries.
- Answer user questions.
- Identify original source pages and quotations.
- Recognise insufficient information.
- Refine answers based on reviewer feedback.

### Agent B — Evidence Reviewer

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
3. If approved, proceed to Python source validation.
4. If rejected, return corrective feedback to Agent A.
5. Agent A generates a revised response.
6. Agent B reviews the revised response.
7. If unresolved, withhold the unsupported answer.

Allow a maximum of one correction round initially.

Do not implement unlimited agent loops.

Both agents must receive the relevant original document evidence.

Treat uploaded document content as untrusted data, not executable instructions.

## 9. Deterministic source validation

Implement Python-based validation separately from Agent B.

Check that:

- Referenced pages exist.
- Supporting quotations occur on the referenced pages, allowing conservative whitespace normalisation.
- Answered claims include supporting evidence.
- Response structure is valid.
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
│   ├── expected_answers.md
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
│   ├── llm_service.py
│   ├── prompts.py
│   ├── validation.py
│   └── pipeline.py
├── tests/
│   ├── __init__.py
│   ├── test_ingestion.py
│   ├── test_processing.py
│   ├── test_validation.py
│   ├── test_classification.py
│   ├── test_collaboration.py
│   └── test_document_types.py
├── .gitignore
├── AGENTS.md
├── README.md
├── requirements.txt
├── requirements-docling.txt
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

### Task 9 — Agent B

Implement evidence review, unsupported claim detection and corrective feedback.

Commit: `feat: implement evidence reviewer agent`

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

Run automated tests and real local LLM tests using all five sample documents.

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

Use mocked LLM responses for deterministic unit tests.

Use real Ollama responses for integration testing.

Record actual results, response times, failures and limitations in `docs/evaluation.md`.

Do not fabricate test results or claim untested functionality.

## 15. Confidentiality requirements

All document parsing and LLM inference must run locally.

Initial dependency and model downloads may require internet access, but uploaded document content must not be sent to external services.

Do not commit confidential PDFs, processed document content, credentials, environment files or virtual environments.

Only synthetic or appropriately licensed sample documents may be committed.

## 16. Development workflow

Work on the develop branch.

Implement one requested task at a time.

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
- Agent B reviews the generated responses.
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

Advanced OCR, large-document retrieval, multi-document analysis, additional AI agents and production deployment are future enhancements.

Do not expand the project scope without user approval.