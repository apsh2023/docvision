# DocVision — My Engineering Journey

**What I chose, why I chose it, what I discovered and what I learned.**

## 1. From expected answers to document-grounded AI

Initially, I considered giving the model expected answers to help it learn what a correct response should look like. I then realized that if those answers were accessible during inference, successful tests could simply reflect access to the answer key rather than genuine document understanding.

I did not fine-tune the model. Instead, I removed the expected-answer file from the repository and kept it separately for evaluation. I chose RAG so that the model retrieves evidence from the uploaded document rather than relying on predefined answers. I also tested previously unseen synthetic documents and checked for information leakage between document sessions.

**My learning:** Training, retrieval and evaluation are different processes. Evaluation data must remain separate from runtime inputs. Removing an answer key reduces leakage risk, but does not by itself prove generalization.

## 2. Starting with the data, not the chatbot

I wanted to build a system that could extract useful investment information, show where it came from and acknowledge when evidence was insufficient. My first concern was whether the underlying data could be trusted.

I chose Docling for structured PDF extraction, with PyPDF as a fallback. I preserved original quotations, page numbers, table context, currencies and reporting periods rather than aggressively cleaning financial text. I used session-based, in-memory retrieval instead of introducing a separate database for a single-document prototype.

**My learning:** A strong language model cannot compensate for lost table headers, incorrect reporting periods or broken source references. Data engineering is the foundation of reliable RAG.

## 3. Why local models and Hybrid RAG?

Confidentiality and my 16 GB laptop shaped the design. I chose Ollama as the runtime, Qwen2.5:3B as a practical small language model and Nomic Embed Text v1.5 for local embeddings. This was a resource-conscious choice, not a claim that these models outperform all alternatives.

Semantic retrieval can recognize paraphrases, while BM25 helps find exact financial terms and years. I combined both with Reciprocal Rank Fusion and tested the approaches rather than assuming hybrid retrieval would be better.

| Retrieval method | Top-1 | Top-3 |
|---|---:|---:|
| Semantic | 90% | 100% |
| BM25 | 90% | 90% |
| Hybrid | 95% | 100% |

**My finding:** Hybrid retrieval improved top-1 results on my 20-question synthetic benchmark. However, finding the right passage does not guarantee a correct answer. I also separated document-wide summarisation from targeted question retrieval to avoid limiting summaries to a few passages.

## 4. Why two agents and an additional validation layer?

I realized that a single agent could generate a convincing but incorrect answer. I separated analysis from verification, then added deterministic checks because a second agent can also make mistakes.

```mermaid
flowchart TD
    A[Uploaded PDF] --> B[ETL: extract, clean, classify and chunk]
    B --> C[In-memory document and evidence index]
    C --> D[Hybrid RAG for targeted questions]
    C --> E[Document-wide summary processing]
    D --> F[Agent A: select evidence and generate claims]
    E --> F
    F --> G[Independent Python source validation]
    G --> H[Agent B: bounded claim and evidence batches]
    H --> I[Ragas evaluation]
    I --> J[Final verification decision]
    J --> K[Streamlit: findings, sources or uncertainty]
```

The ETL pipeline prepares page-aware and table-aware chunks before analysis. Agent A selects relevant chunks for questions or processes broader document coverage for summaries. Agent B reviews complete claims and their linked evidence in smaller batches, rather than independently splitting the original PDF. This helps manage the local model's context limit without silently discarding evidence.

- **Agent A — Analyst:** selects evidence and generates structured claims, summaries and answers.
- **Python validation:** checks document identity, response structure, page references, chunk identifiers and exact quotations using deterministic rules.
- **Agent B — Evidence evaluator:** reviews whether claims are supported by the associated evidence. Ragas adds faithfulness and relevancy signals.

I added Python validation because a second AI judgment is not enough. Both agents use the same local model, so their errors may be correlated. Python can verify source integrity without relying on another probabilistic judgment, but it cannot prove that a quotation has been interpreted correctly.

**My learning:** Source integrity, semantic correctness and relevance are separate problems. Combining different checks is more meaningful than simply adding more agents.

## 5. Why five different PDF categories?

I wanted to test different information needs and structures rather than optimize for a single annual report.

| PDF | What I wanted to test |
|---|---|
| Annual report | Historical financial figures, tables and reporting periods |
| Pitch deck | Funding needs and strategic growth plans |
| Investment memorandum | Valuation and investment terms |
| Due diligence report | Risk factors and customer concentration |
| Business plan | Forecasts versus historical results |

Synthetic documents gave me known expected answers without exposing confidential data. I also tested missing information and partial questions. Five additional unseen synthetic PDFs introduced different companies, currencies, layouts and hostile document instructions.

Direct-answer results improved from 8/10 to 10/10 and partial answers from 3/5 to 5/5 after focused Agent A fixes. Hostile instruction reproduction fell from 2/3 to 0/3 in the same regression cases. These improvements were measured on repeated cases, not proof of generalization or complete injection protection.

**My learning:** Test data should expose weaknesses, not just demonstrate successful examples. 

## 6. Problems that changed my understanding

| Problem I encountered | What I investigated or changed | What I learned |
|---|---|---|
| Correct revenue answer withheld | Retrieval ranked the correct passage first, but Agent A added an irrelevant profit claim. I introduced more focused financial evidence selection. | Correct facts can still be irrelevant to a question. |
| Reviewer context exceeded | I introduced bounded evidence batches, retaining complete claims and linked sources. | Context management must preserve evidence, not silently truncate it. |
| Correct expansion plan rejected | I extended diagnostics and reproduced the rejection three times. Reversing claim order in a separate check produced acceptance. | AI reviewers can be inconsistent; ordering effects were not isolated from model variability. |
| Faithfulness of 1.0 with incomplete coverage | I inspected statement-level verdicts: five candidate claims produced only one Ragas verdict. | A perfect score can hide incomplete evaluation. Coverage matters. |
| Partial question failed | Agent A selected evidence while also marking the auditor subquestion unanswered. A retry sometimes resolved it, sometimes did not. | Missing evidence and technical inference failure must be distinguished. |

The reviewer and metric findings were particularly valuable: I learned to inspect intermediate outputs rather than trust a final score. I kept safeguards in place instead of lowering thresholds to make the interface appear successful.

## 7. Learning by building and testing

I used Codex for implementation, debugging and test execution, with incremental tasks, manual Git checkpoints and review of actual results. I used live local-model experiments and manual UI testing alongside automated tests. The latest confirmed diagnostic checkpoint had 442 passing tests, yet manual testing still exposed reliability problems.

### Manual UI test — the same revenue figure across three views

I uploaded the five-page synthetic [annual report](../data/samples/annual_report.pdf) to DocVision. Preparation took 33.5 seconds and the application correctly classified it as an annual report. I then checked the same financial fact in all three views.

| View | What I observed | Result for 2025 revenue |
|---|---|---|
| Overview | The executive summary showed SEK 12.5 million and marked the findings as supported by cited evidence. | Passed |
| Key information | The financial performance section showed SEK 12.5 million and linked Source 1 to page 2. | Passed |
| Ask about this company | I asked “What was the annual revenue in 2025?” The application displayed “Unsupported answer · Withheld” and repeated the question under “For further investigation”. | Failed |

I checked the income statement on page 2 of the original PDF. It states “Annual revenue in 2025 was SEK 12.5 million.”

The application withheld an answer it could not verify, but the question was answerable. Both Key information and Ask about this company displayed a limited-coverage warning, so that warning alone does not explain the different outcomes. The screenshot does not show the candidate answer or the expanded review notes. I cannot confirm whether this run repeated the earlier passage-selection problem or failed at another stage.

**Acceptance remains open.** On a repeat test, I would capture the selected passages, candidate claims and reviewer reasons. A pass requires the correct revenue, currency, unit and year with a verifiable quotation from page 2.

### Remaining work

My priority is a useful, interactive interface with three working analysis modes, traceable sources and honest missing-information responses. Final acceptance testing remains pending. Reviewer consistency, claim-level evaluation coverage and partial-answer reliability are not yet established as resolved.

For a future version, I would investigate independent reviewer retrieval, bounded corrective feedback and stronger financial checks. I would measure their benefit before adding architectural complexity.

**My biggest takeaway:** Building reliable AI is not just connecting a model to documents. It requires preserving data, testing assumptions, investigating failures, interpreting evaluation metrics critically and communicating uncertainty to users.
