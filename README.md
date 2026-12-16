# DocVision

### Local AI-Powered Investment Document Intelligence

DocVision is an interactive AI prototype designed to transform financial and business PDF documents into structured, evidence-based insights.

The project combines Data Engineering, Hybrid Retrieval-Augmented Generation (RAG), local AI models and multi-agent verification to explore reliable, transparent and confidential document analysis.

## Key Features

| Feature | Description |
|---|---|
| Company Overview | Generate company summaries and financial highlights. |
| Key Information | Extract relevant financial information, business strategies and risks. |
| Original Sources | Trace findings to original quotations and page numbers. |
| Document Question Answering | Ask natural-language questions about uploaded documents. |
| Insufficient Information Handling | Identify missing information and avoid unsupported answers. |

The interactive Streamlit dashboard presents business insights, financial visualizations and expandable source references.

## System Architecture

```mermaid
flowchart TD
    A[PDF Upload] --> B[ETL: Extraction and Cleaning]
    B --> C[Document Classification and Chunking]
    C --> D[Hybrid RAG]
    C --> E[Document-Wide Analysis]
    D --> F[Agent A: Document Analyst]
    E --> F
    F --> G[Independent Python Validation]
    G --> H[Agent B: Evidence Evaluator]
    H --> I[Ragas Evaluation]
    I --> J[Final Verification Decision]
    J --> K[Interactive Streamlit Dashboard]
```

## Technical Approach

- **ETL Pipeline:** Extract, clean and structure PDF content while preserving financial values, tables, reporting periods and original sources.
- **Hybrid RAG:** Combine semantic retrieval and BM25 keyword search using Reciprocal Rank Fusion to improve evidence retrieval.
- **Agent A — Document Analyst:** Generate summaries, extract key information and answer questions using document evidence