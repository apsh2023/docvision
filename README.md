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

## Build and run locally

Install 64-bit Python 3.10 and the Ollama runtime for your operating system. Open a terminal in the repository root (the folder containing `app.py`). Streamlit runs the Python source directly, so there is no separate build step.

### 1. Create the Python environment

**Windows (PowerShell)**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-ragas.txt
```

**Linux and macOS (Bash or Zsh)**

```bash
python3.10 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt -r requirements-ragas.txt
```

If your Python 3.10 installation uses the command `python3`, check `python3 --version` and substitute `python3` for `python3.10` above. The commands below use the virtual environment directly, so activation is optional.

The core environment includes PyPDF. Install Ragas as shown above to enable Agent B's verification metrics. DocVision withholds answers when required metrics are unavailable.

**Optional Docling setup.** The project uses Docling when available and falls back to PyPDF, which may preserve less table structure. On Windows x64, install the tested CPU-only dependencies with the following command.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-docling.txt
```

On Linux and macOS, start with PyPDF. The project's `requirements-docling.txt` pins Windows-tested PyTorch builds. For Docling on these platforms, install a compatible PyTorch and torchvision pair for your system first, then run `./.venv/bin/python -m pip install "docling==2.159.0"`.

### 2. Start Ollama and download the models

On Windows or macOS, open the Ollama app. On Linux, check whether the Ollama service is running with `ollama list`. If no server is running, start `ollama serve` in a separate terminal and leave it open. The following commands work on all three platforms.

```sh
ollama pull qwen2.5:3b
ollama pull nomic-embed-text:v1.5
ollama list
```

Confirm that both names appear in the list. The initial package and model downloads require internet access. Document analysis uses the local Ollama service at `http://localhost:11434`. The model names, endpoint and timeout are defined in [config/settings.py](config/settings.py).

### 3. Launch DocVision

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux and macOS (Bash or Zsh)**

```bash
./.venv/bin/python -m streamlit run app.py
```

Open [DocVision](http://127.0.0.1:8501) or use the local URL printed by Streamlit. Upload [the sample annual report](data/samples/annual_report.pdf) and wait for **Overview** to finish. Select **Key information** and click **Extract key information**. In **Ask about this company**, try “What was the annual revenue in 2025?” Expand a source to compare the quotation and page number with the PDF. If an answer is withheld, open **Technical evaluation details** to inspect the review.

Press **Ctrl+C** in the Streamlit terminal to stop the app. For later sessions, start Ollama and repeat only the launch command.

### Run the automated tests

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**Linux and macOS (Bash or Zsh)**

```bash
./.venv/bin/python -m pytest -q
```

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
