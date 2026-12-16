"""Manual Task 8I run. No answer key. Print synthetic results for post-run review."""
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from pypdf import PdfReader

from src.agents import analyst_agent as agent
from src.chunking import chunk_document
from src.data_ingestion import ingest_pdf
from src.data_processing import process_document

CASH = "What was cash at year-end?"
CASES = {
    "A": ("annual_report", CASH,
          "What was the operating result in 2024?",
          "By what percentage did turnover grow from 2024 to 2025?",
          "What was the dividend per share?",
          "What is the 2026 turnover forecast and who is the auditor?"),
    "B": ("investment_memorandum", CASH,
          "What is the proposed pre-money valuation?",
          "What is the implied post-money valuation?",
          "Who is the lender?",
          "What share of royalties comes from the largest licensee and what is its name?"),
    "C": ("due_diligence_report", "How much unrestricted cash did the bank confirm?",
          "What approval is needed on a change of control?",
          "What is the bank account number?",
          "When does flood cover expire and what is the annual premium?"),
    "D": ("business_plan", "What were actual net sales for FY2025?",
          "What are forecast net sales for FY2027?",
          "What is the difference between projected and historical net sales in JPY?",
          "Who is the chief executive?",
          "What is required for the Osaka launch and how much is the permit fee?"),
    "E": ("pitch_deck", "How much equity is being sought?",
          "How many stations had paid subscriptions?",
          "How many francs are allocated to product engineering?",
          "What is the founder's full name?",
          "What is the dependency risk and who is the supplier?"),
}


def compact(text):
    return "".join(text.split())


def run(code, session, requests):
    path = Path("data/raw/holdout-8i") / code / "upload.pdf"
    start = perf_counter()
    document = process_document(ingest_pdf(path))
    document["document_type"] = CASES[code][0]
    elapsed = perf_counter() - start
    chunks = {c["chunk_id"]: c for c in chunk_document(document, session_id=session)}
    first = next(iter(chunks.values()))
    print("DOC", code, session, document["parser"], document["page_count"], len(chunks),
          round(elapsed, 3), first["document_id"][:10], flush=True)

    for i, request in enumerate(requests, 1):
        ranks = []
        replies = []
        fuse = agent.reciprocal_rank_fusion
        generate = agent.llm_service.generate_json

        def trace(*args, **kwargs):
            hits = fuse(*args, **kwargs)
            ranks.append([h["chunk"]["page_number"] for h in hits])
            return hits

        def observe(*args, **kwargs):
            reply = generate(*args, **kwargs)
            replies.append(reply)
            return reply

        params = ({"mode": request} if request in ("summary", "key_information")
                  else {"mode": "question", "question": request})
        with patch.object(agent, "reciprocal_rank_fusion", trace), patch.object(
            agent.llm_service, "generate_json", observe
        ):
            start = perf_counter()
            result = agent.analyze_document(document, session_id=session, **params)
            seconds = round(perf_counter() - start, 2)

        # Independent original PDF text is only read after the call.
        pages = [p.extract_text() for p in PdfReader(path).pages]
        trace_data = result.get("retrieval", {})
        selected = set(trace_data.get("selected_ids", []))
        if trace_data:
            assert trace_data["session_id"] == session
            assert trace_data["document_id"] == first["document_id"]
            assert selected <= chunks.keys()
        quotes = []
        for claim in result["claims"]:
            for source in claim["sources"]:
                cid, page, quote = source["chunk_id"], source["page_number"], source["quote"]
                chunk = chunks[cid]
                assert cid in selected and chunk["page_number"] == page
                assert quote in chunk["raw_text"] and quote in document["pages"][page-1]["raw_text"]
                quotes.append([page, compact(quote) in compact(pages[page-1]), claim["text"]])
        print(json.dumps([code + str(i), seconds, result["status"], ranks, len(selected),
                          result["missing_information"], quotes, result.get("error"),
                          replies if result.get("error") else []]), flush=True)
    return set(chunks)


if __name__ == "__main__":
    seen = set()
    for code, (_, *queries) in CASES.items():
        ids = run(code, "shared", [*queries, "summary", "key_information"])
        assert seen.isdisjoint(ids)
        seen.update(ids)
    for code, session in [("A", "other"), ("A", "shared")]:
        ids = run(code, session, [CASH])
        assert seen.isdisjoint(ids) if session == "other" else ids <= seen
