"""Manual local evaluation on the synthetic 8I memo. No reference answers."""
from copy import deepcopy
from time import perf_counter

from src.agents.analyst_agent import analyze_document
from src.agents.reviewer_agent import evaluate_answer
from src.data_ingestion import ingest_pdf
from src.data_processing import process_document


def main():
    document = process_document(ingest_pdf("data/raw/holdout-8i/B/upload.pdf"))
    document["document_type"] = "investment_memorandum"
    for question in (
        "What was cash at year-end?",
        "What share of royalties comes from the largest licensee and what is its name?",
        "Who is the lender?",
    ):
        start = perf_counter()
        original = analyze_document(document, mode="question", question=question, session_id="demo")
        print(question, original["status"], round(perf_counter()-start, 2),
              [c["text"] for c in original["claims"]], original["missing_information"], flush=True)
        cases = {"original": original}
        if "cash" in question and original["claims"]:
            changed = deepcopy(original)
            changed["claims"][0]["text"] = "Cash at year-end was GBP 987 thousand."
            cases["altered"] = changed
        for label, answer in cases.items():
            start = perf_counter()
            result = evaluate_answer(document, answer, question=question, session_id="demo")
            print(label, round(perf_counter()-start, 2), result, flush=True)


if __name__ == "__main__":
    main()
