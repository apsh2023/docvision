"""Agent B boundary tests. No live model or answer key needed."""
from unittest.mock import patch

import pytest

from src.agents.reviewer_agent import evaluate_answer
from src.chunking import chunk_document


@pytest.fixture
def case():
    text = "Cash was EUR 42 million."
    doc = {"document_name": "report.pdf", "page_count": 1,
           "pages": [{"page_number": 1, "raw_text": text}]}
    chunk, = chunk_document(doc, session_id="s")
    source = {"page_number": 1, "quote": text, "chunk_id": chunk["chunk_id"]}
    answer = {"status": "answered", "claims": [{"text": text, "sources": [source]}],
              "missing_information": [], "retrieval": {
                  "session_id": "s", "document_id": chunk["document_id"],
                  "selected_ids": [chunk["chunk_id"]]}}
    with (patch("src.agents.reviewer_agent.llm_service.generate_json") as judge,
          patch("src.ragas_evaluator._metrics") as factory):
        judge.return_value = {"supported": [1], "gap_found": False}
        factory.return_value = {
            "faithfulness": factory.faithfulness, "answer_relevancy": factory.relevancy
        }
        factory.faithfulness.score.return_value.value = 1.0
        factory.relevancy.score.return_value.value = 0.9
        yield doc, answer, judge, factory


def review(case):
    return evaluate_answer(*case[:2], question="What was cash?", session_id="s")


def test_supported(case):
    result = review(case)
    assert result["status"] == "supported"
    assert result["metrics"]["faithfulness"]["score"] == 1
    assert "approved" not in result


@pytest.mark.parametrize("bad", ["EUR 24 million", "USD 42 million", "EUR 42 billion", "EUR -42 million"])
def test_high_scores_cannot_override_financial_mismatch(case, bad):
    case[1]["claims"][0]["text"] = bad
    result = review(case)
    assert result["status"] == "unsupported" and result["flagged_claims"] == [1]
    assert bad not in case[3].faithfulness.score.call_args.kwargs["retrieved_contexts"]


def test_semantic_issue(case):
    case[2].return_value["supported"] = []
    assert review(case)["status"] == "unsupported"


def test_partial(case):
    case[1].update(status="partial_answer", missing_information=["and liabilities?"])
    assert review(case)["status"] == "partial"
    case[2].return_value["gap_found"] = True
    assert review(case)["status"] == "needs_review"


def test_abstention_reviews_evidence_without_fake_scores(case):
    case[2].return_value["supported"] = []
    case[1].update(status="insufficient_information", claims=[], missing_information=["owner?"])
    result = review(case)
    assert result["status"] == "abstention_consistent"
    assert all(m["score"] is None for m in result["metrics"].values())
    case[3].assert_not_called()
    case[1]["warnings"] = ["Search covered selected chunks only."]
    assert review(case)["status"] == "needs_review"


@pytest.mark.parametrize("field", ["session_id", "document_id", "selected_ids"])
def test_wrong_scope_stops_before_models(case, field):
    case[1]["retrieval"][field] = ["foreign"] if field == "selected_ids" else "other"
    assert review(case)["status"] == "error"
    case[2].assert_not_called()
    case[3].assert_not_called()


def test_upstream_error(case):
    case[1]["status"] = "error"
    assert review(case)["status"] == "error"
    case[2].assert_not_called()


def test_malformed_judgement(case):
    case[2].return_value["supported"] = [True]
    assert review(case)["review_status"] == "error"


def test_failed_metric_does_not_pass(case):
    case[3].faithfulness.score.side_effect = ValueError()
    result = review(case)
    assert result["status"] == "needs_review"
    assert result["metrics"]["faithfulness"]["status"] == "error"


def test_oversized_review_is_explicit(case):
    case[1]["claims"][0]["text"] = "a" * 4000
    assert review(case)["review_status"] == "error"
    case[2].assert_not_called()


@pytest.mark.parametrize("ids,expected", [(["1"], "supported"), (["01"], "error"), ([99], "error")])
def test_only_exact_claim_keys(case, ids, expected):
    case[2].return_value["supported"] = ids
    assert review(case)["status"] == expected


def test_low_relevance_needs_review(case):
    case[3].relevancy.score.return_value.value = 0.0
    assert review(case)["status"] == "needs_review"


def test_abstention_with_missed_evidence(case):
    case[1].update(status="insufficient_information", claims=[], missing_information=["cash?"])
    case[2].return_value = {"supported": [], "gap_found": True}
    result = review(case)
    assert result["status"] == "needs_review" and result["evidence_for_missing"]
    case[3].assert_not_called()

