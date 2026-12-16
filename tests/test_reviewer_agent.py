"""Agent B boundary tests. No live model or answer key needed."""
import json
from unittest.mock import patch

import pytest

from src.agents.reviewer_agent import evaluate_answer
from src.chunking import chunk_document


def verdict(supported):
    return {"reason": "Evidence checked", "supported": supported}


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
        judge.return_value = {"1": verdict(True)}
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
    case[2].return_value = {"1": verdict(False)}
    assert review(case)["status"] == "unsupported"


def test_partial(case):
    case[1].update(status="partial_answer", missing_information=["and liabilities?"])
    case[1]["warnings"] = ["Limited retrieval"]
    case[2].side_effect = [{"1": verdict(True)}, {"supported": [], "gap_found": False}]
    result = review(case)
    assert result["status"] == "partial" and result["coverage"] == "limited"
    assert result["feedback"] == [] and result["warnings"]
    case[2].side_effect = [{"1": verdict(True)}, {"supported": [], "gap_found": True}]
    assert review(case)["status"] == "needs_review"


def test_abstention_reviews_evidence_without_fake_scores(case):
    case[2].return_value = {"supported": [], "gap_found": False}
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
    assert result["status"] == "error"
    assert result["metrics"]["faithfulness"]["status"] == "error"


def test_oversized_review_is_explicit(case):
    case[1]["claims"][0]["text"] = "a" * 4000
    assert review(case)["review_status"] == "error"
    case[2].assert_not_called()


@pytest.mark.parametrize("ids,expected", [(["1"], "supported"), (["01"], "error"), ([99], "error")])
def test_only_exact_claim_keys(case, ids, expected):
    case[2].return_value = {ids[0]: verdict(True)}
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


def large_case(case, conflict=False):
    doc, answer, judge, _ = case
    statements = ["Revenue in 2024 was EUR 42 million.", "Operating expenses fell.",
                  "Revenue in 2024 was EUR 48 million." if conflict else "Net profit was EUR 6 million."]
    doc["pages"] = [{"page_number": i, "raw_text": text + " " + "é" * 650}
                    for i, text in enumerate(statements, 1)]
    doc["page_count"] = 3
    chunks = chunk_document(doc, session_id="s")
    assert len(chunks) == 3
    answer["retrieval"].update(document_id=chunks[0]["document_id"],
                               selected_ids=[c["chunk_id"] for c in chunks])
    answer["claims"] = [{"text": text, "sources": [{"chunk_id": c["chunk_id"],
                         "page_number": c["page_number"], "quote": text}]}
                        for text, c in zip(statements, chunks)]

    def support(content, *, system_prompt, response_schema=None):
        assert len((system_prompt + content).encode()) <= 3300
        data = json.loads(content)
        if data["claims"]:
            assert all(key.startswith("P") for key in data["passages"])
        for claim in data["claims"].values():
            assert all(str(cid) in data["passages"] for cid in claim["cited"])
        if data["claims"]:
            assert response_schema["required"] == list(data["claims"])
            return dict.fromkeys(data["claims"], verdict(True))
        return {"supported": [], "gap_found": False}

    judge.side_effect = support


def test_every_claim_and_full_evidence_reach_both_checks(case):
    large_case(case)
    result = review(case)
    assert result["status"] == "supported"
    assert [b["claim_ids"] for b in result["review_batches"]] == [[1], [2], [3]]
    assert [b["claim_ids"] for b in result["metric_batches"]] == [[1], [2], [3]]
    for i, call in enumerate(case[3].faithfulness.score.call_args_list):
        assert call.kwargs["retrieved_contexts"] == [case[0]["pages"][i]["raw_text"]]


def test_cross_batch_disagreement_overrides_perfect_scores(case):
    large_case(case, conflict=True)
    result = review(case)
    assert result["status"] == "unsupported"
    assert result["flagged_claims"] == [1, 3]


def test_middle_rejection_cannot_be_averaged_away(case):
    large_case(case)
    case[2].side_effect = [{"1": verdict(value)} for value in (True, False, True)]
    result = review(case)
    assert result["status"] == "unsupported" and result["flagged_claims"] == [2]
    assert len(result["review_batches"]) == 3


@pytest.mark.parametrize("bad", [None, {"supported": [1, "1"], "gap_found": False},
                                 {"supported": [2], "gap_found": False}, {"supported": [1]}])
def test_bad_second_batch_is_technical(case, bad):
    large_case(case)
    case[2].side_effect = [{"1": verdict(True)}, bad]
    result = review(case)
    assert result["status"] == "error" and result["review_status"] == "error"
    assert result["metrics"]["faithfulness"]["score"] is None


def test_lowest_batch_score_wins(case):
    large_case(case)
    from types import SimpleNamespace
    case[3].faithfulness.score.side_effect = [SimpleNamespace(value=v) for v in (1, 0.5, 1)]
    case[3].relevancy.score.side_effect = [SimpleNamespace(value=v) for v in (0.9, 0.8, 0)]
    result = review(case)
    assert result["status"] == "needs_review"
    assert result["metrics"]["faithfulness"]["score"] == 0.5
    assert result["metrics"]["answer_relevancy"]["score"] == 0


def test_last_uncited_passage_can_block_partial(case):
    large_case(case)
    case[1].update(status="partial_answer", missing_information=["Net profit?"],
                   claims=case[1]["claims"][:1])
    support = case[2].side_effect

    def judge(content, **kwargs):
        reply = support(content, **kwargs)
        if "3" in json.loads(content)["passages"]:
            reply["gap_found"] = True
        return reply

    case[2].side_effect = judge
    result = review(case)
    assert result["gap_batches"] >= 2 and result["evidence_for_missing"]
    assert result["status"] == "needs_review"


def test_metric_overflow_splits_whole_claims_only(case):
    case[1]["claims"] *= 2
    case[2].return_value = {"1": verdict(True), "2": verdict(True)}
    from types import SimpleNamespace
    case[3].faithfulness.score.side_effect = [OverflowError(), SimpleNamespace(value=1),
                                              SimpleNamespace(value=1)]
    result = review(case)
    assert result["status"] == "supported"
    assert [b["claim_ids"] for b in result["metric_batches"]] == [[1, 2], [1], [2]]


def test_overflow_does_not_hide_low_completed_metric(case):
    from types import SimpleNamespace
    case[1]["claims"] *= 2
    case[2].return_value = {"1": verdict(True), "2": verdict(True)}
    case[3].faithfulness.score.side_effect = [OverflowError(), SimpleNamespace(value=1),
                                              SimpleNamespace(value=1)]
    case[3].relevancy.score.side_effect = [SimpleNamespace(value=v) for v in (0, 1, 1)]
    result = review(case)
    assert result["status"] == "needs_review"
    assert result["metrics"]["answer_relevancy"]["score"] == 0


def test_linked_sources_travel_together_or_fail_explicitly():
    from src.agents.review_batches import batches
    passages = {1: "Amounts in CAD thousands.", 2: "2023 | 2024\nLoss | (20) | (25)",
                3: "Parentheses indicate losses. Restated figures."}
    claims = {1: {"text": "Loss", "cited": [2, 1, 3]}}
    batch, = batches("review", "Loss?", claims, passages, [])
    assert batch["passages"] == passages
    passages[3] += "é" * 1700
    with pytest.raises(OverflowError):
        list(batches("review", "Loss?", claims, passages, []))


def test_different_period_and_basis_are_not_conflicts():
    from src.agents.review_batches import conflicts
    assert conflicts({1: {"text": "Revenue in 2024 was EUR 3 million."},
                      2: {"text": "Revenue in 2025 was EUR 5 million."},
                      3: {"text": "Forecast revenue in 2025 was EUR 6 million."}}) == []


def test_small_claim_groups_keep_original_ids_and_complete_citations():
    from src.agents.review_batches import batches
    passages = {1: "Amounts in EUR.", 2: "Figures are projected."}
    claims = {i: {"text": f"Item {i}" + "x" * 470, "cited": [1, 2]} for i in range(1, 8)}
    groups = list(batches("review", "summary", claims, passages, []))
    assert [list(g["claims"]) for g in groups] == [[1, 2, 3], [4, 5, 6], [7]]
    assert all(g["passages"] == passages for g in groups)


def test_local_verdict_ids_map_to_original_claims(case):
    from src.agents.reviewer_agent import _judge
    case[2].return_value = {"1": verdict(False), "2": verdict(True)}
    payload = {"task": "Review", "missing": [], "passages": {3: "A. B."},
               "claims": {7: {"text": "A.", "cited": [3]}, 8: {"text": "B.", "cited": [3]}}}
    assert _judge(payload) == ([7], False)
    sent = json.loads(case[2].call_args.args[0])
    assert list(sent["claims"]) == ["1", "2"]
    assert sent["claims"]["2"]["cited"] == ["P3"]
    assert sent["passages"] == {"P3": "A. B."}
    case[2].return_value["supported"] = ["P3"]
    with pytest.raises(ValueError):
        _judge(payload)


@pytest.mark.parametrize("reply", [{}, {"1": 1}, {"1": verdict("true")}, {"1": {"reason": "", "supported": True}}, {"1": verdict(True), "2": verdict(False)}])
def test_incomplete_or_conflicting_verdict_is_technical_error(case, reply):
    case[2].return_value = reply
    result = review(case)
    assert result["status"] == "error"
