"""Pipeline tests use real processing, retrieval, validation and review with local model doubles."""

from unittest.mock import Mock, patch

import pytest

from src import data_storage, llm_service, pipeline
from src.agents import analyst_agent
from src.data_storage import StorageError


def extracted(*pages):
    return {"document_name": "same.pdf", "parser": "test", "page_count": len(pages),
            "pages": [{"page_number": i, "raw_text": text} for i, text in enumerate(pages, 1)]}


def verdict(supported):
    return {"reason": "Evidence checked", "supported": supported}


@pytest.fixture
def app(monkeypatch):
    def generate(prompt, *, system_prompt, response_schema=None):
        if "Classify" in system_prompt:
            return {"document_type": "annual_report", "explanation": "Reported cash."}
        if "Review an investment" in system_prompt:
            return {"1": verdict(True)}
        return {"passage_ids": [1], "missing_information": []}

    monkeypatch.setattr(pipeline, "ingest_pdf", Mock(return_value=extracted(
        "Cash was EUR 42 million.", "Operating expenses fell.")))
    monkeypatch.setattr(llm_service, "generate_json", Mock(side_effect=generate))
    monkeypatch.setattr(llm_service, "embed_texts", Mock(side_effect=lambda texts, **kw:
                        [[1.0] + [0.0]*767 for _ in texts]))
    monkeypatch.setattr("src.agents.reviewer_agent.ragas_evaluator.evaluate_metrics",
                        Mock(return_value={"faithfulness": {"status": "ok", "score": 1.0},
                                           "answer_relevancy": {"status": "ok", "score": 0.8}}))
    return pipeline.DocumentPipeline()


def ask(app, token):
    return app.analyze(session_id=token, mode="question", question="Cash?")


def withheld(result, decision):
    assert result["verification_status"] == decision
    assert result["answer"] is None and not result["claims"] and not result["verified"]


def test_repeated_requests_preserve_indexes_and_opt_in_export(app, tmp_path, monkeypatch):
    monkeypatch.setattr(data_storage, "OUTPUT_DIR", tmp_path)
    info = app.prepare("doc")
    token = info["session_id"]
    assert info["classification"]["source"] == "automatic"
    info["classification"]["document_type"] = "changed"
    for _ in range(2):
        result = ask(app, token)
        assert result["metadata"]["classification"]["document_type"] == "annual_report"
        assert result["verified"] and result["answer"] == "Cash was EUR 42 million."
        assert result["claims"][0]["sources"][0]["page_number"] == 1
        assert result["validation"]["sources_checked"] == 1
        assert result["processing_seconds"] >= 0
    pipeline.ingest_pdf.assert_called_once()
    assert llm_service.embed_texts.call_count == 3  # Document batch once and two queries.
    assert llm_service.generate_json.call_count == 5  # Classify once, two single-pass reviews.
    assert not list(tmp_path.iterdir())
    assert app.export("json", session_id=token).is_file()
    assert app.export("markdown", session_id=token).is_file()


@pytest.mark.parametrize("mode", ["summary", "key_information"])
def test_overviews(app, mode):
    token = app.prepare("doc", override="business_plan")["session_id"]
    result = app.analyze(session_id=token, mode=mode)
    assert result["status"] == "answered" and result["verified"]
    assert result["metadata"]["classification"]["source"] == "manual"
    if mode == "summary":
        llm_service.embed_texts.assert_not_called()


def test_invalid_citation_stops_before_review(app):
    token = app.prepare("doc")["session_id"]
    original = pipeline.analyze_document

    def corrupt(*args, **kwargs):
        answer = original(*args, **kwargs)
        answer["claims"][0]["sources"][0]["page_number"] = 99
        return answer

    with (patch.object(pipeline, "analyze_document", side_effect=corrupt) as analyst,
          patch.object(pipeline, "evaluate_answer") as reviewer):
        result = ask(app, token)
        withheld(result, "validation_failed")
        assert "page_number" in result["validation"]["errors"][0]
        analyst.assert_called_once()
        reviewer.assert_not_called()


def test_unsupported_even_with_perfect_faithfulness(app):
    token = app.prepare("doc")["session_id"]
    llm_service.generate_json.side_effect = [
        {"passage_ids": [1], "missing_information": []}, {"1": verdict(False)}]
    result = ask(app, token)
    withheld(result, "unsupported")
    assert result["validation"]["valid"] and result["evaluation"]["flagged_claims"] == [1]


def test_partial_answer(app):
    token = app.prepare("doc")["session_id"]
    llm_service.generate_json.side_effect = [
        {"passage_ids": [1], "missing_information": ["valuation"]},
        {"1": verdict(True)}, {"supported": [], "gap_found": False}]
    result = app.analyze(session_id=token, mode="question", question="Cash and valuation?")
    assert result["status"] == "partial_answer" and result["missing_information"] == ["valuation"]
    assert result["verification_status"] == "verified_partial" and result["claims"]


@pytest.mark.parametrize("count,decision", [(2, "abstained"), (5, "limited_evidence")])
def test_abstention_is_limited_to_evidence(app, count, decision):
    pipeline.ingest_pdf.return_value = extracted(*(f"Section {i}." for i in range(count)))
    token = app.prepare("doc")["session_id"]
    llm_service.generate_json.side_effect = [
        {"passage_ids": [], "missing_information": ["Cash?"]}, {"supported": [], "gap_found": False}]
    with patch("src.agents.reviewer_agent.ragas_evaluator.evaluate_metrics",
               return_value={"faithfulness": {"status": "not_applicable", "score": None},
                             "answer_relevancy": {"status": "not_applicable", "score": None}}):
        result = ask(app, token)
    withheld(result, decision)
    assert result["status"] == "insufficient_information" and result["warnings"]


def test_retrieval_error_then_recovery(app):
    token = app.prepare("doc")["session_id"]
    with patch.object(llm_service, "embed_texts", side_effect=llm_service.LLMError("offline")):
        withheld(ask(app, token), "retrieval_failed")
    assert ask(app, token)["verified"]


def test_inference_error(app):
    token = app.prepare("doc")["session_id"]
    llm_service.generate_json.side_effect = llm_service.LLMError("timeout")
    withheld(ask(app, token), "inference_failed")


def test_review_failure(app):
    token = app.prepare("doc")["session_id"]
    llm_service.generate_json.side_effect = [
        {"passage_ids": [1], "missing_information": []}, llm_service.LLMError("offline")]
    withheld(ask(app, token), "evaluation_failed")


@pytest.mark.parametrize("score,decision", [(None, "evaluation_failed"), (float("nan"), "evaluation_failed"),
                                             (0.5, "needs_review"), (True, "evaluation_failed")])
def test_metric_failure_or_disagreement(app, score, decision):
    token = app.prepare("doc")["session_id"]
    with patch("src.agents.reviewer_agent.ragas_evaluator.evaluate_metrics", return_value={
        "faithfulness": {"status": "error" if score is None else "ok", "score": score},
        "answer_relevancy": {"status": "ok", "score": 0.9},
    }):
        withheld(ask(app, token), decision)


def test_replace_clear_and_cross_session(app):
    first = app.prepare("doc")["session_id"]
    assert ask(app, first)["verified"]
    other = pipeline.DocumentPipeline()
    second = other.prepare("doc")["session_id"]
    withheld(ask(app, second), "session_failed")
    pipeline.ingest_pdf.return_value = extracted("Cash was USD 18 million.")
    new = app.prepare("different")["session_id"]
    withheld(ask(app, first), "session_failed")
    assert ask(app, new)["answer"] == "Cash was USD 18 million."
    assert ask(other, second)["answer"] == "Cash was EUR 42 million."
    app.clear()
    withheld(ask(app, new), "session_failed")
    with pytest.raises(StorageError):
        app.export("json", session_id=new)


def test_failed_replacement_invalidates_previous_document(app):
    first = app.prepare("doc")["session_id"]
    pipeline.ingest_pdf.side_effect = ValueError("private content")
    failure = app.prepare("bad")
    assert failure["stage"] == "ingestion" and "private content" not in str(failure)
    withheld(ask(app, first), "session_failed")


def test_long_classification_preview_covers_last_section(app):
    pipeline.ingest_pdf.return_value = extracted(*(f"Section {i} " + "x"*600 + f" End {i}" for i in range(7)))
    info = app.prepare("doc")
    preview = llm_service.generate_json.call_args.args[0]
    assert len(preview.encode()) <= pipeline.MAX_INPUT_BYTES and "Section 0" in preview and "End 6" in preview
    assert "sampled" in str(info["warnings"]) and info["page_count"] == 7


def test_classifier_failure_is_visible(app):
    llm_service.generate_json.side_effect = llm_service.LLMError("offline")
    info = app.prepare("doc")
    assert info["classification"]["source"] == "error" and "offline" in str(info["warnings"])


def test_wrong_prepared_scope_rejected():
    doc = extracted("Evidence.")
    prepared = analyst_agent.PreparedEvidence(doc, "one")
    with pytest.raises(analyst_agent.RetrievalError):
        analyst_agent.analyze_document(doc, session_id="other", prepared=prepared)


def test_missing_metric_is_not_released(app):
    token = app.prepare("doc")["session_id"]
    with patch("src.agents.reviewer_agent.ragas_evaluator.evaluate_metrics", return_value={
        "faithfulness": {"status": "ok", "score": 1.0},
        "answer_relevancy": {"status": "unavailable", "score": None},
    }):
        result = ask(app, token)
    withheld(result, "evaluation_failed")
    assert result["validation"]["valid"] and result["evaluation"]["feedback"]


def test_reviewer_reports_missed_evidence(app):
    token = app.prepare("doc")["session_id"]
    llm_service.generate_json.side_effect = [
        {"passage_ids": [], "missing_information": ["Cash?"]},
        {"supported": [], "gap_found": True}]
    withheld(ask(app, token), "needs_review")


def test_questions_reuse_original_chunks_but_validator_rebuilds(app):
    with (patch.object(analyst_agent, "chunk_document", wraps=analyst_agent.chunk_document) as build,
          patch.object(analyst_agent, "BM25Index", wraps=analyst_agent.BM25Index) as lexical,
          patch.object(pipeline, "validate_response", wraps=pipeline.validate_response) as validate):
        token = app.prepare("doc")["session_id"]
        assert ask(app, token)["verified"] and ask(app, token)["verified"]
        build.assert_called_once()
        lexical.assert_called_once()
        assert validate.call_count == 2


def test_missing_or_unreadable_document(app):
    pipeline.ingest_pdf.return_value = extracted("")
    failure = app.prepare("doc")
    assert failure["status"] == "error" and failure["stage"] == "processing"
    llm_service.generate_json.assert_not_called()


def test_question_trace_is_opt_in_and_does_not_release_rejected_content(app):
    token = app.prepare("doc")["session_id"]
    assert "diagnostics" not in ask(app, token)
    llm_service.generate_json.side_effect = [
        {"passage_ids": [99], "missing_information": []},
        {"passage_ids": [1, 2], "missing_information": []},
        {"1": verdict(True), "2": verdict(False)},
    ]
    result = app.analyze(session_id=token, mode="question", question="Cash?", diagnostics=True)
    withheld(result, "unsupported")
    trace = result["diagnostics"]
    assert trace["review_reasons"] == {1: "Evidence checked", 2: "Evidence checked"}
    search, = trace["searches"]
    assert [a["selection_status"] for a in search["attempts"]] == ["invalid passage IDs", "selected"]
    assert search["attempts"][1]["passage_ids"] == [1, 2]
    assert trace["unverified_candidates"][2]["sources"][0] == search["passages"][2]
    assert search["hits"][1]["chunk_id"] == search["passages"][2]["chunk_id"]
    assert result["validation"]["sources_checked"] == 2
    assert result["evaluation"]["flagged_claims"] == [2]
    assert "diagnostics" not in app.analyze(session_id="wrong", mode="question",
                                             question="Cash?", diagnostics=True)


def test_trace_records_conflict_without_altering_retry(app):
    token = app.prepare("doc")["session_id"]
    llm_service.generate_json.side_effect = [
        {"passage_ids": [1], "missing_information": ["Cash?"]},
        {"passage_ids": [1], "missing_information": []},
        {"1": verdict(True)},
    ]
    result = app.analyze(session_id=token, mode="question", question="Cash?", diagnostics=True)
    assert result["verified"]
    attempts = result["diagnostics"]["searches"][0]["attempts"]
    assert attempts[0]["selection_status"].startswith("conflicting")
    assert attempts[1]["attempt"] == "selection retry"
    assert result["diagnostics"]["candidate_status"] == "answered"


@pytest.mark.parametrize("mode,search_count", [("summary", 0), ("key_information", 3)])
def test_overview_trace_does_not_change_withholding(app, mode, search_count):
    token = app.prepare("doc")["session_id"]
    llm_service.generate_json.side_effect = [
        {"passage_ids": [2, 1]}, {"1": verdict(True), "2": verdict(False)},
    ] * 2
    plain = app.analyze(session_id=token, mode=mode)
    traced = app.analyze(session_id=token, mode=mode, diagnostics=True)
    withheld(plain, "unsupported")
    withheld(traced, "unsupported")
    assert plain["evaluation"] == traced["evaluation"]
    assert "diagnostics" not in plain
    trace = traced["diagnostics"]
    assert len(trace["searches"]) == search_count
    batch, = trace["selection_batches"]
    assert batch["attempts"][0]["selection_status"] == "selected"
    assert batch["passage_to_claim"] == {2: 1, 1: 2}
    assert traced["evaluation"]["flagged_claims"] == [2]
    assert trace["unverified_candidates"][2]["sources"] == [batch["passages"][1]]
    assert trace["faithfulness_checks"][0]["claim_ids"] == [1, 2]
    assert llm_service.generate_json.call_count == 5  # Classify once, then select and review twice.


def test_overview_trace_preserves_batch_local_ids(app):
    pipeline.ingest_pdf.return_value = extracted(*(f"Page {i} has evidence." for i in range(10)))
    token = app.prepare("doc")["session_id"]
    llm_service.generate_json.side_effect = [
        {"passage_ids": [99]}, {"passage_ids": [1]}, {"passage_ids": [1]},
        {"1": verdict(True), "2": verdict(True)}]
    result = app.analyze(session_id=token, diagnostics=True)
    first, second = result["diagnostics"]["selection_batches"]
    assert first["attempts"][0]["selection_status"] == "invalid passage IDs"
    assert first["passage_to_claim"] == {1: 1} and second["passage_to_claim"] == {1: 2}
    assert first["passages"][1]["page_number"] != second["passages"][1]["page_number"]
