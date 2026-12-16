"""Reference-free scoring tests. No network or provider credentials."""
from unittest.mock import Mock, patch

import pytest

from src import ragas_evaluator as ragas


def test_no_claims_or_missing_context_never_scored():
    with patch.object(ragas, "_metrics") as factory:
        assert ragas.evaluate_metrics("q", "", ["x"])["faithfulness"]["status"] == "not_applicable"
        assert ragas.evaluate_metrics("q", "a", [])["faithfulness"]["status"] == "error"
        factory.assert_not_called()


def test_optional_dependency_unavailable():
    with patch.object(ragas, "_metrics", side_effect=ImportError):
        results = ragas.evaluate_metrics("q", "a", ["x"])
    assert all(r["status"] == "unavailable" and r["score"] is None for r in results.values())


@pytest.mark.parametrize("bad", [float("nan"), -1, 2, ValueError("private text")])
def test_failure_is_isolated_and_redacted(bad):
    metrics = {name: Mock() for name in ragas.METRICS}
    if isinstance(bad, Exception):
        metrics["faithfulness"].score.side_effect = bad
    else:
        metrics["faithfulness"].score.return_value.value = bad
    metrics["answer_relevancy"].score.return_value.value = 0.0
    with patch.object(ragas, "_metrics", return_value=metrics):
        results = ragas.evaluate_metrics("q", "a", ["x"])
    assert results["faithfulness"]["score"] is None
    assert "private text" not in str(results)
    assert results["answer_relevancy"] == {"status": "ok", "score": 0.0}


@pytest.mark.parametrize("verdict", [0, 1, 2])
def test_real_metric_classes_use_only_local_adapters(verdict):
    import importlib.util
    if not importlib.util.find_spec("ragas"):
        pytest.skip("Optional Ragas dependencies absent")
    replies = [
        {"statements": ["Sales fell."]},
        {"statements": [{"statement": '"Sales fell."', "reason": "Evidence", "verdict": verdict}]},
        {"question": "Did sales fall?", "noncommittal": 0},
    ]
    with (patch.object(ragas.llm_service, "generate_json", side_effect=replies),
          patch.object(ragas.llm_service, "embed_texts", return_value=[[1.0] + [0.0]*767]) as embed):
        results = ragas.evaluate_metrics("Did sales fall?", "Sales fell.", ["Sales fell."])
    assert results["faithfulness"]["score"] == (verdict if verdict < 2 else None)
    assert results["answer_relevancy"]["score"] == 1
    assert embed.call_count == 2
    from ragas._analytics import do_not_track
    assert do_not_track()


def test_rewritten_verdict_is_not_a_score():
    import importlib.util
    if not importlib.util.find_spec("ragas"):
        pytest.skip("Optional Ragas dependencies absent")
    replies = [
        {"statements": ["Profit was 12."]},
        {"statements": [{"statement": "Profit was 21.", "reason": "Evidence", "verdict": 1}]},
        {"question": "", "noncommittal": 0},
    ]
    with patch.object(ragas.llm_service, "generate_json", side_effect=replies):
        result = ragas.evaluate_metrics("Profit?", "Profit was 12.", ["Profit was 21."])
    assert all(m["status"] == "error" and m["score"] is None for m in result.values())

