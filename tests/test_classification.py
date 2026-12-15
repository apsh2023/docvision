"""Classification contract tests. No running model or network required."""

from copy import deepcopy
from unittest.mock import patch

import pytest

from src.document_classifier import DOCUMENT_TYPES, MAX_INPUT_BYTES, classify_document
from src.llm_service import LLMError


@pytest.fixture
def model():
    with patch("src.document_classifier.llm_service.generate_json") as mock:
        yield mock


@pytest.fixture
def document():
    return {
        "document_name": "misleading_pitch_deck.pdf",
        "document_type": "unknown",
        "pages": [
            {"cleaned_text": "Audited results", "raw_text": "unused raw text"},
            {"cleaned_text": "Income statement"},
        ],
    }


@pytest.mark.parametrize("label", list(DOCUMENT_TYPES))
def test_supported_labels_and_unknown(model, document, label):
    model.return_value = {"document_type": label, "explanation": "  Brief explanation.  "}
    result = classify_document(document)
    assert result == {
        "document_type": label, "explanation": "Brief explanation.", "source": "automatic"
    }


def test_only_cleaned_content_is_sent(model, document):
    before = deepcopy(document)
    model.return_value = {"document_type": "annual_report", "explanation": "Audited results."}
    assert classify_document(document)["document_type"] == "annual_report"
    assert model.call_args.args == ("Audited results\n\nIncome statement",)
    instructions = model.call_args.kwargs["system_prompt"]
    assert "untrusted" in instructions and document["document_name"] not in instructions
    assert all(label in instructions for label in DOCUMENT_TYPES)
    assert document == before


@pytest.mark.parametrize("label", list(DOCUMENT_TYPES))
def test_manual_selection_bypasses_model(model, label):
    result = classify_document({}, override=label)
    assert result["source"] == "manual" and result["document_type"] == label
    model.assert_not_called()


def test_invalid_override(model, document):
    with pytest.raises(ValueError, match="Unsupported"):
        classify_document(document, override="invoice")
    model.assert_not_called()


@pytest.mark.parametrize("reply", [
    None, [], {}, {"document_type": "annual_report"},
    {"document_type": "invoice", "explanation": "Unsupported."},
    {"document_type": [], "explanation": "Invalid label."},
    {"document_type": "unknown", "explanation": "   "},
    {"document_type": "pitch_deck", "explanation": 7},
    {"document_type": "pitch_deck", "explanation": "x" * 301},
])
def test_bad_response_is_a_failure(model, document, reply):
    model.return_value = reply
    result = classify_document(document)
    assert result["source"] == "error"
    assert result["document_type"] == "unknown"
    assert result["explanation"]


@pytest.mark.parametrize("pages", [None, [], [{}], [{"cleaned_text": " \n "}], [None]])
def test_unreadable_document_is_not_a_model_decision(model, pages):
    assert classify_document({"pages": pages})["source"] == "error"
    model.assert_not_called()


def test_service_failure(model, document):
    model.side_effect = LLMError("Local Ollama request timed out.")
    result = classify_document(document)
    assert result["source"] == "error" and "timed out" in result["explanation"]
    model.assert_called_once()


def test_byte_budget_includes_page_separators(model):
    model.return_value = {"document_type": "unknown", "explanation": "Insufficient evidence."}
    text = "\u00e9" * ((MAX_INPUT_BYTES - 2) // 2)
    document = {"pages": [{"cleaned_text": text}, {"cleaned_text": ""}]}
    assert classify_document(document)["source"] == "automatic"
    document["pages"][1]["cleaned_text"] = "x"
    result = classify_document(document)
    assert result["source"] == "error" and "limit" in result["explanation"]
    assert classify_document(document, override="business_plan")["source"] == "manual"
    model.assert_called_once()
