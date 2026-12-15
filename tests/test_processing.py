"""Regression checks for evidence preservation and document quality."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from src.data_ingestion import ingest_pdf
from src.data_processing import ProcessingError, clean_text, process_document

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def document_with(*texts):
    return {
        "document_name": "example.pdf",
        "parser": "pypdf",
        "page_count": len(texts),
        "pages": [{"page_number": n, "raw_text": t} for n, t in enumerate(texts, 1)],
        "warnings": ["Fallback parser used."],
    }


@pytest.mark.parametrize("filename,count,source,quote", [
    ("annual_report.pdf", 5, 2, "SEK 3.4 million"),
    ("business_plan.pdf", 5, 4, "SEK 19 million in 2027"),
    ("due_diligence_report.pdf", 4, 2, "22%"),
    ("investment_memo.pdf", 4, 3, "SEK 40 million"),
    ("pitch_deck.pdf", 8, 7, "SEK 8 million"),
])
@pytest.mark.parametrize("fallback", [False, True])
def test_sample_evidence(filename, count, source, quote, fallback):
    if fallback:
        with patch("src.data_ingestion._docling_pages", side_effect=ImportError):
            original = ingest_pdf(SAMPLES / filename)
        assert original["parser"] == "pypdf"
    else:
        original = ingest_pdf(SAMPLES / filename)
    snapshot = deepcopy(original)
    result = process_document(original)
    assert original == snapshot
    assert result["document_type"] == "unknown"
    assert result["document_name"] == filename
    assert result["parser"] == original["parser"]
    assert result["warnings"] == original["warnings"]
    assert result["page_count"] == len(result["pages"]) == count
    for before, after in zip(original["pages"], result["pages"]):
        assert set(after) == {
            "page_number", "raw_text", "cleaned_text", "blocks", "tables", "section_headings"
        }
        for key in before:
            assert after[key] == before[key]
        assert after["cleaned_text"].split() == before["raw_text"].split()
    evidence = result["pages"][source - 1]["cleaned_text"]
    assert quote in " ".join(evidence.split())



def test_normalization_and_paragraphs():
    text = "  A\t B\r\n\r\n \r\n\rC\x00D\x7f E\u2028F\n"
    assert clean_text(text) == "A B\n\nC D E\nF"
    assert clean_text(clean_text(text)) == clean_text(text)


def test_financial_notation_and_disclosures():
    text = "SEK\xa0-1,234.50 million\t\u221212.5%  (\u20ac3.2m)  $0.00  2025-12-31  50 kWh"
    expected = "SEK -1,234.50 million \u221212.5% (\u20ac3.2m) $0.00 2025-12-31 50 kWh"
    assert clean_text(text + "\r* Forecast only.") == expected + "\n* Forecast only."


def test_missing_values_and_source_structure():
    doc = document_with("Revenue: N/A\nProfit: \u2014")
    doc["document_type"] = "annual_report"
    page = doc["pages"][0]
    page["tables"] = [[["Revenue", None, ""], ["Profit", "N/A", "(42)"]]]
    page["section_headings"] = ["Results"]
    result = process_document(doc)
    output = result["pages"][0]
    assert result["document_type"] == "annual_report"
    assert output["cleaned_text"] == page["raw_text"]
    assert output["section_headings"] == ["Results"]
    assert output["tables"] == page["tables"]
    output["tables"][0][0][1] = "changed"
    assert page["tables"][0][0][1] is None


def test_blank_page_and_control_warning():
    doc = document_with(" \x00 ", "12\x0134")
    result = process_document(doc)
    assert result["pages"][0]["cleaned_text"] == ""
    assert result["pages"][1]["cleaned_text"] == "12 34"
    assert result["warnings"][0] == "Fallback parser used."
    assert any("Page 1 has no" in w for w in result["warnings"])
    assert any("Page 2 contained" in w for w in result["warnings"])


def test_context_warning_never_truncates():
    doc = document_with("123", "456")
    result = process_document(doc, max_context_chars=5)
    assert result["cleaned_character_count"] == 6
    assert "context budget" in result["warnings"][-1]
    assert result["pages"][1]["cleaned_text"] == "456"
    assert process_document(doc, max_context_chars=6)["warnings"] == doc["warnings"]


@pytest.mark.parametrize("texts", [(), ("\r\n", "\x00"), (None,)])
def test_unreadable_input(texts):
    with pytest.raises(ProcessingError):
        process_document(document_with(*texts))


@pytest.mark.parametrize("number", [0, 1, 3, "2", None])
def test_invalid_page_reference(number):
    doc = document_with("first", "second")
    doc["pages"][1]["page_number"] = number
    with pytest.raises(ProcessingError, match="page 2"):
        process_document(doc)


def test_page_count_mismatch():
    doc = document_with("text")
    doc["page_count"] = 2
    with pytest.raises(ProcessingError, match="Page count"):
        process_document(doc)
