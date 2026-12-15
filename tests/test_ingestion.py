"""Exercise both local parsers independently against the synthetic fixtures."""

from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from src import data_ingestion as ingestion

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
CASES = [
    ("annual_report.pdf", 5, 2, "SEK 3.4 million"),
    ("business_plan.pdf", 5, 4, "SEK 19 million in 2027"),
    ("due_diligence_report.pdf", 4, 2, "22%"),
    ("investment_memo.pdf", 4, 3, "SEK 40 million"),
    ("pitch_deck.pdf", 8, 7, "SEK 8 million"),
]


def fail_conversion(path):
    raise RuntimeError("Simulated conversion failure")


@pytest.mark.parametrize("filename,count,source,quote", CASES)
@pytest.mark.parametrize("parser", ["docling", "pypdf"])
def test_samples(monkeypatch, filename, count, source, quote, parser):
    if parser == "pypdf":
        monkeypatch.setattr(ingestion, "_docling_pages", fail_conversion)
    else:
        pytest.importorskip("docling")

    path = SAMPLES / filename
    result = ingestion.ingest_pdf(path)
    assert result["parser"] == parser
    assert result["document_name"] == filename
    assert result["page_count"] == count
    pages = result["pages"]
    assert [p["page_number"] for p in pages] == list(range(1, count + 1))
    assert all(p["raw_text"].strip() for p in pages)
    assert quote in " ".join(pages[source - 1]["raw_text"].split())

    if parser == "pypdf":
        assert "Docling failed" in result["warnings"][0]
        assert [p["raw_text"] for p in pages] == [
            p.extract_text() for p in PdfReader(path).pages
        ]
    else:
        assert all(p["blocks"][0]["bbox"] for p in pages)
        if filename == "annual_report.pdf":
            assert pages[1]["tables"] == [[
                ["SEK million", "2024", "2025"],
                ["Revenue", "10.6", "12.5"],
                ["Operating expenses", "8.2", "9.1"],
                ["Operating profit", "2.4", "3.4"],
            ]]
            assert any("inferred" in warning for warning in result["warnings"])


@pytest.mark.parametrize("content,message", [
    (b"", "empty"),
    (b"plain text", "Invalid PDF"),
    (b"%PDF-1.7\ntruncated", "corrupted"),
])
def test_bad_files(tmp_path, content, message):
    path = tmp_path / "bad.pdf"
    path.write_bytes(content)
    with pytest.raises(ingestion.IngestionError, match=message):
        ingestion.ingest_pdf(path)


def test_missing_file(tmp_path):
    with pytest.raises(ingestion.IngestionError, match="Cannot open"):
        ingestion.ingest_pdf(tmp_path / "missing.pdf")


@pytest.mark.parametrize("blank,message", [(False, "no pages"), (True, "no readable text")])
def test_empty_documents(tmp_path, blank, message):
    writer = PdfWriter()
    if blank:
        writer.add_blank_page(100, 100)
    path = tmp_path / "empty.pdf"
    writer.write(path)
    with pytest.raises(ingestion.IngestionError, match="(?i)" + message):
        ingestion.ingest_pdf(path)


def test_blank_page_keeps_source_numbers(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.add_page(PdfReader(SAMPLES / "annual_report.pdf").pages[1])
    path = tmp_path / "mixed.pdf"
    writer.write(path)
    result = ingestion.ingest_pdf(path)
    assert result["pages"][0]["raw_text"] == ""
    assert result["pages"][1]["page_number"] == 2
    assert "Income statement" in result["pages"][1]["raw_text"]
    assert any("Page 1" in warning for warning in result["warnings"])
