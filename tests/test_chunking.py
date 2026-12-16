"""Chunking tests use only source text and independent synthetic fixtures."""

from copy import deepcopy
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.chunking import ChunkingError, chunk_document
from src.data_ingestion import ingest_pdf
from src.data_processing import process_document

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def make_document(*texts):
    return process_document({
        "document_name": "new.pdf", "parser": "pypdf", "page_count": len(texts),
        "pages": [{"page_number": n, "raw_text": t} for n, t in enumerate(texts, 1)],
    })


def check_sources(doc, chunks):
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    for page in doc["pages"]:
        raw = page["raw_text"]
        cursor = 0
        for c in chunks:
            if c["page_number"] != page["page_number"]:
                continue
            start, end = c["start_offset"], c["end_offset"]
            assert cursor <= start < end <= len(raw)
            assert not raw[cursor:start].strip()
            assert c["raw_text"] == raw[start:end]
            assert c["document_name"] == doc["document_name"]
            cursor = end
        assert not raw[cursor:].strip()


@pytest.mark.parametrize("filename", [
    "annual_report.pdf", "business_plan.pdf", "due_diligence_report.pdf",
    "investment_memo.pdf", "pitch_deck.pdf",
])
def test_samples(filename):
    doc = process_document(ingest_pdf(SAMPLES / filename))
    original = deepcopy(doc)
    chunks = chunk_document(doc, target_chars=55)
    check_sources(doc, chunks)
    assert doc == original
    for page in doc["pages"]:
        for index, table in enumerate(page["tables"]):
            parts = [c for c in chunks if c["page_number"] == page["page_number"]
                     and c.get("table_index") == index]
            assert [row for part in parts for row in part["rows"]] == table[1:]
            assert all(part["header"] == table[0] for part in parts)
    check_sources(doc, chunk_document(doc))


def test_new_pdf(tmp_path):
    # Generate a new, unrelated text PDF without using any demonstration document.
    writer = PdfWriter()
    page = writer.add_blank_page(600, 800)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 40 700 Td (Harbour Ltd. Margin -6.75% in 2031.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    path = tmp_path / "unseen.pdf"
    writer.write(path)
    doc = process_document(ingest_pdf(path))
    chunks = chunk_document(doc, target_chars=20)
    check_sources(doc, chunks)
    assert any("Margin -6.75% in 2031." in c["raw_text"] for c in chunks)


def test_financial_sentence_and_blank_page():
    doc = make_document("First.\r\nEUR -1,200.75\nmillion on 2030-01-01.\n\n* Forecast.", "", "Next.")
    doc["pages"][0]["section_headings"] = ["Outlook"]
    chunks = chunk_document(doc, target_chars=14)
    check_sources(doc, chunks)
    amount = next(c for c in chunks if "EUR" in c["text"])
    assert "EUR -1,200.75\nmillion on 2030-01-01." in amount["raw_text"]
    assert "EUR -1,200.75 million on 2030-01-01." in " ".join(amount["text"].split())
    assert amount["oversized"] and amount["section_headings"] == ["Outlook"]
    assert chunks[-1]["page_number"] == 3


def test_split_table_preserves_header_and_missing_values():
    table = [["USD thousands", "2030", "2031"], ["Cost", "-7.25", None],
             ["Margin", "12%", "19%"], ["Tax", "N/A", "(5)"]]
    doc = make_document("Results\nUSD thousands 2030 2031\nCost -7.25\nMargin 12% 19%\nTax N/A (5)\n* Preliminary.")
    page = doc["pages"][0]
    page["tables"] = [table]
    chunks = chunk_document(doc, target_chars=24)
    check_sources(doc, chunks)
    parts = [c for c in chunks if c["kind"] == "table"]
    assert [c["first_row"] for c in parts] == [1, 2, 3]
    assert [c["rows"][0] for c in parts] == table[1:]
    for c in parts:
        assert c["header"] == table[0]
        note, = c["footnotes"]
        assert page["raw_text"][note["start_offset"]:note["end_offset"]] == "* Preliminary."
        assert page["raw_text"][c["header_start"]:c["header_end"]] == "USD thousands 2030 2031"
        assert c["text"].startswith("USD thousands 2030 2031")
    assert "USD" not in parts[-1]["raw_text"]
    assert "* Preliminary." in chunks[-1]["text"]


def test_unaligned_table_retains_whole_page():
    doc = make_document("A misordered grid.\n3 2 1")
    doc["pages"][0]["tables"] = [[["A", "B"], ["1", "2"]]]
    chunk, = chunk_document(doc, target_chars=5)
    assert chunk["warning"] and chunk["tables"] == doc["pages"][0]["tables"]
    assert chunk["raw_text"] == doc["pages"][0]["raw_text"]


def test_session_and_document_isolation():
    doc = make_document("First upload.")
    first, = chunk_document(doc, session_id="a")
    assert [first] == chunk_document(doc, session_id="a")
    second, = chunk_document(doc, session_id="b")
    other, = chunk_document(make_document("Other upload."), session_id="a")
    assert first["document_id"] == second["document_id"] != other["document_id"]
    assert len({c["chunk_id"] for c in (first, second, other)}) == 3
    assert chunk_document(doc)[0]["session_id"] != chunk_document(doc)[0]["session_id"]


@pytest.mark.parametrize("field,value", [("page_number", 3), ("raw_text", None), ("raw_text", "")])
def test_invalid_page(field, value):
    doc = make_document("example")
    doc["pages"][0][field] = value
    with pytest.raises(ChunkingError):
        chunk_document(doc)
