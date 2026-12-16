"""Exercise opt-in local exports using disposable directories only."""

import json
import re
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from src import data_storage as storage
from src.data_ingestion import ingest_pdf
from src.data_processing import process_document

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.fixture
def output_dir(monkeypatch):
    with TemporaryDirectory() as folder:
        target = Path(folder).resolve() / "processed"
        monkeypatch.setattr(storage, "OUTPUT_DIR", target)
        yield target


@pytest.fixture
def document():
    return process_document({
        "document_name": "../../private.pdf",
        "parser": "pypdf",
        "page_count": 1,
        "warnings": ["Check layout."],
        "pages": [{
            "page_number": 1,
            "raw_text": "  \u20ac\u221212.5%\r\n~~~\n![image](https://example.invalid)\n",
            "tables": [[["Profit", None, ""]]],
            "section_headings": ["Results"],
        }],
    }, max_context_chars=5)


def read_markdown(path):
    # Reconstruct the document independently to check all fields and page order.
    text = path.read_bytes().decode("utf-8")
    blocks = re.findall(r"^(~+)(?:json|text)\n(.*?)\n\1$", text, re.M | re.S)
    result = json.loads(blocks[0][1])
    result["pages"] = []
    for i in range(1, len(blocks), 3):
        page = json.loads(blocks[i + 2][1])
        page["raw_text"] = blocks[i][1]
        page["cleaned_text"] = blocks[i + 1][1]
        result["pages"].append(page)
    assert re.findall(r"^## Page (\d+)$", text, re.M) == [
        str(page["page_number"]) for page in result["pages"]
    ]
    return result


@pytest.mark.parametrize("filename,count", [
    ("annual_report.pdf", 5),
    ("business_plan.pdf", 5),
    ("due_diligence_report.pdf", 4),
    ("investment_memo.pdf", 4),
    ("pitch_deck.pdf", 8),
])
def test_sample_exports(output_dir, filename, count):
    processed = process_document(ingest_pdf(SAMPLES / filename))
    original = deepcopy(processed)
    assert not output_dir.exists()
    assert processed["page_count"] == count
    json_path = storage.export_document(processed, "json")
    assert list(output_dir.iterdir()) == [json_path]
    md_path = storage.export_document(processed, "markdown")
    assert json_path.suffix == ".json" and md_path.suffix == ".md"
    assert json.loads(json_path.read_text(encoding="utf-8")) == original
    assert read_markdown(md_path) == original
    assert processed == original


@pytest.mark.parametrize("kind", ["json", "markdown"])
def test_safe_names_repeat_exports_and_special_text(output_dir, document, kind):
    first = storage.export_document(document, kind)
    second = storage.export_document(document, kind)
    assert first.parent == second.parent == output_dir
    assert first != second and first.read_bytes() == second.read_bytes()
    if kind == "markdown":
        assert "~~~~text" in first.read_text(encoding="utf-8")
        assert read_markdown(first) == document
    else:
        assert json.loads(first.read_bytes()) == document


def test_invalid_format(output_dir, document):
    with pytest.raises(storage.StorageError, match="json or markdown"):
        storage.export_document(document, "html")
    assert not output_dir.exists()


@pytest.mark.parametrize("field,value", [
    ("page_count", 2), ("pages", []), ("pages", [{}]), ("warnings", {1, 2}),
])
def test_invalid_document(output_dir, document, field, value):
    document[field] = value
    with pytest.raises(storage.StorageError):
        storage.export_document(document, "json")
    assert not output_dir.exists()


def test_invalid_source_page(output_dir, document):
    document["pages"][0]["page_number"] = 0
    with pytest.raises(storage.StorageError, match="page number"):
        storage.export_document(document, "markdown")
    assert not output_dir.exists()


def test_destination_conflict(output_dir, document):
    output_dir.write_text("existing", encoding="utf-8")
    with pytest.raises(storage.StorageError, match="Cannot save"):
        storage.export_document(document, "json")
    assert output_dir.read_text(encoding="utf-8") == "existing"


def test_write_failure_removes_partial_file(output_dir, document, monkeypatch):
    from contextlib import contextmanager

    @contextmanager
    def failing_file(**options):
        with (options["dir"] / "partial.json").open("xb") as file:
            file.write(b"partial")
            yield file
            raise OSError("Simulated flush failure")

    monkeypatch.setattr(storage, "NamedTemporaryFile", failing_file)
    with pytest.raises(storage.StorageError, match="Cannot save"):
        storage.export_document(document, "json")
    assert not list(output_dir.iterdir())
