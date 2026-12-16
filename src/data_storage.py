"""Explicit, local exports of processed documents. Nothing is saved on import."""

import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


class StorageError(Exception):
    """The requested export could not be completed."""


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def _fence(text: str, language: str = "text") -> str:
    """Keep untrusted PDF text literal, including embedded Markdown fences."""
    longest = max((len(run) for run in re.findall(r"~+", text)), default=0)
    fence = "~" * max(3, longest + 1)
    return f"{fence}{language}\n{text}\n{fence}"


def _markdown(document: dict) -> str:
    metadata = {k: v for k, v in document.items() if k != "pages"}
    parts = ["# Document metadata and warnings", _fence(_json(metadata), "json")]
    for page in document["pages"]:
        structure = {k: v for k, v in page.items() if k not in ("raw_text", "cleaned_text")}
        parts.extend([
            f"## Page {page['page_number']}",
            "### Original text", _fence(page["raw_text"]),
            "### Cleaned text", _fence(page["cleaned_text"]),
            "### Tables, headings and source blocks", _fence(_json(structure), "json"),
        ])
    return "\n\n".join(parts) + "\n"


def export_document(document: dict, format: str) -> Path:
    """Save one processed document as 'json' or 'markdown' and return its path."""
    if format not in ("json", "markdown"):
        raise StorageError("Choose either json or markdown.")
    try:
        # Never use an uploaded name as a path. Keep the exact name in the export.
        stem = Path(document["document_name"]).stem
        label = re.sub(r"[^a-zA-Z0-9_-]", "_", stem)[:60]
        pages = document["pages"]
        if not pages or len(pages) != document["page_count"]:
            raise StorageError("Missing pages or inconsistent page count.")
        for number, page in enumerate(pages, 1):
            if type(page["page_number"]) is not int or page["page_number"] != number:
                raise StorageError("Invalid source page number.")
            if not all(isinstance(page[key], str) for key in ("raw_text", "cleaned_text")):
                raise StorageError("Expected original and cleaned page text.")
        content = _json(document) if format == "json" else _markdown(document)
        data = content.encode("utf-8")
    except (KeyError, TypeError, ValueError) as exc:
        raise StorageError("Cannot serialize the processed document.") from exc

    suffix = ".json" if format == "json" else ".md"
    path = None
    try:
        if OUTPUT_DIR.resolve() != OUTPUT_DIR:
            raise StorageError("The export directory must not redirect to another location.")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=OUTPUT_DIR, prefix=f"docvision-{label}-", suffix=suffix, delete=False
        ) as output:
            path = Path(output.name)
            output.write(data)
        return path
    except OSError as exc:
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                raise StorageError("Export failed. A partial file may remain in data/processed.") from exc
        raise StorageError("Cannot save export. Check folder permissions and free space.") from exc
