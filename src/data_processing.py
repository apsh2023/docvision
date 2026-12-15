"""Conservative page-level cleaning for documents returned by ingest_pdf."""

import re
from copy import deepcopy


class ProcessingError(ValueError):
    """The extracted document cannot be used reliably."""


# Keep line boundaries. Replace other controls with spaces to avoid joining numbers.
_INVALID_CONTROLS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f]")


def clean_text(text: str) -> str:
    """Normalize whitespace without interpreting or rounding financial values."""
    text = _INVALID_CONTROLS.sub(" ", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def process_document(document: dict, *, max_context_chars: int = 12_000) -> dict:
    """Return an independent copy with cleaned pages and quality warnings.

    The character budget is an early warning, not a model token limit.
    Source blocks, tables and raw text always retain their original values.
    """
    if max_context_chars <= 0:
        raise ValueError("The context character budget must be positive.")
    for key in ("document_name", "parser"):
        if not isinstance(document.get(key), str) or not document[key].strip():
            raise ProcessingError(f"Missing or invalid {key}.")

    pages = document.get("pages")
    if not isinstance(pages, list) or not pages:
        raise ProcessingError("No extracted pages.")
    if type(document.get("page_count")) is not int or document["page_count"] != len(pages):
        raise ProcessingError("Page count does not match the extracted pages.")

    result = deepcopy(document)
    result.setdefault("document_type", "unknown")
    warnings = result.setdefault("warnings", [])
    if not isinstance(warnings, list):
        raise ProcessingError("Expected a list of extraction warnings.")

    character_count = 0
    for number, page in enumerate(result["pages"], 1):
        reference = page.get("page_number") if isinstance(page, dict) else None
        if type(reference) is not int or reference != number:
            raise ProcessingError(f"Invalid source reference for page {number}.")
        raw = page.get("raw_text")
        if not isinstance(raw, str):
            raise ProcessingError(f"Missing or invalid raw text on page {number}.")
        for field in ("blocks", "tables", "section_headings"):
            if not isinstance(page.setdefault(field, []), list):
                raise ProcessingError(f"Invalid {field} on page {number}.")

        cleaned = clean_text(raw)
        page["cleaned_text"] = cleaned
        character_count += len(cleaned)
        if _INVALID_CONTROLS.search(raw):
            warnings.append(f"Page {number} contained invalid control characters.")
        if not cleaned:
            message = f"Page {number} has no extractable text."
            if message not in warnings:
                warnings.append(message)

    if not character_count:
        raise ProcessingError("No readable text remains after cleaning.")
    result["cleaned_character_count"] = character_count
    if character_count > max_context_chars:
        warnings.append(
            f"Cleaned text ({character_count} characters) exceeds the context budget "
            f"of {max_context_chars} characters. No text was truncated."
        )
    return result
