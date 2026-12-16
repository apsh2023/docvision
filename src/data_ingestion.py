"""Local PDF extraction. Keep parser text unchanged for later source checks."""

from functools import lru_cache
from itertools import groupby
from pathlib import Path

from pypdf import PdfReader


class IngestionError(ValueError):
    """The document could not be read as a usable PDF."""


@lru_cache(maxsize=1)
def _converter():
    # Lazy import keeps the PyPDF-only environment usable. Native mode needs no weights.
    from docling.document_converter import DocumentConverter, InputFormat, NativePdfFormatOption

    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: NativePdfFormatOption()},
    )


def _aligned_tables(blocks: list[dict]) -> list[list[list[str]]]:
    """Infer simple grids from consecutive rows with matching column starts."""
    rows = []
    for _, line in groupby(blocks, key=lambda b: round(b["bbox"]["t"])):
        cells = sorted(line, key=lambda b: b["bbox"]["l"])
        columns = tuple(round(cell["bbox"]["l"]) for cell in cells)
        rows.append((columns, [cell["text"] for cell in cells]))

    tables = []
    for columns, group in groupby(rows, key=lambda row: row[0]):
        values = [row[1] for row in group]
        if len(columns) >= 2 and len(values) >= 2:
            tables.append(values)
    return tables


def _page(number: int, text: str = "") -> dict:
    return {"page_number": number, "raw_text": text, "blocks": [], "tables": []}


def _docling_pages(path: Path) -> list[dict]:
    from docling.datamodel.base_models import ConversionStatus

    result = _converter().convert(path)
    if result.status != ConversionStatus.SUCCESS or result.errors:
        raise IngestionError("Docling reported incomplete conversion.")
    pages = [_page(i) for i in range(1, result.input.page_count + 1)]
    if set(result.document.pages) != set(range(1, len(pages) + 1)):
        raise IngestionError("Docling returned incomplete page references.")

    for item in result.document.texts:
        source = item.prov[0]  # Native mode produces one text block per PDF cell.
        if not 1 <= source.page_no <= len(pages):
            raise IngestionError("Invalid Docling page reference.")
        pages[source.page_no - 1]["blocks"].append({
            "text": item.orig,
            "bbox": source.bbox.model_dump(mode="json"),
        })
    for page in pages:
        page["raw_text"] = "\n".join(block["text"] for block in page["blocks"])
        page["tables"] = _aligned_tables(page["blocks"])
    if not any(page["raw_text"].strip() for page in pages):
        raise IngestionError("Docling found no text.")
    return pages


def _pypdf_pages(path: Path) -> list[dict]:
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise IngestionError("Encrypted PDFs are not supported.")
        pages = [_page(i, page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError("Cannot extract PDF text. The file may be corrupted.") from exc
    if not pages:
        raise IngestionError("PDF has no pages.")
    if not any(page["raw_text"].strip() for page in pages):
        raise IngestionError("No readable text. The PDF may be blank or require OCR.")
    return pages


def ingest_pdf(file_path: str | Path) -> dict:
    """Extract one local PDF, or raise IngestionError for unusable input."""
    path = Path(file_path)
    try:
        with path.open("rb") as stream:
            header = stream.read(5)
    except OSError as exc:
        raise IngestionError("Cannot open the local PDF file.") from exc
    if not header:
        raise IngestionError("The PDF file is empty.")
    if header != b"%PDF-":
        raise IngestionError("Invalid PDF header.")

    try:
        pages = _docling_pages(path)
    except Exception as exc:
        # Optional imports and native conversion can fail with different exception types.
        reason = str(exc) if isinstance(exc, IngestionError) else type(exc).__name__
        parser = "pypdf"
        warnings = [f"Docling failed ({reason}). Using PyPDF without OCR or structured layout."]
        pages = _pypdf_pages(path)
    else:
        parser = "docling"
        warnings = ["Native Docling preserves text positions without OCR or semantic heading detection."]
        if any(page["tables"] for page in pages):
            warnings.append("Tables inferred from aligned text. Check column and row relationships.")

    for page in pages:
        if not page["raw_text"].strip():
            warnings.append(f"Page {page['page_number']} has no extractable text.")
    return {
        "document_name": path.name,
        "parser": parser,
        "page_count": len(pages),
        "pages": pages,
        "warnings": warnings,
    }
