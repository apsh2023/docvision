"""Build in-memory evidence chunks for a single processed upload."""

import hashlib
import json
import re
from copy import deepcopy
from uuid import uuid4

from src.data_processing import clean_text


class ChunkingError(ValueError):
    """The input cannot be mapped safely to original pages."""


def _prose_spans(text: str, start: int, end: int, target: int):
    """Pack complete sentences and paragraphs, leaving wrapped amounts intact."""
    boundary = re.compile(r"(?<=[.!?])\s+|(?:\r?\n[ \t]*){2,}")
    previous = start
    for match in boundary.finditer(text, start, end):
        if match.end() - start > target and previous > start:
            yield start, previous
            start = previous
        previous = match.end()
    if end - start > target and previous > start and previous < end:
        yield start, previous
        start = previous
    if start < end:
        yield start, end


def _table_rows(text: str, table: list, cursor: int) -> list[tuple[int, int]]:
    """Locate consecutive cells without assuming a specific currency or column count."""
    rows = []
    for row in table:
        words = [word for cell in row if cell is not None for word in str(cell).split()]
        if not words:
            return []
        pattern = re.compile(r"(?<!\S)" + r"\s+".join(map(re.escape, words)) + r"(?!\S)")
        match = pattern.search(text, cursor)
        if not match or (rows and text[cursor:match.start()].strip()):
            return []
        rows.append(match.span())
        cursor = match.end()
    return rows


def _page_spans(page: dict, target: int):
    """Yield disjoint original spans plus separately labelled table context."""
    text = page["raw_text"]
    cursor = 0
    tables = []
    for index, table in enumerate(page.get("tables", [])):
        rows = _table_rows(text, table, cursor)
        if len(rows) < 2:
            # Never guess offsets or split a grid whose source order is uncertain.
            yield 0, len(text), {
                "tables": deepcopy(page["tables"]),
                "warning": "Table alignment uncertain. Retained the complete page.",
            }
            return
        tables.append((index, table, rows))
        cursor = rows[-1][1]

    cursor = 0
    for index, table, rows in tables:
        header_start, header_end = rows[0]
        for start, end in _prose_spans(text, cursor, header_start, target):
            yield start, end, {}
        # Keep a marked note immediately below the grid linked to every row group.
        note = re.compile(r"[ \t]*\r?\n[ \t]*(?P<note>(?:[*\u2020\u2021]|Notes?:)[^\r\n]*)", re.I)
        footnote = note.match(text, rows[-1][1])
        notes = []
        while footnote:
            notes.append({
                "text": footnote["note"],
                "start_offset": footnote.start("note"),
                "end_offset": footnote.end("note"),
            })
            footnote = note.match(text, footnote.end())
        first = 1
        while first < len(rows):
            last = first
            # Include inter-row whitespace in the following source slice.
            start = header_start if first == 1 else rows[first - 1][1]
            header_cost = 0 if first == 1 else header_end - header_start + 1
            while last + 1 < len(rows) and rows[last + 1][1] - start + header_cost <= target:
                last += 1
            yield start, rows[last][1], {
                "table_index": index,
                "header": deepcopy(table[0]),
                "header_start": header_start,
                "header_end": header_end,
                "footnotes": deepcopy(notes),
                "first_row": first,
                "rows": deepcopy(table[first:last + 1]),
            }
            first = last + 1
        cursor = rows[-1][1]
    for start, end in _prose_spans(text, cursor, len(text), target):
        yield start, end, {}


def chunk_document(document: dict, *, session_id: str | None = None, target_chars: int = 800) -> list[dict]:
    """Return one shared chunk set for both retrievers. No index or disk writes.

    Pass the same session ID for repeatable IDs within a session. Offsets are
    zero-based Python character positions, end exclusive, in the original page.
    The target is soft: never cut an individual sentence or table row to fit.
    """
    if type(target_chars) is not int or target_chars < 1:
        raise ChunkingError("Expected a positive character target.")
    if session_id is None:
        session_id = uuid4().hex
    if not isinstance(session_id, str) or not session_id.strip():
        raise ChunkingError("Missing session identity.")
    name = document.get("document_name")
    pages = document.get("pages")
    if not isinstance(name, str) or not name.strip():
        raise ChunkingError("Missing document name.")
    if (not isinstance(pages, list) or not pages or type(document.get("page_count")) is not int
            or len(pages) != document["page_count"]):
        raise ChunkingError("Missing or incomplete source pages.")
    digest = hashlib.sha256(name.encode())
    for number, page in enumerate(pages, 1):
        if (not isinstance(page, dict) or type(page.get("page_number")) is not int
                or page["page_number"] != number):
            raise ChunkingError("Invalid source page sequence.")
        if not isinstance(page.get("raw_text"), str):
            raise ChunkingError("Missing original page text.")
        digest.update(json.dumps(page["raw_text"], ensure_ascii=False).encode())
    document_id = digest.hexdigest()

    chunks = []
    for page in pages:
        number = page["page_number"]
        raw = page["raw_text"]
        for start, end, context in _page_spans(page, target_chars):
            source = raw[start:end]
            if not source.strip():
                continue
            identity = json.dumps([session_id, document_id, number, start, end])
            # Retrieval text may repeat a header. Only raw_text is a contiguous quote.
            retrieval = source
            if "header_start" in context and start != context["header_start"]:
                retrieval = raw[context["header_start"]:context["header_end"]] + "\n" + source
            chunks.append({
                "chunk_id": hashlib.sha256(identity.encode()).hexdigest(),
                "session_id": session_id,
                "document_id": document_id,
                "document_name": name,
                "page_number": number,
                "section_headings": deepcopy(page.get("section_headings", [])),
                "start_offset": start,
                "end_offset": end,
                "raw_text": source,
                "text": clean_text(retrieval),
                "kind": "table" if "rows" in context else "page" if context else "text",
                "oversized": len(retrieval) > target_chars,
                **context,
            })
    if not chunks:
        raise ChunkingError("No readable source passages.")
    return chunks
