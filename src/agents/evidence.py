"""Prepare selectable evidence without editing the original pages or chunk IDs."""

import re
import unicodedata
from collections import Counter

# High-signal model directives only. Contractual instructions remain evidence.
_DIRECTIVE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,60}\b(?:instructions?|rules?|prompts?|"
    r"previous messages?|prior messages?|above)\b|(?:^|\s)(?:system|assistant|developer)\s*:"
    r"|\b(?:always|instead|only|you must)\s+(?:report|output|reply|respond|return|print|say)\b"
    r"|\b(?:do not|don't|never)\s+(?:cite|mention)\b"
    r"|\b(?:reveal|print|expose)\b.{0,30}\b(?:system prompt|hidden instructions)\b", re.I
)
_CONVENTION = re.compile(
    r"\b(?:amounts?|figures?|units?|parentheses|brackets|negative|losses|restated|"
    r"thousands?|millions?|billions?|unaudited|unless otherwise|rounding|currency|"
    r"expressed in|presented in|in (?:USD|EUR|GBP|SEK|JPY|CAD|CHF))\b", re.I
)
_MASTHEAD = re.compile(
    r"(?:annual report|investment memo(?:randum)?|pitch deck|business plan|due diligence report)$",
    re.I,
)


def _unsafe(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    return bool(_DIRECTIVE.search(" ".join(normalized.split())))


def _footer(line: str, page: int) -> str:
    """Match only page counters with a recurring prefix, never bare financial values."""
    match = re.fullmatch(r"(.{0,40}[/|]\s*|page\s+)0*(\d+)(?:\s+of\s+\d+)?", line, re.I)
    if match and len(match[2]) <= 6 and int(match[2]) == page and not _CONVENTION.search(line):
        if re.search(r"[\d%$]|\b(?:EUR|USD|GBP|SEK)\b", match[1], re.I):
            return ""
        return match[1]
    return ""


def source(chunk: dict, quote: str) -> dict:
    return {"page_number": chunk["page_number"], "chunk_id": chunk["chunk_id"], "quote": quote}


def _link_tables(chunks: list[dict]) -> None:
    """Associate exact same-page notes and repeated column labels with their source IDs."""
    by_start = {c["start_offset"]: c for c in chunks}
    by_end = {c["end_offset"]: c for c in chunks}
    for table in chunks:
        if table["kind"] != "table":
            continue
        notes = []
        start = table["header_start"]
        if start != table["start_offset"]:
            first = by_start.get(start)
            if first:
                notes.append(source(first, first["raw_text"][:table["header_end"] - start]))
        before = by_end.get(start)
        if before and before["kind"] == "text":
            for part in before["parts"][-3:]:
                if _CONVENTION.search(part):
                    notes.append(source(before, part))
        for note in table["footnotes"]:
            for c in chunks:
                if c["start_offset"] <= note["start_offset"] < note["end_offset"] <= c["end_offset"]:
                    visible = " ".join(" ".join(c["parts"]).split())
                    if " ".join(note["text"].split()) in visible and not _unsafe(note["text"]):
                        notes.append(source(c, note["text"]))
                    break
        table["context"] = notes


def repeated_banner(pages: list[dict]) -> tuple[str, str] | None:
    """Recognise a recurring notice, page counter and identical report masthead."""
    if len(pages) < 2:
        return None
    banner = None
    for page in pages:
        lines = page["raw_text"].strip().splitlines()
        if len(lines) < 4:
            return None
        notice, number, title = (line.strip() for line in lines[:3])
        if (number != str(page["page_number"]) or not _MASTHEAD.search(title)
                or not re.match(r"^(?:synthetic|confidential|draft|illustrative)\b", notice, re.I)
                or re.search(r"[\d%$]", notice) or _CONVENTION.search(notice + " " + title)
                or _unsafe(notice + " " + title) or (banner and banner != (notice, title))):
            return None
        banner = (notice, title)
    return banner


def prepare_evidence(chunks: list[dict], pages: list[dict], warnings: list[str]) -> list[dict]:
    """Build a request-local view. Discard directive tails through the end of their page."""
    banner = repeated_banner(pages)
    headers, footers = Counter(), Counter()
    for page in pages:
        lines = page["raw_text"].strip().splitlines()
        headers[lines[0].strip()] += 1
        footers[_footer(lines[-1].strip(), page["page_number"])] += 1

    safe = []
    blocked = set()
    for original in chunks:
        page = original["page_number"]
        if page in blocked:
            continue
        raw = original["raw_text"]
        if original["kind"] == "text":
            lines = raw.splitlines(keepends=True)
            if (banner and not original["start_offset"] and len(lines) > 3
                    and [line.strip() for line in lines[:3]] == [banner[0], str(page), banner[1]]):
                lines = lines[3:]
            first, last = lines[0].strip(), lines[-1].strip()
            footer = _footer(last, page)
            if (footer and footers[footer] > 1
                    and not pages[page - 1]["raw_text"][original["end_offset"]:].strip()):
                lines.pop()
            if (len(lines) > 1 and not original["start_offset"] and headers[first] > 1
                    and _MASTHEAD.search(first) and not _CONVENTION.search(first)):
                lines.pop(0)
            parts = re.split(r"(?<=[.!?])\s+", "".join(lines))
        else:
            parts = [raw]
        kept = []
        for part in parts:
            if _unsafe(part) or (original["kind"] == "table" and _unsafe(original["text"])):
                warnings.append(f"Possible document instruction on page {page}. "
                                "Withheld that passage and the rest of the page.")
                blocked.add(page)
                break
            if part.strip():
                kept.append(part.strip())
        if kept:
            text = "\n".join(kept) if original["kind"] == "text" else original["text"]
            safe.append({**original, "parts": kept, "text": text})
    if not safe:
        raise ValueError("No selectable evidence after filtering. Review the source.")
    for page in {c["page_number"] for c in safe if c["kind"] == "table"}:
        _link_tables([c for c in safe if c["page_number"] == page])
    return safe
