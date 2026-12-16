"""Agent A: extractive analysis with page-linked original evidence."""

import json
import re

from src import llm_service
from src.prompts import analyst_prompt

# Includes page labels, the question and system instructions. Never clip a page.
MAX_REQUEST_BYTES = 3_300


def _error(message: str) -> dict:
    return {"status": "error", "claims": [], "missing_information": [], "error": message}


def _response(reply: dict, pages: dict[int, str]) -> dict:
    """Map selected text back to raw spans, keeping original whitespace."""
    if not isinstance(reply, dict):
        return _error("Invalid analyst response.")
    selections = reply.get("claims")
    missing = reply.get("missing_information")
    if not isinstance(selections, list) or not isinstance(missing, list):
        return _error("Expected claims and missing information lists.")
    if not all(isinstance(item, str) and item.strip() for item in missing):
        return _error("Invalid missing information.")
    if not selections and not missing:
        return _error("Empty analyst response.")

    claims = []
    for selection in selections:
        if not isinstance(selection, dict):
            return _error("Invalid claim.")
        number = selection.get("page")
        if isinstance(number, str) and number.isascii() and number.isdigit() and len(number) <= 6:
            number = int(number)
        quote = selection.get("quote")
        if type(number) is not int or number not in pages:
            return _error("Invalid source page.")
        if not isinstance(quote, str) or not quote.strip():
            return _error("Missing source excerpt.")
        pattern = r"\s+".join(re.escape(word) for word in quote.split())
        match = re.search(pattern, pages[number])
        if not match:
            return _error("Could not recover the selected passage on its source page.")
        claims.append({
            "text": " ".join(match.group().split()),
            "sources": [{"page_number": number, "quote": match.group()}],
        })

    return _answer(claims, missing)


def _answer(claims: list, missing: list) -> dict:
    status = "answered"
    if not claims:
        status = "insufficient_information"
    elif missing:
        status = "partial_answer"
    return {"status": status, "claims": claims, "missing_information": missing}


def analyze_document(document: dict, *, mode: str = "summary", question: str = "") -> dict:
    """Summarize, extract key_information or answer a question using all pages."""
    if mode not in ("summary", "key_information", "question"):
        return _error("Unsupported analysis mode.")
    if not isinstance(question, str) or (mode == "question") != bool(question.strip()):
        return _error("Provide a question only in question mode.")
    records = document.get("pages")
    if not isinstance(records, list) or not records or len(records) != document.get("page_count"):
        return _error("Missing or incomplete document pages.")
    pages = {}
    for number, page in enumerate(records, 1):
        if not isinstance(page, dict) or page.get("page_number") != number:
            return _error("Invalid page sequence.")
        raw = page.get("raw_text")
        if not isinstance(raw, str) or not raw.strip():
            return _error("Unreadable page. Check extraction before analysis.")
        pages[number] = raw

    system = analyst_prompt(document.get("document_type", "unknown"), mode)
    passages = {}
    if mode == "question":
        payload = {"pages": pages, "question": question}
    else:
        # Show recurring headers once, keeping the complete source pages intact.
        headers = []
        lines = [text.splitlines(keepends=True) for text in pages.values()]
        if len(lines) > 1:
            for row in zip(*lines):
                if len(set(row)) == 1:
                    headers.append(row[0])
                elif all(line.strip() == str(i) for i, line in enumerate(row, 1)):
                    headers.append("[page number]")
                else:
                    break
        payload = {"common_header": "".join(headers), "passages": {}}
        for number, page_lines in enumerate(lines, 1):
            body = "".join(page_lines[len(headers):]) or pages[number]
            for part in re.split(r"(?<=[.!?])\s+", body):
                if part.strip():
                    key = len(passages) + 1
                    passages[key] = {"page": number, "quote": part.strip()}
                    payload["passages"][key] = f"Page {number}: {part.strip()}"
    content = json.dumps(payload, ensure_ascii=False)
    if len((system + content).encode("utf-8")) > MAX_REQUEST_BYTES:
        return _error("Analysis exceeds the local input limit. No evidence was truncated.")
    # Ask explicit subquestions separately so an answered part cannot hide an omission.
    if mode == "question":
        parts = re.split(r"\s+and\s+(?=(?:what|who|when|where|why|how|which)\b)", question, flags=re.I)
        if len(parts) > 3:
            return _error("Please ask at most three questions at once.")
        if len(parts) > 1:
            claims, missing = [], []
            for part in parts:
                result = analyze_document(document, mode=mode, question=part.rstrip("?") + "?")
                if result["status"] == "error":
                    return result
                claims.extend(result["claims"])
                missing.extend(result["missing_information"])
            return _answer(claims, missing)

    try:
        reply = llm_service.generate_json(content, system_prompt=system)
    except llm_service.LLMError as exc:
        return _error(str(exc))
    if passages:
        ids = reply.get("passage_ids") if isinstance(reply, dict) else None
        if not isinstance(ids, list) or not 1 <= len(ids) <= 5 or any(
            type(key) is not int or key not in passages for key in ids
        ):
            return _error("Invalid passage selection.")
        reply = {"claims": [passages[key] for key in dict.fromkeys(ids)], "missing_information": []}
    result = _response(reply, pages)
    if mode == "question" and result["status"] == "insufficient_information":
        # The entire request is unresolved. Preserve it instead of a generated topic list.
        result["missing_information"] = [question]
    return result
