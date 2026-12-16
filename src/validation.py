"""Deterministic validation of Agent A's extractive response. No model calls."""

import json

from src.agents.evidence import prepare_evidence
from src.chunking import chunk_document


class _Invalid(Exception):
    """Stop at the first unreliable field, without logging document content."""


def _check(condition, path: str, message: str) -> None:
    if not condition:
        raise _Invalid(f"{path}: {message}")


def _fields(value, path: str, fields: str) -> None:
    _check(isinstance(value, dict), path, "expected an object")
    required = fields.split()
    for key in required:
        _check(key in value, f"{path}.{key}", "missing field")
    _check(len(value) == len(required), path, "unexpected fields")


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _strings(value, path: str) -> None:
    _check(isinstance(value, list) and all(map(_text, value)), path, "expected nonblank strings")


def _object(pairs: list) -> dict:
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "response", "duplicate JSON key")
    return obj


def _response(value) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value, object_pairs_hook=_object)
        except (ValueError, RecursionError):
            raise _Invalid("response: invalid JSON") from None
    _check(isinstance(value, dict), "response", "expected a JSON object")
    status = value.get("status")
    if status == "error":
        _fields(value, "response", "status claims missing_information error")
        _check(_text(value["error"]) and value["claims"] == [] and value["missing_information"] == [],
               "response", "malformed technical error")
        return value

    _fields(value, "response", "status claims missing_information retrieval warnings")
    _strings(value["missing_information"], "missing_information")
    _strings(value["warnings"], "warnings")
    claims = value["claims"]
    _check(isinstance(claims, list), "claims", "expected an array")
    _check(status in ("answered", "partial_answer", "insufficient_information"),
           "status", "unsupported candidate status")
    _check(bool(claims) == (status != "insufficient_information")
           and bool(value["missing_information"]) == (status != "answered"),
           "status", "inconsistent claims or missing information")
    return value


def _trace(trace: dict, original: list, eligible: dict, session_id: str) -> set:
    """Check all retrieval references, including hits not used in final claims."""
    _fields(trace, "retrieval", "document_id session_id searches total_chunks selected_ids context_ids")
    _check(trace["session_id"] == session_id, "retrieval.session_id", "wrong active session")
    _check(trace["document_id"] == original[0]["document_id"],
           "retrieval.document_id", "wrong active document")
    _check(type(trace["total_chunks"]) is int and trace["total_chunks"] == len(original),
           "retrieval.total_chunks", "incorrect chunk count")
    for field in ("selected_ids", "context_ids"):
        ids = trace[field]
        _strings(ids, "retrieval." + field)
        _check(len(ids) == len(set(ids)) and set(ids) <= eligible.keys(),
               "retrieval." + field, "unknown, filtered or duplicate chunk ID")

    searches = trace["searches"]
    _check(isinstance(searches, list) and len(searches) <= 3,
           "retrieval.searches", "expected up to three searches")
    # Summaries have no ranked searches and use every eligible chunk.
    primary = set() if searches else set(eligible)
    for i, search in enumerate(searches):
        path = f"retrieval.searches[{i}]"
        _fields(search, path, "query hits")
        _check(_text(search["query"]), path + ".query", "missing search query")
        hits = search["hits"]
        _check(isinstance(hits, list) and 1 <= len(hits) <= 3, path + ".hits", "invalid hit count")
        seen = set()
        for j, hit in enumerate(hits):
            loc = f"{path}.hits[{j}]"
            _fields(hit, loc, "chunk_id page_number rank semantic_rank bm25_rank")
            cid = hit["chunk_id"]
            _check(_text(cid) and cid in eligible and cid not in seen,
                   loc + ".chunk_id", "unknown or repeated hit")
            seen.add(cid)
            page = hit["page_number"]
            _check(type(page) is int and page == eligible[cid]["page_number"],
                   loc + ".page_number", "hit does not belong to this page")
            _check(type(hit["rank"]) is int and hit["rank"] == j + 1, loc + ".rank", "invalid rank")
            ranks = (hit["semantic_rank"], hit["bm25_rank"])
            _check(any(r is not None for r in ranks) and all(
                r is None or (type(r) is int and 1 <= r <= 3) for r in ranks
            ), loc, "invalid retriever ranks")
        primary.update(seen)

    context = {s["chunk_id"] for cid in primary for s in eligible[cid].get("context", [])}
    _check(set(trace["context_ids"]) == context, "retrieval.context_ids", "incorrect table links")
    _check(set(trace["selected_ids"]) == primary | context,
           "retrieval.selected_ids", "selection differs from hits and linked evidence")
    return primary


def _claim(claim: dict, path: str, pages: list, eligible: dict, primary: set) -> int:
    _fields(claim, path, "text sources")
    _check(_text(claim["text"]), path + ".text", "missing claim")
    sources = claim["sources"]
    _check(isinstance(sources, list) and sources, path + ".sources", "missing supporting evidence")
    for i, source in enumerate(sources):
        loc = f"{path}.sources[{i}]"
        _fields(source, loc, "chunk_id page_number quote")
        cid, page, quote = source["chunk_id"], source["page_number"], source["quote"]
        _check(type(page) is int and 1 <= page <= len(pages), loc + ".page_number", "page does not exist")
        _check(_text(cid) and cid in eligible, loc + ".chunk_id", "unknown or filtered chunk")
        chunk = eligible[cid]
        _check(page == chunk["page_number"], loc + ".page_number", "page does not match chunk")
        raw = pages[page - 1]["raw_text"]
        span = raw[chunk["start_offset"]:chunk["end_offset"]]
        _check(span == chunk["raw_text"] and _text(quote) and quote in span,
               loc + ".quote", "expected an exact quotation from the original page span")
        if i == 0:
            _check(cid in primary, loc + ".chunk_id", "not a selected primary chunk")
            _check(any(quote in part for part in chunk["parts"]), loc + ".quote", "ineligible passage")
            _check(sources[1:] == chunk.get("context", []), path + ".sources",
                   "missing, changed or unrelated table context")

    # Only the display text is whitespace-normalized. Quotes retain raw whitespace.
    parts = [" ".join(s["quote"].split()) for s in sources]
    expected = parts[0] + (" (" + " ".join(parts[1:]) + ")" if len(parts) > 1 else "")
    _check(claim["text"] == expected, path + ".text", "claim differs from quoted evidence")
    return len(sources)


def validate_response(document: dict, response: dict | str, *, session_id: str) -> dict:
    """Check provenance against a trusted active upload and session, never a model verdict.

    A valid abstention has zero citations. No outcome certifies semantic correctness.
    """
    try:
        candidate = _response(response)
        if candidate["status"] == "error":
            return {"valid": False, "status": "error", "errors": ["Upstream analysis failed."]}
        if not _text(session_id):
            raise ValueError
        original = chunk_document(document, session_id=session_id)
        pages = document["pages"]
        if any(not p["raw_text"].strip() for p in pages):
            raise ValueError
        eligible = {c["chunk_id"]: c for c in prepare_evidence(original, pages, [])}
        primary = _trace(candidate["retrieval"], original, eligible, session_id)
        count = sum(_claim(c, f"claims[{i}]", pages, eligible, primary)
                    for i, c in enumerate(candidate["claims"]))
    except _Invalid as exc:
        return {"valid": False, "status": "validation_failed", "errors": [str(exc)]}
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        return {"valid": False, "status": "error", "errors": ["Cannot rebuild active document or session."]}
    return {"valid": True, "status": candidate["status"], "sources_checked": count, "errors": []}
