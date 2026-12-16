"""Agent A: local hybrid retrieval and extractive, source-linked analysis."""

import json
import re

from src import llm_service
from src.chunking import ChunkingError, chunk_document
from src.prompts import FOCUS, analyst_prompt
from src.retriever import BM25Index, RetrievalError, SemanticIndex, reciprocal_rank_fusion

MAX_REQUEST_BYTES = 3_300


def _error(message: str) -> dict:
    return {"status": "error", "claims": [], "missing_information": [], "error": message}


def _claim(chunk: dict, quote: str) -> dict:
    source = {"page_number": chunk["page_number"], "chunk_id": chunk["chunk_id"], "quote": quote}
    return {"text": " ".join(quote.split()), "sources": [source]}


def _ask(system: str, payload: dict) -> dict:
    content = json.dumps(payload, ensure_ascii=False)
    if len((system + content).encode()) > MAX_REQUEST_BYTES:
        raise ValueError("Analysis exceeds the local input limit. No evidence was truncated.")
    reply = llm_service.generate_json(content, system_prompt=system)
    if not isinstance(reply, dict):
        raise ValueError("Invalid analyst response.")
    return reply


def _passages(chunks: list[dict]) -> dict:
    """Assign temporary IDs to contiguous evidence. Keep tables together."""
    passages = {}
    starts = [c for c in chunks if c["start_offset"] == 0 and c["kind"] == "text"]
    header_lines = 0
    if len(starts) > 1:
        for row in zip(*(c["raw_text"].splitlines() for c in starts)):
            if len(set(row)) == 1 or all(line.strip() == str(c["page_number"])
                                         for line, c in zip(row, starts)):
                header_lines += 1
            else:
                break
    for chunk in chunks:
        raw = chunk["raw_text"]
        if chunk["kind"] == "text":
            if chunk["start_offset"] == 0 and header_lines:
                body = "".join(raw.splitlines(keepends=True)[header_lines:])
                # Keep the shared header available as evidence once.
                if chunk is starts[0] and body.strip():
                    header = raw[:len(raw) - len(body)].strip()
                    if header:
                        passages[len(passages) + 1] = (chunk, header)
                raw = body if body.strip() else raw
            parts = re.split(r"(?<=[.!?])\s+", raw)
        else:
            parts = [raw]
        for part in parts:
            if part.strip():
                passages[len(passages) + 1] = (chunk, part.strip())
    return passages


def _label(chunk: dict, quote: str) -> str:
    if chunk["kind"] == "table":
        # Show row/column alignment to the model, retain original text for quotations.
        grid = [chunk["header"], *chunk["rows"]]
        quote = "\n".join(" | ".join("" if cell is None else str(cell) for cell in row)
                          for row in grid)
    return f"Page {chunk['page_number']}: {quote}"


def _question(system: str, question: str, chunks: list[dict]) -> tuple[list, list]:
    passages = _passages(chunks)
    evidence = {key: _label(*value) for key, value in passages.items()}
    reply = _ask(system, {"question": question, "passages": evidence})
    selections = reply.get("passage_ids", reply.get("claims"))
    missing = reply.get("missing_information")
    if not isinstance(selections, list) or not isinstance(missing, list) or not (selections or missing):
        raise ValueError("Expected claims or missing information.")
    if not all(isinstance(item, str) and item.strip() for item in missing):
        raise ValueError("Invalid missing information.")

    claims = []
    for selection in selections:
        if "passage_ids" in reply:
            if type(selection) is not int or selection not in passages:
                raise ValueError("Invalid passage selection.")
            claim = _claim(*passages[selection])
            if claim not in claims:
                claims.append(claim)
            continue
        # Older local model responses may supply page/quote pairs.
        if not isinstance(selection, dict):
            raise ValueError("Invalid claim.")
        number = selection.get("page")
        if isinstance(number, str) and number.isascii() and number.isdigit() and len(number) <= 6:
            number = int(number)
        quote = selection.get("quote")
        if type(number) is not int or not isinstance(quote, str) or not quote.strip():
            raise ValueError("Invalid page or source excerpt.")
        pattern = r"\s+".join(re.escape(word) for word in quote.split())
        for chunk in chunks:
            if chunk["page_number"] != number:
                continue
            match = re.search(pattern, chunk["raw_text"])
            if match:
                # A row without its original labels can misrepresent a reporting period.
                excerpt = chunk["raw_text"] if chunk["kind"] == "table" else match.group()
                claims.append(_claim(chunk, excerpt))
                break
        else:
            raise ValueError("Cannot verify quotation in retrieved evidence.")
    if claims and any(item.casefold() not in question.casefold() for item in missing):
        missing = [question]
    return claims, missing if claims else [question]


def _overview(system: str, chunks: list[dict]) -> list:
    """Select passages across every batch without splitting or clipping a chunk."""
    claims = []
    passages = _passages(chunks)
    batch = {}

    def select() -> None:
        # Restart IDs within each request so the model only sees consecutive options.
        keys = list(batch)
        reply = _ask(system, {"passages": dict(enumerate(batch.values(), 1))})
        ids = reply.get("passage_ids")
        if not isinstance(ids, list) or not 1 <= len(ids) <= 5 or any(
            type(key) is not int or not 1 <= key <= len(keys) for key in ids
        ):
            raise ValueError("Invalid passage selection.")
        for key in dict.fromkeys(ids):
            claims.append(_claim(*passages[keys[key - 1]]))

    for key, value in passages.items():
        passage = _label(*value)
        candidate = json.dumps({"passages": {**batch, key: passage}}, ensure_ascii=False)
        if batch and (len(batch) >= 8 or len((system + candidate).encode()) > MAX_REQUEST_BYTES):
            select()
            batch.clear()
        batch[key] = passage
    select()
    return claims


def analyze_document(document: dict, *, mode: str = "summary", question: str = "",
                     session_id: str | None = None) -> dict:
    """Analyze one upload. Indexes are private to this call, including compound questions."""
    if mode not in ("summary", "key_information", "question"):
        return _error("Unsupported analysis mode.")
    if not isinstance(question, str) or (mode == "question") != bool(question.strip()):
        return _error("Provide a question only in question mode.")
    kind = document.get("document_type", "unknown")
    system = analyst_prompt(kind, mode)
    if mode == "question":
        queries = re.split(r"\s+and\s+(?=(?:what|who|when|where|why|how|which)\b)", question, flags=re.I)
        if len(queries) > 3 or len(question.encode()) > MAX_REQUEST_BYTES:
            return _error("Question exceeds the input limit or contains more than three parts.")
        if len(queries) > 1:
            queries = [part.rstrip("?") + "?" for part in queries]
    elif mode == "key_information":
        queries = [FOCUS.get(kind, FOCUS["unknown"]), "Revenue profit financial projections and dates",
                   "Risks dependencies contractual terms and conditions"]
    else:
        queries = []

    semantic = lexical = None
    try:
        chunks = chunk_document(document, session_id=session_id)
        if len({c["page_number"] for c in chunks}) != document["page_count"]:
            return _error("Unreadable page. Check extraction before analysis.")
        scope = {key: chunks[0][key] for key in ("session_id", "document_id")}
        selected = set()
        searches, claims, missing = [], [], []
        if queries:
            semantic = SemanticIndex(chunks)
            lexical = BM25Index(chunks)
        for query in queries:
            hits = reciprocal_rank_fusion(
                semantic.search(query, **scope, top_k=3),
                lexical.search(query, **scope, top_k=3), **scope, k=60, top_k=3,
            )
            if not hits:
                raise RetrievalError("No candidates returned. Evidence coverage unknown.")
            evidence = [hit["chunk"] for hit in hits]
            selected.update(c["chunk_id"] for c in evidence)
            searches.append({"query": query, "hits": [
                {"chunk_id": h["chunk"]["chunk_id"], "page_number": h["chunk"]["page_number"],
                 "rank": h["rank"], "semantic_rank": h["semantic_rank"], "bm25_rank": h["bm25_rank"]}
                for h in hits
            ]})
            if mode == "question":
                found, gaps = _question(system, query, evidence)
                claims.extend(found)
                missing.extend(gaps)
        if mode != "question":
            evidence = [c for c in chunks if not queries or c["chunk_id"] in selected]
            selected.update(c["chunk_id"] for c in evidence)
            claims = _overview(system, evidence)
    except (ChunkingError, RetrievalError) as exc:
        return _error(f"Retrieval failed: {exc}")
    except (llm_service.LLMError, ValueError) as exc:
        return _error(str(exc))
    finally:
        if semantic is not None:
            semantic.clear()
        if lexical is not None:
            lexical.clear()

    status = "answered" if not missing else "partial_answer" if claims else "insufficient_information"
    limited = any(len(search["hits"]) < len(chunks) for search in searches)
    return {
        "status": status, "claims": claims, "missing_information": missing,
        "retrieval": {**scope, "searches": searches, "total_chunks": len(chunks),
                      "selected_ids": [c["chunk_id"] for c in chunks if c["chunk_id"] in selected]},
        "warnings": ["Search covered selected chunks only. Missing evidence does not establish "
                     "absence from the document."] if limited else [],
    }
