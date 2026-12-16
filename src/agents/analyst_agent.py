"""Agent A: local hybrid retrieval and extractive, source-linked analysis."""

import json
import re

from src import llm_service
from src.agents.evidence import prepare_evidence, source
from src.agents.financial_selection import compatible, focus, single_measure, table_cell
from src.chunking import ChunkingError, chunk_document
from src.prompts import FOCUS, IDENTITY_PROMPT, SINGLE_FACT_PROMPT, analyst_prompt
from src.retriever import BM25Index, RetrievalError, SemanticIndex, reciprocal_rank_fusion, tokenize

MAX_REQUEST_BYTES = 3_300


def _error(message: str) -> dict:
    return {"status": "error", "claims": [], "missing_information": [], "error": message}


def _claim(chunk: dict, quote: str) -> dict:
    context = chunk.get("context", [])
    text = " ".join(quote.split())
    if context:
        text += " (" + " ".join(" ".join(s["quote"].split()) for s in context) + ")"
    return {"text": text, "sources": [source(chunk, quote), *context]}


def _ask(system: str, payload: dict) -> dict:
    content = json.dumps(payload, ensure_ascii=False)
    if len((system + content).encode()) > MAX_REQUEST_BYTES:
        raise ValueError("Analysis exceeds the local input limit. No evidence was truncated.")
    schema = None
    if system.startswith((SINGLE_FACT_PROMPT, IDENTITY_PROMPT)):
        schema = {"type": "object", "required": ["passage_ids"], "additionalProperties": False,
                  "properties": {"passage_ids": {"type": "array", "items": {
                      "type": "integer", "enum": list(payload["passages"])}}}}
    reply = llm_service.generate_json(content, system_prompt=system, response_schema=schema)
    if not isinstance(reply, dict):
        raise ValueError("Invalid analyst response.")
    return reply


def _passages(chunks: list[dict]) -> dict:
    """Assign temporary IDs to contiguous evidence. Keep tables together."""
    pairs = ((chunk, part) for chunk in chunks for part in chunk["parts"])
    return dict(enumerate(pairs, 1))


def _conflict(question: str, missing: object) -> bool:
    """A selected answer cannot also mark the entire question missing."""
    def normalize(text: str) -> str:
        return " ".join(text.casefold().split()).strip(" ?.!")
    return bool(question and isinstance(missing, list) and any(
        isinstance(item, str) and normalize(item) == normalize(question) for item in missing
    ))


def _select(system: str, payload: dict, warnings: list, *, overview: bool = False,
            trace: dict | None = None) -> dict:
    """One bounded retry on bad local IDs or a contradictory single-item response."""
    single_fact = system in (SINGLE_FACT_PROMPT, IDENTITY_PROMPT)

    def request(prompt: str, data: dict, reason: str) -> dict:
        attempt = {"attempt": reason, "selection_status": "request failed"}
        if trace is not None:
            trace["attempts"].append(attempt)
        response = _ask(prompt, data)
        ids = response.get("passage_ids")
        # JSON object keys arrive as strings. Accept only verbatim keys of this request.
        if single_fact and isinstance(ids, list):
            keys = {str(i): i for i in data["passages"]}
            if all(type(i) in (str, int) and str(i) in keys for i in ids):
                if trace is not None and any(isinstance(i, str) for i in ids):
                    attempt["original_ids"] = ids
                ids = [keys[str(i)] for i in ids]
                response = {**response, "passage_ids": ids}
        # The single-fact contract encodes abstention as an empty selection.
        # Never overwrite an explicit missing item, even on a retry.
        if (single_fact and isinstance(ids, list)
                and "missing_information" not in response):
            response = {**response, "missing_information": [] if ids else [data["question"]]}
        if trace is None:
            return response
        gaps = response.get("missing_information", [] if overview else None)
        attempt.update(passage_ids=ids, missing_information=gaps)
        if not isinstance(ids, list) or not isinstance(gaps, list):
            status = "legacy or malformed response"
        elif any(type(i) is not int or i not in data["passages"] for i in ids):
            status = "invalid passage IDs"
        elif ids and (_conflict(data.get("question", ""), gaps) or (single_fact and gaps)):
            status = "conflicting selection and missing question"
        elif ids:
            status = "partial selection" if gaps else "selected"
        else:
            status = "abstained" if gaps else "empty response"
        attempt["selection_status"] = status
        return response

    reply = request(system, payload, "original")
    ids = reply.get("passage_ids")
    if not overview and "passage_ids" not in reply:
        return reply
    valid = payload["passages"]
    invalid = (not isinstance(ids, list)
               or (overview and not 1 <= len(ids) <= 5)
               or any(type(i) is not int or i not in valid for i in ids))
    question = payload.get("question", "")
    conflict = ids and (_conflict(question, reply.get("missing_information")) or
                        (single_fact and reply.get("missing_information")))
    if ids == [] and question and reply.get("missing_information"):
        # A strong text match merits a second look, never an automatic answer.
        terms = {term for term in tokenize(question) if len(term) >= 4 and term.isalpha()}
        if system == SINGLE_FACT_PROMPT:
            terms.update(re.findall(r"\b(?:19|20)\d{2}\b", question))
        matches = [i for i, text in valid.items() if len(terms.intersection(tokenize(text))) >= 3]
        if matches:
            warnings.append("Rechecked an abstention against matching passages.")
            subset = {i: valid[i] for i in matches}
            checked = request(system + "\nReview these excerpts for explicit support. "
                           "If they only mention the topic, keep the question unanswered.",
                           {**payload, "passages": subset}, "abstention recheck")
            chosen = checked.get("passage_ids")
            # JSON object keys are strings. Accept exact echoed subset keys only.
            keys = {str(i): i for i in subset}
            if not isinstance(chosen, list) or any(
                type(i) not in (int, str) or str(i) not in keys for i in chosen
            ):
                raise ValueError("Invalid passage selection on recheck.")
            return {**checked, "passage_ids": [keys[str(i)] for i in chosen]}
    if invalid or conflict:
        warnings.append("Rechecked invalid passage IDs or conflicting answer status.")
        instruction = (f"\nCheck again. Only integer IDs 1 through {len(valid)} exist. "
                       "Do not mark an answered item missing. If unsupported select nothing.")
        return request(system + instruction, payload, "selection retry")
    return reply


def _label(chunk: dict, quote: str) -> str:
    if chunk["kind"] == "table":
        # Show row/column alignment to the model, retain original text for quotations.
        grid = [chunk["header"], *chunk["rows"]]
        quote = "\n".join(" | ".join("" if cell is None else str(cell) for cell in row)
                          for row in grid)
        for note in chunk["context"]:
            quote += "\n" + note["quote"]
    return f"Page {chunk['page_number']}: {quote}"


def _question(system: str, question: str, chunks: list[dict],
              warnings: list, previous: str = "", trace: dict | None = None) -> tuple[list, list]:
    passages = _passages(chunks)
    metric = single_measure(question)
    if metric or (re.match(r"how much (?:funding|capital)\b", question.strip(), re.I)
                  and not re.search(r"\b(?:and|or|versus|difference|change)\b", question, re.I)):
        system = SINGLE_FACT_PROMPT
    elif re.match(r"who (?:is|was|are|were)\b", question.strip(), re.I) and not re.search(
        r"\b(?:and|or)\b", question, re.I
    ):
        system = IDENTITY_PROMPT
    focused = focus(question, passages, metric)
    passages = dict(enumerate(focused.values(), 1))
    evidence = {key: table_cell(question, metric, chunk) + _label(chunk, part)
                for key, (chunk, part) in passages.items()}
    payload = {"question": question, "passages": evidence}
    if previous:
        payload["previous_question_for_context_only"] = previous
    if trace is not None:
        trace["retrieved_passage_count"] = sum(len(chunk["parts"]) for chunk in chunks)
        trace["passages"] = {i: source(chunk, part) for i, (chunk, part) in passages.items()}
    reply = _select(system, payload, warnings, trace=trace)
    selections = reply.get("passage_ids", reply.get("claims"))
    missing = reply.get("missing_information")
    if not isinstance(selections, list) or not isinstance(missing, list) or not (selections or missing):
        raise ValueError("Expected claims or missing information.")
    if not all(isinstance(item, str) and item.strip() for item in missing):
        raise ValueError("Invalid missing information.")

    if selections and (_conflict(question, missing) or (system in (SINGLE_FACT_PROMPT, IDENTITY_PROMPT) and missing)):
        raise ValueError("Conflicting selection after review: the same question was answered and marked missing.")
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
            match = next((m for part in chunk["parts"] if (m := re.search(pattern, part))), None)
            if match:
                # A row without its original labels can misrepresent a reporting period.
                excerpt = chunk["raw_text"] if chunk["kind"] == "table" else match.group()
                claims.append(_claim(chunk, excerpt))
                break
        else:
            raise ValueError("Cannot verify quotation in retrieved evidence.")
    if metric and claims:
        relevant = [c for c in claims if compatible(question, metric, c["text"])]
        if not relevant:
            raise ValueError("Selected evidence conflicts with the requested financial measure or period.")
        claims = relevant
    if re.search(r"\b(?:who (?:is|was|are|were)|whose|name|named)\b", question, re.I):
        # A role or a number alone cannot identify a named party.
        identified = [c for c in claims if _has_name(c["sources"][0]["quote"])]
        if len(identified) < len(claims):
            warnings.append("Withheld a selection without an explicit name.")
        claims = identified
    if claims and not missing:
        # Operands do not establish a difference. A percentage alone is not a cash amount.
        text = " ".join(c["text"] for c in claims)
        difference = re.search(r"\bdifference between\b", question, re.I)
        amount = re.search(r"\b(?:how much|how many|amount)\b", question, re.I)
        only_percent = "%" in text and not re.search(r"\d", re.sub(r"[\d.,]+\s*%", "", text))
        percentage = re.search(r"\b(?:what|which) percent(?:age)?\b", question, re.I)
        if ((percentage and not re.search(r"%|\bpercent(?:age)?\b", text, re.I))
                or (difference and not re.search(r"\b(?:difference|delta|gap)\b", text, re.I))
                or (amount and only_percent and not re.search(r"percent|%|rate", question, re.I))):
            missing = [question]
            warnings.append("Selected figures do not explicitly state the requested result.")
    if claims and any(item.casefold() not in question.casefold() for item in missing):
        raise ValueError("Missing item does not identify an unanswered part of the question.")
    return claims, missing if claims else [question]


def _has_name(quote: str) -> bool:
    """Conservative check for a proper name, beyond a sentence-initial capital."""
    for line in quote.splitlines():
        words = re.findall(r"\b[^\W\d_][\w'-]*", line)
        if any(w[0].isupper() and not w.isupper() for w in words[1:]):
            return True
        if re.search(r"\b(?:named|is|was|by|supplier:|lender:)\s+[A-Z]{2,}\b", line):
            return True
    return False


def _overview(system: str, chunks: list[dict], warnings: list,
              diagnostics: list | None = None) -> list:
    """Select across all batches without clipping individual passages."""
    claims = []
    passages = _passages(chunks)
    batch = {}

    def select() -> None:
        # Restart IDs within each request so the model only sees consecutive options.
        keys = list(batch)
        payload = {"passages": dict(enumerate(batch.values(), 1))}
        trace = None
        if diagnostics is not None:
            trace = {"attempts": [], "passages": {i: source(*passages[k]) for i, k in enumerate(keys, 1)},
                     "passage_to_claim": {}}
            diagnostics.append(trace)
        reply = _select(system, payload, warnings, overview=True, trace=trace)
        ids = reply.get("passage_ids")
        if not isinstance(ids, list) or not 1 <= len(ids) <= 5 or any(
            type(key) is not int or not 1 <= key <= len(keys) for key in ids
        ):
            raise ValueError("Invalid passage selection.")
        for key in dict.fromkeys(ids):
            claims.append(_claim(*passages[keys[key - 1]]))
            if trace is not None:
                trace["passage_to_claim"][key] = len(claims)

    for key, value in passages.items():
        passage = _label(*value)
        candidate = json.dumps({"passages": {**batch, key: passage}}, ensure_ascii=False)
        if batch and (len(batch) >= 8 or len((system + candidate).encode()) > MAX_REQUEST_BYTES):
            select()
            batch.clear()
        batch[key] = passage
    select()
    return claims


class PreparedEvidence:
    """One upload's evidence and lazy indexes. Owned by a session or a single call."""

    def __init__(self, document: dict, session_id: str | None):
        self.document = document
        self.original = chunk_document(document, session_id=session_id)
        if len({c["page_number"] for c in self.original}) != document["page_count"]:
            raise ChunkingError("Unreadable page. Check extraction before analysis.")
        self.warnings = []
        self.chunks = prepare_evidence(self.original, document["pages"], self.warnings)
        self.scope = {key: self.original[0][key] for key in ("session_id", "document_id")}
        self.semantic = self.lexical = None

    def indexes(self) -> tuple[SemanticIndex, BM25Index]:
        if self.semantic is None:
            self.semantic = SemanticIndex(self.chunks)
        if self.lexical is None:
            self.lexical = BM25Index(self.chunks)
        return self.semantic, self.lexical

    def clear(self) -> None:
        for index in (self.semantic, self.lexical):
            if index is not None:
                index.clear()
        self.semantic = self.lexical = None
        self.chunks = []
        self.original = []
        self.document = None


def analyze_document(document: dict, *, mode: str = "summary", question: str = "",
                     session_id: str | None = None, prepared: PreparedEvidence | None = None,
                     diagnostics: list | None = None) -> dict:
    """Reuse only the active upload's evidence. Standalone calls retain no indexes."""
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

    active = prepared
    try:
        if active is None:
            active = PreparedEvidence(document, session_id)
        elif active.document is not document or active.scope["session_id"] != session_id:
            raise RetrievalError("Prepared evidence belongs to another upload.")
        original, chunks, scope = active.original, active.chunks, active.scope
        warnings = active.warnings.copy()
        selected = set()
        searches, claims, missing = [], [], []
        if queries:
            semantic, lexical = active.indexes()
        for index, query in enumerate(queries):
            previous = queries[index - 1] if index and mode == "question" else ""
            follow_up = previous and re.search(r"\b(?:it|its|their|they|that)\b", query, re.I)
            search_text = f"{previous} {query}" if follow_up else query
            hits = reciprocal_rank_fusion(
                semantic.search(search_text, **scope, top_k=3),
                lexical.search(search_text, **scope, top_k=3), **scope, k=60, top_k=3,
            )
            if not hits:
                raise RetrievalError("No candidates returned. Evidence coverage unknown.")
            evidence = [hit["chunk"] for hit in hits]
            selected.update(c["chunk_id"] for c in evidence)
            searches.append({"query": search_text, "hits": [
                {"chunk_id": h["chunk"]["chunk_id"], "page_number": h["chunk"]["page_number"],
                 "rank": h["rank"], "semantic_rank": h["semantic_rank"], "bm25_rank": h["bm25_rank"]}
                for h in hits
            ]})
            if mode == "question":
                trace = None
                if diagnostics is not None:
                    trace = {"query": query, "hits": searches[-1]["hits"], "attempts": []}
                    diagnostics.append(trace)
                found, gaps = _question(system, query, evidence, warnings, previous, trace)
                claims.extend(c for c in found if c not in claims)
                missing.extend(gaps)
        if mode != "question":
            evidence = [c for c in chunks if not queries or c["chunk_id"] in selected]
            selected.update(c["chunk_id"] for c in evidence)
            claims = _overview(system, evidence, warnings, diagnostics)
    except (ChunkingError, RetrievalError) as exc:
        if prepared is not None:
            raise
        return _error(f"Retrieval failed: {exc}")
    except (llm_service.LLMError, ValueError) as exc:
        return _error(str(exc))
    finally:
        if prepared is None and active is not None:
            active.clear()

    status = "answered" if not missing else "partial_answer" if claims else "insufficient_information"
    limited = any(len(search["hits"]) < len(chunks) for search in searches)
    if limited:
        warnings.append("Search covered selected chunks only. Missing evidence does not establish "
                        "absence from the document.")
    context = {s["chunk_id"] for c in chunks if c["chunk_id"] in selected for s in c.get("context", [])}
    included = selected | context
    return {
        "status": status, "claims": claims, "missing_information": missing,
        "retrieval": {**scope, "searches": searches, "total_chunks": len(original),
                      "context_ids": sorted(context),
                      "selected_ids": [c["chunk_id"] for c in original if c["chunk_id"] in included]},
        "warnings": warnings,
    }
