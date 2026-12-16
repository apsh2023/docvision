"""Independent semantic and BM25 retrieval for one upload. No global cache or persistent storage."""

import math
import re
from collections import Counter
from copy import deepcopy

import numpy as np

from config import settings
from src import llm_service


class RetrievalError(ValueError):
    """Retrieval failed, so no conclusion about missing evidence can be drawn."""


def _embed(texts: list[str], model: str) -> np.ndarray:
    """Normalise each Nomic vector so a dot product gives cosine similarity."""
    try:
        vectors = llm_service.embed_texts(texts, model=model)
    except llm_service.LLMError as exc:
        raise RetrievalError(str(exc)) from exc
    try:
        matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RetrievalError("Malformed embedding data.") from exc
    if matrix.shape != (len(texts), 768) or not np.isfinite(matrix).all():
        raise RetrievalError("Expected one finite 768-dimensional vector per input.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise RetrievalError("Invalid embedding magnitude.")
    return matrix / norms


class _ChunkIndex:
    """Build once per active upload. Clear on replacement or session end."""

    def __init__(self, chunks: list[dict]):
        if not chunks:
            raise RetrievalError("No chunks to index.")
        seen = set()
        for chunk in chunks:
            if not isinstance(chunk, dict) or any(
                not isinstance(chunk.get(key), str) or not chunk[key].strip()
                for key in ("chunk_id", "session_id", "document_id", "text")
            ):
                raise RetrievalError("Invalid chunk identity or retrieval text.")
            if any(chunk[key] != chunks[0][key] for key in ("session_id", "document_id")):
                raise RetrievalError("Cannot mix documents or sessions.")
            if chunk["chunk_id"] in seen:
                raise RetrievalError("Duplicate chunk ID.")
            seen.add(chunk["chunk_id"])

        self._chunks = deepcopy(chunks)

    def _check_search(self, query: str, session_id: str, document_id: str, top_k: int) -> None:
        if not self._chunks:
            raise RetrievalError("This index has been cleared.")
        first = self._chunks[0]
        if session_id != first["session_id"] or document_id != first["document_id"]:
            raise RetrievalError("Index belongs to another document or session.")
        if not isinstance(query, str) or not query.strip():
            raise RetrievalError("A non-empty query is required.")
        if type(top_k) is not int or top_k < 1:
            raise RetrievalError("top_k must be a positive integer.")


class SemanticIndex(_ChunkIndex):
    """Rank chunks by cosine similarity using local Nomic embeddings."""

    def __init__(self, chunks: list[dict]):
        super().__init__(chunks)
        self._model = settings.OLLAMA_EMBEDDING_MODEL
        batches = []
        for start in range(0, len(chunks), 16):
            texts = ["search_document: " + c["text"] for c in self._chunks[start:start + 16]]
            batches.append(_embed(texts, self._model))
        self._vectors = np.vstack(batches)

    def search(self, query: str, *, session_id: str, document_id: str, top_k: int = 3) -> list[dict]:
        """Rank evidence within the active upload. Scores do not establish support."""
        self._check_search(query, session_id, document_id, top_k)
        vector = _embed(["search_query: " + query.strip()], self._model)[0]
        scores = np.clip(self._vectors @ vector, -1.0, 1.0)
        # Preserve source order on ties.
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            {"rank": rank, "score": float(scores[i]), "chunk": deepcopy(self._chunks[i])}
            for rank, i in enumerate(order, 1)
        ]

    def clear(self) -> None:
        """Release references to this upload's evidence and embedding matrix."""
        self._chunks.clear()
        self._vectors = None


# Keep decimal punctuation, grouped digits, signs and percentages. Spaces between
# adjacent year columns must not turn them into a single financial figure.
_TOKEN = re.compile(
    r"(?<!\d)[+-]?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3}(?!\d))+|\d+)(?:[.,]\d+)*(?:[ \t]*%)?"
    r"|[^\W\d_]\w*(?:[.&-]\w+)*|[$\u20ac\u00a3\u00a5\u20b9]"
)
_STOP_WORDS = frozenset(
    "a an and are as at be by did do does for from how in is it of on or the to was "
    "were what when where which who with".split()
)


def tokenize(text: str) -> list[str]:
    """Produce search tokens only. Original chunk text remains untouched."""
    text = text.translate(str.maketrans("\u2212\u2010\u2011", "---"))
    terms = []
    for match in _TOKEN.finditer(text):
        original = match.group()
        term = "".join(original.casefold().split())
        if term in _STOP_WORDS and not original.isupper():
            continue
        terms.append(term)
        # Match both the exact clause and searches for its individual words.
        if term.startswith("fy") and term[2:].isdigit():
            terms.append(term[2:])
        if "-" in term and term[0].isalpha():
            terms.extend(word for word in term.split("-") if word not in _STOP_WORDS)
    return terms


class BM25Index(_ChunkIndex):
    """Rank exact lexical matches using Okapi BM25 and positive IDF weights."""

    def __init__(self, chunks: list[dict]):
        super().__init__(chunks)
        self._counts = [Counter(tokenize(chunk["text"])) for chunk in self._chunks]
        self._lengths = [counts.total() for counts in self._counts]
        size = len(self._chunks)
        self._average = sum(self._lengths) / size
        frequencies = Counter(term for counts in self._counts for term in counts)
        self._idf = {
            term: math.log1p((size - df + 0.5) / (df + 0.5))
            for term, df in frequencies.items()
        }

    def search(self, query: str, *, session_id: str, document_id: str, top_k: int = 3) -> list[dict]:
        """Return positive matches only. Empty results indicate no keyword hits."""
        self._check_search(query, session_id, document_id, top_k)
        terms = [term for term in dict.fromkeys(tokenize(query)) if term in self._idf]
        if not terms:
            return []
        k1, b = 1.5, 0.75
        matches = []
        for i, counts in enumerate(self._counts):
            penalty = k1 * (1 - b + b * self._lengths[i] / self._average)
            score = sum(
                self._idf[term] * (k1 + 1) * counts[term] / (counts[term] + penalty)
                for term in terms if term in counts
            )
            if score > 0:
                matches.append((i, score))
        matches.sort(key=lambda hit: hit[1], reverse=True)
        return [
            {"rank": rank, "score": score, "chunk": deepcopy(self._chunks[i])}
            for rank, (i, score) in enumerate(matches[:top_k], 1)
        ]

    def clear(self) -> None:
        """Release document text and all derived lexical statistics."""
        self._chunks.clear()
        self._counts.clear()
        self._lengths.clear()
        self._idf.clear()
        self._average = 0.0


def reciprocal_rank_fusion(
    semantic: list[dict], bm25: list[dict], *, session_id: str, document_id: str,
    k: int = 60, top_k: int = 3,
) -> list[dict]:
    """Fuse one query's rankings within an upload. Each list contributes its best rank per ID."""
    if type(k) is not int or k < 1 or type(top_k) is not int or top_k < 1:
        raise RetrievalError("k and top_k must be positive integers.")
    if not all(isinstance(value, str) and value.strip() for value in (session_id, document_id)):
        raise RetrievalError("An active session and document are required.")

    candidates = {}
    for field, results in (("semantic_rank", semantic), ("bm25_rank", bm25)):
        if not isinstance(results, list):
            raise RetrievalError("Expected a ranked result list.")
        for hit in results:
            if not isinstance(hit, dict) or not isinstance(hit.get("chunk"), dict):
                raise RetrievalError("Invalid retrieval result.")
            chunk, rank = hit["chunk"], hit.get("rank")
            if chunk.get("session_id") != session_id or chunk.get("document_id") != document_id:
                raise RetrievalError("Result belongs to another document or session.")
            chunk_id = chunk.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id.strip() or type(rank) is not int or rank < 1:
                raise RetrievalError("Expected a chunk ID and a positive one-based rank.")
            if chunk_id not in candidates:
                candidates[chunk_id] = {"chunk": chunk, "semantic_rank": None, "bm25_rank": None}
            entry = candidates[chunk_id]
            if entry["chunk"] != chunk:
                raise RetrievalError("Conflicting source data for the same chunk ID.")
            if entry[field] is None or rank < entry[field]:
                entry[field] = rank

    for entry in candidates.values():
        entry["score"] = sum(
            1 / (k + rank) for rank in (entry["semantic_rank"], entry["bm25_rank"])
            if rank is not None
        )

    def sort_key(entry: dict) -> tuple:
        chunk = entry["chunk"]
        return (-entry["score"], chunk.get("page_number", 0),
                chunk.get("start_offset", 0), chunk["chunk_id"])

    ordered = sorted(candidates.values(), key=sort_key)
    return [
        {"rank": rank, **deepcopy(entry)}
        for rank, entry in enumerate(ordered[:top_k], 1)
    ]
