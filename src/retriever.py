"""Document-scoped semantic retrieval. No global cache or persistent storage."""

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


class SemanticIndex:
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
        self._model = settings.OLLAMA_EMBEDDING_MODEL
        batches = []
        for start in range(0, len(chunks), 16):
            texts = ["search_document: " + c["text"] for c in self._chunks[start:start + 16]]
            batches.append(_embed(texts, self._model))
        self._vectors = np.vstack(batches)

    def search(self, query: str, *, session_id: str, document_id: str, top_k: int = 3) -> list[dict]:
        """Rank evidence within the active upload. Scores do not establish support."""
        if not self._chunks:
            raise RetrievalError("This index has been cleared.")
        first = self._chunks[0]
        if session_id != first["session_id"] or document_id != first["document_id"]:
            raise RetrievalError("Index belongs to another document or session.")
        if not isinstance(query, str) or not query.strip():
            raise RetrievalError("A non-empty query is required.")
        if type(top_k) is not int or top_k < 1:
            raise RetrievalError("top_k must be a positive integer.")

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
