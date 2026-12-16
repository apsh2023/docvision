"""Offline semantic retrieval tests with controlled vectors and HTTP responses."""

import json
from unittest.mock import Mock, patch

import pytest

from config import settings
from src import llm_service
from src.retriever import RetrievalError, SemanticIndex

SCOPE = {"document_id": "doc", "session_id": "session"}


def chunk(i):
    return {**SCOPE, "chunk_id": str(i), "text": f"section {i}", "page_number": i,
            "raw_text": f"section {i}\n", "rows": [[i]]}


def vector(x, y):
    return [x, y] + [0.0] * 766


@pytest.fixture
def embed():
    with patch("src.llm_service.embed_texts") as mock:
        yield mock


def test_cosine_ranking_and_index_reuse(embed):
    embed.side_effect = [
        [vector(30, 40), vector(1, 0), vector(-1, 0)],
        [vector(4, 0)], [vector(0, 7)],
    ]
    index = SemanticIndex([chunk(1), chunk(2), chunk(3)])
    hits = index.search("  profit  ", **SCOPE)
    assert [h["chunk"]["page_number"] for h in hits] == [2, 1, 3]
    assert [h["rank"] for h in hits] == [1, 2, 3]
    assert [h["score"] for h in hits] == pytest.approx([1, 0.6, -1])
    assert index.search("expenses", top_k=1, **SCOPE)[0]["chunk"] == chunk(1)
    assert embed.call_count == 3
    assert embed.call_args_list[0].args[0] == [f"search_document: section {i}" for i in (1, 2, 3)]
    assert embed.call_args_list[1].args[0] == ["search_query: profit"]
    assert all(c.kwargs["model"] == settings.OLLAMA_EMBEDDING_MODEL for c in embed.call_args_list)


def test_ties_metadata_and_clearing(embed):
    embed.side_effect = lambda texts, model: [vector(1, 0)] * len(texts)
    source = [chunk(1), chunk(2)]
    index = SemanticIndex(source)
    source[0]["rows"].clear()
    hits = index.search("test", **SCOPE)
    assert [h["chunk"] for h in hits] == [chunk(1), chunk(2)]
    hits[0]["chunk"]["rows"].clear()
    assert index.search("test", **SCOPE)[0]["chunk"] == chunk(1)
    index.clear()
    with pytest.raises(RetrievalError, match="cleared"):
        index.search("test", **SCOPE)
    assert embed.call_count == 3


def test_batched_index(embed):
    embed.side_effect = lambda texts, model: [vector(0, 1)] * len(texts)
    index = SemanticIndex([chunk(i) for i in range(1, 20)])
    assert [len(c.args[0]) for c in embed.call_args_list] == [16, 3]
    assert len(index.search("test", **SCOPE, top_k=50)) == 19


@pytest.mark.parametrize("chunks", [
    [], [{}], [chunk(1), chunk(1)], [dict(chunk(1), text=" ")],
    [chunk(1), dict(chunk(2), document_id="other")],
    [chunk(1), dict(chunk(2), session_id="other")],
])
def test_bad_index_inputs_never_reach_ollama(embed, chunks):
    with pytest.raises(RetrievalError):
        SemanticIndex(chunks)
    embed.assert_not_called()


@pytest.mark.parametrize("options", [
    {"session_id": "other"}, {"document_id": "other"}, {"query": " "},
    {"top_k": 0}, {"top_k": True}, {"top_k": 1.5},
])
def test_bad_search_never_embeds_query(embed, options):
    embed.return_value = [vector(1, 0)]
    index = SemanticIndex([chunk(1)])
    with pytest.raises(RetrievalError):
        index.search(**{**SCOPE, "query": "question", **options})
    embed.assert_called_once()


@pytest.mark.parametrize("vectors", [
    [], [[1, 2]], [vector(0, 0)], [vector(float("nan"), 1)],
    [vector(1, float("inf"))], [vector("invalid", 0)],
])
def test_invalid_vectors(embed, vectors):
    embed.return_value = vectors
    with pytest.raises(RetrievalError):
        SemanticIndex([chunk(1)])


def test_query_failure_is_not_an_empty_search(embed):
    embed.side_effect = [[vector(0, 1)], llm_service.LLMError("timed out")]
    index = SemanticIndex([chunk(1)])
    with pytest.raises(RetrievalError, match="timed out"):
        index.search("test", **SCOPE)


def response(data):
    reply = Mock(status=200)
    reply.read.return_value = json.dumps(data).encode()
    return reply


@patch("src.llm_service.HTTPConnection")
def test_local_embedding_payload(connection):
    client = connection.return_value
    model = settings.OLLAMA_EMBEDDING_MODEL
    client.getresponse.side_effect = [
        response({"models": [{"name": model}]}),
        response({"model": model, "embeddings": [vector(0, 1)]}),
    ]
    SemanticIndex([chunk(1)])
    request = client.request.call_args
    assert request.args == ("POST", "/api/embed")
    assert json.loads(request.kwargs["body"]) == {
        "model": model, "input": ["search_document: section 1"], "truncate": False,
    }
    client.close.assert_called_once()


@patch("src.llm_service.HTTPConnection")
def test_remote_model_blocked_before_sending_text(connection):
    client = connection.return_value
    client.getresponse.return_value = response({"models": [
        {"name": settings.OLLAMA_EMBEDDING_MODEL, "remote_host": "https://example.invalid"}
    ]})
    with pytest.raises(RetrievalError, match="unavailable"):
        SemanticIndex([chunk(1)])
    client.request.assert_called_once()
    assert client.request.call_args.kwargs["body"] is None
