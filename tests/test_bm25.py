"""Independent lexical retrieval checks with no network or reference answers."""

from math import log
from unittest.mock import patch

import pytest

from src.retriever import BM25Index, RetrievalError, tokenize

SCOPE = {"document_id": "d", "session_id": "s"}


def chunk(i, text):
    return {**SCOPE, "chunk_id": str(i), "page_number": i, "text": text,
            "raw_text": text, "rows": [[text]]}


@pytest.mark.parametrize("text,expected", [
    ("SEK -1,234.50 million", ["sek", "-1,234.50", "million"]),
    ("EUR \u22127.25 %", ["eur", "-7.25%"]),
    ("2024 2025 FY2026", ["2024", "2025", "fy2026", "2026"]),
    ("2023-2024", ["2023", "2024"]),
    ("USD 12\u202f345,67", ["usd", "12345,67"]),
    ("$70 \u20ac3.75 \u00a35", ["$", "70", "\u20ac", "3.75", "\u00a3", "5"]),
    ("EBITDA BRK.B S&P", ["ebitda", "brk.b", "s&p"]),
    ("change-of-control", ["change-of-control", "change", "control"]),
    ("pre\u2011money", ["pre-money", "pre", "money"]),
    ("+8.50% 8.50 8", ["+8.50%", "8.50", "8"]),
])
def test_financial_tokens(text, expected):
    assert tokenize(text) == expected


def test_score_math_and_source_order():
    index = BM25Index([chunk(1, "cash cash"), chunk(2, "cash flow"), chunk(3, "net loss")])
    hits = index.search("CASH cash", **SCOPE)
    idf = log(1 + 1.5 / 2.5)
    assert [h["score"] for h in hits] == pytest.approx([idf * 5 / 3.5, idf])
    assert [h["rank"] for h in hits] == [1, 2]
    assert [h["chunk"]["page_number"] for h in hits] == [1, 2]


def test_shorter_passage_and_ties():
    index = BM25Index([chunk(1, "net debt ratio"), chunk(2, "debt"), chunk(3, "debt")])
    hits = index.search("debt", top_k=2, **SCOPE)
    assert [h["chunk"]["page_number"] for h in hits] == [2, 3]


@pytest.mark.parametrize("query,number", [("7%", 1), ("7", 2), ("-7", 3), ("7.5%", 4)])
def test_exact_financial_matches(query, number):
    index = BM25Index([chunk(i, text) for i, text in enumerate(["7%", "7", "-7", "7.5%"], 1)])
    hit, = index.search(query, **SCOPE)
    assert hit["chunk"]["page_number"] == number


def test_source_and_result_isolation():
    original = chunk(1, "Net income")
    with patch("src.llm_service.embed_texts") as embed:
        index = BM25Index([original])
        original["rows"].clear()
        result = index.search("income", **SCOPE)
        result[0]["chunk"]["rows"].clear()
        assert index.search("income", **SCOPE)[0]["chunk"] == chunk(1, "Net income")
        assert index.search("unrelated", **SCOPE) == []
        index.clear()
        with pytest.raises(RetrievalError, match="cleared"):
            index.search("income", **SCOPE)
        embed.assert_not_called()


@pytest.mark.parametrize("override", [
    {"session_id": "other"}, {"document_id": "other"}, {"top_k": 0},
    {"top_k": True}, {"query": " "},
])
def test_invalid_search(override):
    index = BM25Index([chunk(1, "dividends")])
    with pytest.raises(RetrievalError):
        index.search(**{**SCOPE, "query": "dividends", **override})


@pytest.mark.parametrize("other", [
    chunk(1, "duplicate"), dict(chunk(2, "mix"), document_id="other"),
    dict(chunk(2, "mix"), session_id="other"), {},
])
def test_invalid_collection(other):
    with pytest.raises(RetrievalError):
        BM25Index([chunk(1, "profit"), other])


def test_no_indexable_terms():
    assert BM25Index([chunk(1, "the and")]).search("bonds", **SCOPE) == []
