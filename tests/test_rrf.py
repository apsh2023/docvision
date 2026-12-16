"""Rank fusion needs no model or external reference answers."""

import pytest

from src.retriever import RetrievalError, reciprocal_rank_fusion


SCOPE = {"session_id": "session", "document_id": "doc"}


def hit(key, rank, **metadata):
    chunk = {**SCOPE, "chunk_id": key, "page_number": 2, "start_offset": 0,
             "raw_text": "SEK  12", "rows": [["SEK", "12"]], **metadata}
    return {"rank": rank, "score": 999, "chunk": chunk}


def test_fuse_before_limiting_and_preserve_both_ranks():
    semantic = [hit("a", 1), hit("b", 2)]
    lexical = [hit("c", 1), hit("d", 2), hit("b", 3)]
    result, = reciprocal_rank_fusion(semantic, lexical, **SCOPE, k=10, top_k=1)
    assert result == {"rank": 1, "score": pytest.approx(1/12 + 1/13),
                      "semantic_rank": 2, "bm25_rank": 3, "chunk": semantic[1]["chunk"]}
    result["chunk"]["rows"][0].clear()
    assert semantic[1] == lexical[2] | {"rank": 2} == hit("b", 2)


def test_best_rank_counts_once_per_list():
    repeated = [hit("x", 3), hit("x", 1), hit("x", 2)]
    result, = reciprocal_rank_fusion(repeated, [hit("x", 1)], **SCOPE)
    assert result["score"] == pytest.approx(2/61)


def test_equal_scores_follow_source_order_then_id():
    a = [hit("z", 1, page_number=1), hit("d", 2, start_offset=9), hit("b", 3), hit("a", 3)]
    b = [hit("z", 2, page_number=1), hit("d", 1, start_offset=9)]
    for left, right in [(a, b), (b, a)]:
        results = reciprocal_rank_fusion(left, right, **SCOPE, top_k=4)
        assert [r["chunk"]["chunk_id"] for r in results] == ["z", "d", "a", "b"]
        assert [r["rank"] for r in results] == [1, 2, 3, 4]
    later = hit("a", 1, start_offset=9)
    first, _ = reciprocal_rank_fusion([later], [hit("z", 1)], **SCOPE)
    assert first["chunk"]["chunk_id"] == "z"


def test_empty_and_single_lists():
    assert reciprocal_rank_fusion([], [], **SCOPE) == []
    result, = reciprocal_rank_fusion([], [hit("x", 1)], **SCOPE)
    assert result["semantic_rank"] is None
    assert result["score"] == pytest.approx(1/61)


@pytest.mark.parametrize("bad", [
    None, [{}], [hit("", 1)], [hit("x", 0)], [hit("x", True)],
    [hit("x", 1, page_number=9)], [hit("y", 1, session_id="other")],
    [hit("y", 1, document_id="other")],
])
def test_reject_invalid_or_conflicting_sources(bad):
    with pytest.raises(RetrievalError):
        reciprocal_rank_fusion([hit("x", 1)], bad, **SCOPE)


@pytest.mark.parametrize("option", ["k", "top_k"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_positive_integer_options(option, value):
    with pytest.raises(RetrievalError):
        reciprocal_rank_fusion([], [], **SCOPE, **{option: value})
