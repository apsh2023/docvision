"""Manual local benchmark. Supply offline question and locator JSON on stdin."""

import json
import sys
from statistics import mean, median
from time import perf_counter

from src.chunking import chunk_document
from src.data_ingestion import ingest_pdf
from src.data_processing import process_document
from src.retriever import BM25Index, SemanticIndex, reciprocal_rank_fusion


def measure(chunks: list[dict], questions: list[str], depth: int) -> list:
    """Run each mode independently, with equal candidate depth and rotating order."""
    scope = {key: chunks[0][key] for key in ("session_id", "document_id")}
    semantic = SemanticIndex(chunks)
    lexical = BM25Index(chunks)
    results = []
    try:
        semantic.search("warm up", **scope)
        lexical.search("warm up", **scope)
        for question in questions:
            timings = [[], [], []]
            rankings = {}
            for trial in range(3):
                for step in range(3):
                    mode = (trial + step) % 3
                    start = perf_counter()
                    if mode != 1:
                        dense = semantic.search(question, **scope, top_k=depth)
                    if mode != 0:
                        sparse = lexical.search(question, **scope, top_k=depth)
                    if mode == 2:
                        hits = reciprocal_rank_fusion(
                            dense, sparse, **scope, k=60, top_k=depth
                        )
                    else:
                        hits = dense if mode == 0 else sparse
                    timings[mode].append((perf_counter() - start) * 1000)
                    ids = [hit["chunk"]["chunk_id"] for hit in hits]
                    if rankings.setdefault(mode, ids) != ids:
                        raise ValueError("Inconsistent rankings across trials.")
            results.append([(rankings[i], median(timings[i])) for i in range(3)])
    finally:
        semantic.clear()
        lexical.clear()
    return results


def main(cases: dict, depth: int | None = None) -> None:
    rows = []
    for name, labels in cases.items():
        document = process_document(ingest_pdf(f"data/samples/{name}.pdf"))
        chunks = chunk_document(document)
        limit = len(chunks) if depth is None else depth
        results = measure(chunks, [label[0] for label in labels], limit)
        for label, result in zip(labels, results, strict=True):
            question, page, kind = label
            # Require exactly one source chunk per locator, even on mixed pages.
            target, = [c["chunk_id"] for c in chunks
                       if c["page_number"] == page and c["kind"] == kind]
            row = [(ids.index(target) + 1 if target in ids else 0, ms) for ids, ms in result]
            rows.append(row)
            print(name, question, [rank for rank, _ in row], flush=True)

    print("mode, queries, top-1 hits, top-3 hits, MRR, mean ms, median ms")
    for mode, column in zip(("Semantic", "BM25", "Hybrid"), zip(*rows), strict=True):
        ranks, times = zip(*column)
        print(mode, len(ranks), ranks.count(1), sum(1 <= r <= 3 for r in ranks),
              mean(1 / r if r else 0 for r in ranks), mean(times), median(times))


if __name__ == "__main__":
    main(json.load(sys.stdin), int(sys.argv[1]) if len(sys.argv) > 1 else None)
