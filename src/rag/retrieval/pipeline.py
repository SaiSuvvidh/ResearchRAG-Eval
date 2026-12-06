"""Shared retrieval-then-rerank pipeline with per-stage latency measurements."""

import sys
import time
from typing import TypedDict

from rag.chunking.chunkers import Chunk
from rag.rerank.cross_encoder import rerank
from rag.retrieval.retrievers import Index


class RetrievalTimings(TypedDict):
    retrieve_ms: float
    rerank_ms: float


def retrieve(
    index: Index,
    q: str,
    mode: str = "hybrid",
    use_rerank: bool = False,
    k: int = 10,
    pool: int = 30,
) -> tuple[list[tuple[Chunk, float]], RetrievalTimings]:
    if k <= 0:
        raise ValueError("k must be positive")
    if pool <= 0:
        raise ValueError("pool must be positive")

    t0 = time.perf_counter()
    hits = index.search(q, pool if use_rerank else k, mode)
    t1 = time.perf_counter()
    if use_rerank:
        hits = rerank(q, hits, k)
    t2 = time.perf_counter()
    return hits, {
        "retrieve_ms": (t1 - t0) * 1e3,
        "rerank_ms": (t2 - t1) * 1e3,
    }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        raise SystemExit(
            'Usage: python -m rag.retrieval.pipeline "<query>"'
        )

    query = " ".join(sys.argv[1:])
    index = Index("recursive")
    retrieve(index, query, "hybrid", True)
    for use_rerank in (False, True):
        hits, timings = retrieve(index, query, "hybrid", use_rerank, k=3)
        print(
            f"\n== hybrid rerank={use_rerank}  "
            f"retrieve={timings['retrieve_ms']:.0f}ms "
            f"rerank={timings['rerank_ms']:.0f}ms"
        )
        for chunk, score in hits:
            print(
                f"  {score:7.3f}  {chunk.doc_id} p{chunk.page}  "
                f"{chunk.text[:90]!r}"
            )
