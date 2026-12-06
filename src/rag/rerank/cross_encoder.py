"""Cross-encoder reranking for a bounded set of first-stage retrieval results."""

from sentence_transformers import CrossEncoder

from rag.chunking.chunkers import Chunk

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_ce = None


def reranker() -> CrossEncoder:
    global _ce
    if _ce is None:
        _ce = CrossEncoder(RERANK_MODEL, max_length=512)
    return _ce


def rerank(
    query: str, hits: list[tuple[Chunk, float]], k: int
) -> list[tuple[Chunk, float]]:
    """Return top-k candidates rescored jointly with the query."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not hits:
        return []

    scores = reranker().predict(
        [(query, chunk.text) for chunk, _ in hits],
        batch_size=16,
    )
    ranked = sorted(
        ((chunk, float(score)) for (chunk, _), score in zip(hits, scores)),
        key=lambda item: -item[1],
    )
    return ranked[:k]
