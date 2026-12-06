"""Dense, sparse, and hybrid search over persisted page-level chunk indexes."""

import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from rag.chunking.chunkers import (
    CHUNKERS,
    EMB_MODEL,
    Chunk,
    chunk_pages,
    get_embedding_model,
)
from rag.ingestion.pdf_loader import load_pdf

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
INDEX_DIR = Path("indexes")
_enc = None


def encoder():
    global _enc
    if _enc is None:
        _enc = get_embedding_model()
        _enc.max_seq_length = 512
    return _enc


def tok(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build(strategy: str) -> None:
    if strategy not in CHUNKERS:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")

    pages = [
        page
        for pdf in sorted(Path("data/raw_pdfs").glob("*.pdf"))
        for page in load_pdf(pdf)
    ]
    chunks = chunk_pages(pages, strategy)
    if not chunks:
        raise ValueError(f"No chunks available for strategy {strategy!r}")

    embeddings = encoder().encode(
        [chunk.text for chunk in chunks],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    directory = INDEX_DIR / strategy
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "chunks.jsonl").write_text(
        "\n".join(json.dumps(asdict(chunk)) for chunk in chunks),
        encoding="utf-8",
    )
    np.save(directory / "emb.npy", embeddings)
    average_chars = np.mean([len(chunk.text) for chunk in chunks])
    print(
        f"built {strategy}: {len(chunks)} chunks, "
        f"mean chars {average_chars:.0f}, emb {embeddings.shape}"
    )


class Index:
    def __init__(self, strategy: str):
        if strategy not in CHUNKERS:
            raise ValueError(f"Unknown chunking strategy: {strategy!r}")
        directory = INDEX_DIR / strategy
        chunks_path = directory / "chunks.jsonl"
        embeddings_path = directory / "emb.npy"
        if not chunks_path.is_file() or not embeddings_path.is_file():
            raise FileNotFoundError(
                f"Index for {strategy!r} is missing; build it with "
                "'python -m rag.retrieval.retrievers build'"
            )

        self.chunks = [
            Chunk(**json.loads(line))
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
        ]
        embeddings = np.load(embeddings_path)
        if embeddings.ndim != 2 or len(embeddings) != len(self.chunks):
            raise ValueError(
                f"Invalid index for {strategy!r}: {len(self.chunks)} chunks but "
                f"embedding shape {embeddings.shape}"
            )
        if not self.chunks:
            raise ValueError(f"Index for {strategy!r} contains no chunks")

        self.faiss = faiss.IndexFlatIP(embeddings.shape[1])
        self.faiss.add(np.asarray(embeddings, dtype="float32"))
        self.bm25 = BM25Okapi([tok(chunk.text) for chunk in self.chunks])

    def dense(self, query: str, k: int) -> list[tuple[int, float]]:
        if k <= 0:
            raise ValueError("k must be positive")
        query_vector = encoder().encode(
            [QUERY_PREFIX + query], normalize_embeddings=True
        )
        query_vector = np.asarray(query_vector, dtype="float32")
        scores, indices = self.faiss.search(query_vector, min(k, len(self.chunks)))
        return [
            (int(index), float(score))
            for index, score in zip(indices[0], scores[0])
            if index >= 0
        ]

    def sparse(self, query: str, k: int) -> list[tuple[int, float]]:
        if k <= 0:
            raise ValueError("k must be positive")
        scores = self.bm25.get_scores(tok(query))
        order = np.argsort(-scores)[: min(k, len(self.chunks))]
        return [(int(index), float(scores[index])) for index in order]

    def hybrid(
        self, query: str, k: int, pool: int = 50, rrf_k: int = 60
    ) -> list[tuple[int, float]]:
        if k <= 0 or pool <= 0:
            raise ValueError("k and pool must be positive")
        if rrf_k < 0:
            raise ValueError("rrf_k must be non-negative")

        fused: dict[int, float] = {}
        for ranked in (self.dense(query, pool), self.sparse(query, pool)):
            for rank, (index, _) in enumerate(ranked):
                fused[index] = fused.get(index, 0.0) + 1.0 / (rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda item: -item[1])[:k]

    def search(
        self, query: str, k: int = 10, mode: str = "hybrid"
    ) -> list[tuple[Chunk, float]]:
        searchers = {
            "dense": self.dense,
            "sparse": self.sparse,
            "hybrid": self.hybrid,
        }
        try:
            hits = searchers[mode](query, k)
        except KeyError as exc:
            raise ValueError(f"Unknown retrieval mode: {mode!r}") from exc
        return [(self.chunks[index], score) for index, score in hits]


def main(args: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if not args:
        raise SystemExit(
            "Usage: python -m rag.retrieval.retrievers build | <query>"
        )
    if args[0] == "build":
        for strategy in CHUNKERS:
            build(strategy)
        return

    query = " ".join(args)
    index = Index("recursive")
    for mode in ("dense", "sparse", "hybrid"):
        print(f"\n== {mode}")
        for chunk, score in index.search(query, 3, mode):
            print(
                f"  {score:.3f}  {chunk.doc_id} p{chunk.page}  "
                f"{chunk.text[:90]!r}"
            )


if __name__ == "__main__":
    main(sys.argv[1:])
