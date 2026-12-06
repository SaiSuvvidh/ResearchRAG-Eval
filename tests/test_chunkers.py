from rag.chunking.chunkers import MIN_CHARS, chunk_pages
from rag.ingestion.pdf_loader import Page

TEXT = " ".join(
    f"Sentence number {i} talks about retrieval and ranking." for i in range(400)
)


def test_offsets_and_min_chars():
    for strategy in ("fixed", "recursive"):
        chunks = chunk_pages([Page("d", 1, TEXT)], strategy)
        assert chunks
        for chunk in chunks:
            assert TEXT[chunk.start : chunk.end].strip() == chunk.text
            assert len(chunk.text) >= MIN_CHARS
