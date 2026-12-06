"""Page-bounded chunking strategies that preserve offsets into source page text."""

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Iterable

import numpy as np

from rag.ingestion.pdf_loader import Page


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    start: int
    end: int
    strategy: str
    text: str


def fixed_spans(text: str, size: int = 200, overlap: int = 40) -> list[tuple[int, int]]:
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be non-negative and smaller than size")

    words = [match.span() for match in re.finditer(r"\S+", text)]
    step = size - overlap
    spans = []
    for i in range(0, len(words), step):
        window = words[i : i + size]
        spans.append((window[0][0], window[-1][1]))
        if i + size >= len(words):
            break
    return spans


SEPS = ["\n\n", "\n", ". ", " "]


def _split(text: str, lo: int, hi: int, seps: list[str], max_chars: int) -> list[tuple[int, int]]:
    if hi - lo <= max_chars:
        return [(lo, hi)]
    if not seps:
        return [(i, min(i + max_chars, hi)) for i in range(lo, hi, max_chars)]

    sep, rest, parts, pos = seps[0], seps[1:], [], lo
    while (j := text.find(sep, pos, hi)) != -1:
        parts.append((pos, j + len(sep)))
        pos = j + len(sep)
    parts.append((pos, hi))
    if len(parts) == 1:
        return _split(text, lo, hi, rest, max_chars)
    return [span for a, b in parts for span in _split(text, a, b, rest, max_chars)]


def recursive_spans(text: str, max_chars: int = 1000) -> list[tuple[int, int]]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    pieces = [
        (a, b)
        for a, b in _split(text, 0, len(text), SEPS, max_chars)
        if text[a:b].strip()
    ]
    spans = []
    for a, b in pieces:
        if spans and b - spans[-1][0] <= max_chars:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return spans


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")
EMB_MODEL = "BAAI/bge-small-en-v1.5"
_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(EMB_MODEL)
    return _model


def get_embedding_model():
    return _get_model()


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, pos = [], 0
    for match in _SENT.finditer(text):
        spans.append((pos, match.start()))
        pos = match.end()
    spans.append((pos, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def _enforce_max_chars(
    text: str, spans: list[tuple[int, int]], max_chars: int
) -> list[tuple[int, int]]:
    bounded = []
    for start, end in spans:
        while end - start > max_chars:
            cut = start + max_chars
            for pos in range(cut - 1, start, -1):
                if text[pos].isspace():
                    cut = pos + 1
                    break
            bounded.append((start, cut))
            start = cut
        if start < end:
            bounded.append((start, end))
    return bounded


def semantic_spans(
    text: str, percentile: int = 25, min_chars: int = 250, max_chars: int = 1200
) -> list[tuple[int, int]]:
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100")
    if min_chars <= 0 or max_chars <= 0 or min_chars > max_chars:
        raise ValueError(
            "min_chars and max_chars must be positive and min_chars <= max_chars"
        )

    sentences = _sentence_spans(text)
    if len(sentences) < 3:
        spans = [(sentences[0][0], sentences[-1][1])] if sentences else []
        return _enforce_max_chars(text, spans, max_chars)

    embeddings = _get_model().encode(
        [text[a:b].replace("\n", " ") for a, b in sentences],
        normalize_embeddings=True,
        batch_size=64,
    )
    similarities = (embeddings[:-1] * embeddings[1:]).sum(1)
    threshold = np.percentile(similarities, percentile)
    spans, start = [], sentences[0][0]
    for i in range(len(sentences) - 1):
        end = sentences[i][1]
        if (similarities[i] < threshold and end - start >= min_chars) or (
            sentences[i + 1][1] - start > max_chars
        ):
            spans.append((start, end))
            start = sentences[i + 1][0]
    spans.append((start, sentences[-1][1]))
    return _enforce_max_chars(text, spans, max_chars)


CHUNKERS = {
    "fixed": fixed_spans,
    "recursive": recursive_spans,
    "semantic": semantic_spans,
}

MIN_CHARS = 60


def chunk_pages(pages: Iterable[Page], strategy: str, **kw) -> list[Chunk]:
    try:
        chunker = CHUNKERS[strategy]
    except KeyError as exc:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}") from exc

    chunks = []
    for page in pages:
        for i, (start, end) in enumerate(chunker(page.text, **kw)):
            chunk_text = page.text[start:end].strip()
            if len(chunk_text) >= MIN_CHARS:
                chunks.append(
                    Chunk(
                        f"{page.doc_id}:p{page.page}:{strategy}:{i}",
                        page.doc_id,
                        page.page,
                        start,
                        end,
                        strategy,
                        chunk_text,
                    )
                )
    return chunks


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from rag.ingestion.pdf_loader import load_pdf

    pages = [
        page
        for pdf in sorted(Path("data/raw_pdfs").glob("*.pdf"))
        for page in load_pdf(pdf)
    ]
    page_text = {(page.doc_id, page.page): page.text for page in pages}
    print(f"{len(pages)} pages")
    for strategy in CHUNKERS:
        chunks = chunk_pages(pages, strategy)
        for chunk in chunks:
            assert (
                page_text[(chunk.doc_id, chunk.page)][chunk.start : chunk.end].strip()
                == chunk.text
                and chunk.text
            )
        lengths = [len(chunk.text) for chunk in chunks]
        if lengths:
            print(
                f"{strategy:10} n={len(chunks):5}  chars "
                f"mean={mean(lengths):6.0f} median={median(lengths):6.0f} "
                f"min={min(lengths):5} max={max(lengths):5}"
            )
        else:
            print(f"{strategy:10} n=    0")
