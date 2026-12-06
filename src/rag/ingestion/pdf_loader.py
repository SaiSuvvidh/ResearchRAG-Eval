"""Extract page-level text from PDFs while preserving citation page numbers."""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class Page:
    doc_id: str
    page: int
    text: str


def _clean(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def load_pdf(path: str | Path) -> list[Page]:
    path = Path(path)
    pages = []
    with pymupdf.open(path) as doc:
        for i, pdf_page in enumerate(doc):
            text = _clean(pdf_page.get_text("text", sort=True))
            if text:
                pages.append(Page(path.stem, i + 1, text))
    return pages


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for pdf in sorted(Path("data/raw_pdfs").glob("*.pdf")):
        pages = load_pdf(pdf)
        if pages:
            print(f"{pdf.name:28} {len(pages):3} pages | {pages[0].text[:80]!r}")
        else:
            print(f"{pdf.name}: EMPTY")
