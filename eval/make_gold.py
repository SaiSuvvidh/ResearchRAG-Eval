"""Draft and validate passage-grounded gold-QA candidates using Gemini."""

import json
import math
import random
import re
import sys
import time
import unicodedata
import urllib.error
from collections import Counter
from pathlib import Path

from rag.chunking.chunkers import _sentence_spans
from rag.generation.gemini import generate
from rag.ingestion.pdf_loader import load_pdf

TARGET, SEED, SLEEP = 180, 42, 6.5
OUT = Path("eval/datasets/gold_candidates.jsonl")
SCHEMA = {
    "type": "OBJECT",
    "properties": {
        key: {"type": "BOOLEAN" if key == "skip" else "STRING"}
        for key in ("skip", "question", "answer", "evidence", "qtype")
    },
    "required": ["skip", "question", "answer", "evidence", "qtype"],
}
PROMPT = """You are building an evaluation set for a retrieval system over a library of about 24 research papers on information retrieval and retrieval-augmented generation. Below is one passage from one paper.

Write ONE question that this passage answers.
Rules:
1. Self-contained: name the method, model or concept explicitly. Never say "this paper", "the authors", "the passage", "the text" or "the study". A reader who sees only the question, with no passage, must understand what it is about.
2. Paraphrase: do not copy distinctive phrases from the passage; use different wording where natural.
3. The answer must be fully contained in the passage.
4. "evidence": copy VERBATIM, character for character, the 1 to 3 consecutive sentences from the passage that contain the answer.
5. "answer": 1 to 3 sentences, grounded only in the passage.
6. "qtype": one of factoid, numeric, explanation, comparison.
7. If the passage has no answerable factual content (references, table fragments, boilerplate, author lists), return skip=true and empty strings.

PASSAGE:
{passage}"""

BAD_Q = re.compile(
    r"\b(this paper|the paper|the authors?|the passage|the text|the study|this work|the excerpt)\b",
    re.I,
)
REFLIKE = re.compile(r"arXiv|et al\.|pp\.|Proceedings|\b(?:19|20)\d{2}\b")
def windows(text: str, lo: int = 500, hi: int = 1100) -> list[tuple[int, int]]:
    if lo <= 0 or hi < lo:
        raise ValueError("window bounds must satisfy 0 < lo <= hi")
    sentences, spans, i = _sentence_spans(text), [], 0
    while i < len(sentences):
        start, j = sentences[i][0], i
        while j + 1 < len(sentences) and sentences[j][1] - start < lo:
            j += 1
        if lo <= sentences[j][1] - start <= hi:
            spans.append((start, sentences[j][1]))
        i = j + 1
    return spans


def good(text: str) -> bool:
    letters = sum(char.isalpha() for char in text) / max(
        1, len(text.replace(" ", ""))
    )
    references = len(REFLIKE.findall(text)) / max(1, len(text)) * 1000
    return letters >= 0.7 and references <= 10


def _norm(text: str) -> tuple[str, list[int]]:
    normalized, offsets = [], []
    for index, char in enumerate(text):
        for value in unicodedata.normalize("NFKC", char).casefold():
            if value.isalnum():
                normalized.append(value)
                offsets.append(index)
    return "".join(normalized), offsets


def locate(text: str, evidence: str, lo: int, hi: int) -> tuple[int, int] | None:
    normalized_evidence, _ = _norm(evidence)
    normalized_text, offsets = _norm(text[lo:hi])
    position = normalized_text.find(normalized_evidence)
    if len(normalized_evidence) < 30 or position < 0:
        return None
    return (
        lo + offsets[position],
        lo + offsets[position + len(normalized_evidence) - 1] + 1,
    )


def load_done() -> dict:
    records = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            records[record["id"]] = record
    return records


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(SEED)
    pages = [
        page
        for pdf in sorted(Path("data/raw_pdfs").glob("*.pdf"))
        for page in load_pdf(pdf)
    ]
    candidates = []
    for page in pages:
        page_windows = [
            span
            for span in windows(page.text)
            if good(page.text[span[0] : span[1]])
        ]
        if page_windows:
            candidates.append((page, rng.choice(page_windows)))
    rng.shuffle(candidates)

    paper_count = len({page.doc_id for page in pages})
    if not paper_count:
        raise RuntimeError("No readable PDF pages found in data/raw_pdfs")
    cap = math.ceil(TARGET / paper_count) + 1
    records = load_done()
    candidates_by_id = {
        f"{page.doc_id}:p{page.page}:{span[0]}": (page, span)
        for page, span in candidates
    }

    # Keep every previously selected item in the resumed run even if a changed
    # sample cap would otherwise omit it. In particular, retry old failures.
    picked_ids = []
    for qid in records:
        if qid in candidates_by_id:
            picked_ids.append(qid)
    picked = [candidates_by_id[qid] for qid in picked_ids]
    included = set(picked_ids)
    per_paper = Counter(page.doc_id for page, _ in picked)
    for page, span in candidates:
        qid = f"{page.doc_id}:p{page.page}:{span[0]}"
        if qid in included:
            continue
        if per_paper[page.doc_id] < cap and len(picked) < TARGET:
            per_paper[page.doc_id] += 1
            picked.append((page, span))
            included.add(qid)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for number, (page, span) in enumerate(picked, 1):
        qid = f"{page.doc_id}:p{page.page}:{span[0]}"
        if qid in records and records[qid]["status"] not in ("error", "no_evidence"):
            continue
        record = {
            "id": qid,
            "doc_id": page.doc_id,
            "page": page.page,
            "passage": list(span),
        }
        try:
            result = generate(
                PROMPT.replace("{passage}", page.text[span[0] : span[1]]),
                SCHEMA,
                temperature=0.3,
            )
            if result["skip"] or not result["question"].strip():
                record["status"] = "skip"
            elif BAD_Q.search(result["question"]):
                record["status"] = "bad_phrasing"
            elif (
                evidence_span := locate(
                    page.text, result["evidence"], *span
                )
            ) is None:
                record["status"] = "no_evidence"
                record["raw_evidence"] = result["evidence"]
            else:
                record.update(
                    {
                        "status": "ok",
                        "question": result["question"].strip(),
                        "answer": result["answer"].strip(),
                        "evidence": page.text[evidence_span[0] : evidence_span[1]],
                        "ev": list(evidence_span),
                        "qtype": result["qtype"],
                    }
                )
        except (
            RuntimeError,
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
        ) as error:
            record["status"] = "error"
            print("  ", str(error)[:150])
        records[qid] = record
        with OUT.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[{number}/{len(picked)}] {page.doc_id} p{page.page}: {record['status']}")
        time.sleep(SLEEP)

    ids = {f"{page.doc_id}:p{page.page}:{span[0]}" for page, span in picked}
    print(
        "\nSUMMARY",
        dict(Counter(records[qid]["status"] for qid in ids if qid in records)),
    )
    print(
        "ok per paper:",
        dict(
            Counter(
                records[qid]["doc_id"]
                for qid in ids
                if records.get(qid, {}).get("status") == "ok"
            )
        ),
    )


if __name__ == "__main__":
    main()
