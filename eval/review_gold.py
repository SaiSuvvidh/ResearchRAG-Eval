"""Interactively verify candidate questions and write the reviewed gold dataset."""

import json
import sys
from pathlib import Path

from rag.ingestion.pdf_loader import load_pdf

CAND, DEC, GOLD = (
    Path(f"eval/datasets/{name}.jsonl")
    for name in ("gold_candidates", "gold_decisions", "gold")
)
RULES = """KEEP only if ALL hold:
  1. The question stands alone (names its method/concept, no 'this paper').
  2. The evidence really answers it, and the reference answer is correct.
  3. No other paper in the library would answer it equally well. Drop generic ones ('What is BERT?'):
     the gold label would count a correct passage from another paper as a miss, which unfairly lowers recall."""


def read(path: Path) -> dict:
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            records[record["id"]] = record
    return records


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    candidates = {
        key: record
        for key, record in read(CAND).items()
        if record.get("status") == "ok"
    }
    decisions, texts = read(DEC), {}
    todo = [key for key in candidates if key not in decisions]
    print(RULES, f"\n\n{len(decisions)} reviewed, {len(todo)} to go.")
    for number, qid in enumerate(todo, 1):
        candidate = candidates[qid]
        doc_id = candidate["doc_id"]
        if doc_id not in texts:
            pages = load_pdf(Path("data/raw_pdfs") / f"{doc_id}.pdf")
            texts[doc_id] = {page.page: page.text for page in pages}
        text = texts[doc_id][candidate["page"]]
        start, end = candidate["ev"]
        print(f"\n{'=' * 78}\n[{number}/{len(todo)}] {doc_id} p{candidate['page']}  ({candidate['qtype']})")
        print(
            f"CONTEXT: ...{text[max(0, start - 250):start]}>>>"
            f"{text[start:end]}<<<{text[end:end + 250]}..."
        )
        print(f"\nQUESTION: {candidate['question']}\nANSWER:   {candidate['answer']}")
        while True:
            choice = input("\n[k]eep  [d]rop  [e]dit question  [q]uit > ").strip().lower()
            if choice in ("k", "d", "e", "q"):
                break
        if choice == "q":
            break
        record = {
            "id": qid,
            "decision": "drop" if choice == "d" else "keep",
            "question": candidate["question"],
        }
        if choice == "e":
            record["question"] = (
                input("New question: ").strip() or candidate["question"]
            )
            record["edited"] = True
        with DEC.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
        decisions[qid] = record

    kept = [
        {
            **candidates[key],
            "question": decision["question"],
            "edited": decision.get("edited", False),
        }
        for key, decision in decisions.items()
        if key in candidates and decision["decision"] == "keep"
    ]
    GOLD.parent.mkdir(parents=True, exist_ok=True)
    GOLD.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in kept),
        encoding="utf-8",
    )
    print(
        f"\ngold.jsonl: {len(kept)} questions over "
        f"{len({record['doc_id'] for record in kept})} papers; "
        f"{len(decisions)} reviewed"
    )


if __name__ == "__main__":
    main()
