"""Retrieve evidence and generate cited answers with optional conversation context."""

import re
import sys
import time
from dataclasses import dataclass, field
from typing import TypedDict

from rag.generation.gemini import generate
from rag.retrieval.pipeline import retrieve
from rag.retrieval.retrievers import Index

NO_ANSWER = "I could not find this in the indexed papers."
CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

REWRITE_PROMPT = """Rewrite the user's latest question as a standalone search query for a library of research papers on information retrieval and retrieval-augmented generation. Resolve pronouns and references ("it", "that method", "the second one") using the conversation. Keep all technical terms and the specific paper or method under discussion. For follow-ups asking about variants or categories, carry over the distinguishing descriptions given in the prior answer, and include exact variant names when they are present. Do not replace specific details with a generic description or add unsupported details. Do not answer the question. Output only the query.

CONVERSATION:
{history}

LATEST QUESTION: {question}"""

ANSWER_PROMPT = """You answer questions about research papers using ONLY the numbered sources below.
Rules:
1. Use only information stated in the sources. Do not use outside knowledge.
2. Every sentence must end with the citation(s) of the source(s) that support it, written like [1] or [2][3]. Never cite a source that does not support the sentence.
3. Be concise: at most 5 sentences.
4. When asked about variants, name each variant exactly as the sources do and explain the distinction.
5. Preserve exact names of methods and variants when the sources provide them.
6. If the sources do not contain the answer, reply with exactly: I could not find this in the indexed papers.

SOURCES:
{sources}

QUESTION: {question}"""


def _answer_excerpt(text: str, limit: int = 300) -> str:
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head - 5
    return f"{text[:head]} ... {text[-tail:]}"


class Source(TypedDict):
    n: int
    doc_id: str
    page: int
    start: int
    end: int
    text: str


@dataclass
class Conversation:
    turns: list[tuple[str, str]] = field(default_factory=list)
    max_turns: int = 4

    def history(self) -> str:
        return "\n".join(
            f"User: {question}\nAssistant: {_answer_excerpt(answer)}"
            for question, answer in self.turns
        )

    def add(self, question: str, answer: str) -> None:
        if self.max_turns <= 0:
            raise ValueError("max_turns must be positive")
        self.turns = (self.turns + [(question, answer)])[-self.max_turns :]


def parse_citations(text: str, n_sources: int) -> tuple[set[int], list[int]]:
    used, invalid = set(), []
    for match in CITE.finditer(text):
        for citation in match.group(1).split(","):
            number = int(citation)
            if 1 <= number <= n_sources:
                used.add(number)
            else:
                invalid.append(number)
    return used, invalid


def answer(
    index: Index,
    question: str,
    conv: Conversation | None = None,
    k: int = 5,
    rewrite: bool = True,
    model: str | None = None,
    provider: str = "gemini",
) -> dict:
    if not question.strip():
        raise ValueError("question must not be empty")
    if k <= 0:
        raise ValueError("k must be positive")

    timings: dict[str, float] = {}
    query = question
    history = conv.history() if conv else ""
    started = time.perf_counter()
    if rewrite and history:
        rewritten = generate(
            REWRITE_PROMPT.format(history=history, question=question),
            temperature=0.0,
            model=model,
            provider=provider,
        ).strip().strip('"')
        if not rewritten:
            raise RuntimeError(f"{provider} returned an empty rewritten query")
        previous_answer = CITE.sub("", _answer_excerpt(conv.turns[-1][1])).strip()
        query = f"{rewritten} {previous_answer}".strip()
    timings["rewrite_ms"] = (time.perf_counter() - started) * 1e3

    hits, retrieval_timings = retrieve(
        index, query, "hybrid", True, k=k
    )
    timings.update(retrieval_timings)

    sources: list[Source] = [
        {
            "n": number,
            "doc_id": chunk.doc_id,
            "page": chunk.page,
            "start": chunk.start,
            "end": chunk.end,
            "text": chunk.text,
        }
        for number, (chunk, _) in enumerate(hits, 1)
    ]
    source_block = "\n\n".join(
        f"[{source['n']}] ({source['doc_id']}, page {source['page']})\n"
        f"{source['text']}"
        for source in sources
    )
    generation_started = time.perf_counter()
    text = generate(
        ANSWER_PROMPT.format(sources=source_block, question=query),
        temperature=0.0,
        model=model,
        provider=provider,
    ).strip()
    timings["generate_ms"] = (time.perf_counter() - generation_started) * 1e3
    timings["total_ms"] = sum(timings.values())

    used, invalid = parse_citations(text, len(sources))
    if conv is not None:
        conv.add(question, text)
    return {
        "question": question,
        "query_used": query,
        "answer": text,
        "no_answer": text == NO_ANSWER,
        "citations": [source for source in sources if source["n"] in used],
        "sources": sources,
        "invalid_citations": invalid,
        "latency_ms": timings,
    }


def show(result: dict) -> None:
    if result["query_used"] != result["question"]:
        print(f"[rewritten query] {result['query_used']}")
    print(f"\n{result['answer']}")
    for citation in result["citations"]:
        print(f"  [{citation['n']}] {citation['doc_id']} p{citation['page']}")
    if result["invalid_citations"]:
        print("  WARNING invalid citations:", result["invalid_citations"])
    print("  latency (ms):", {name: round(value) for name, value in result["latency_ms"].items()})


def main(args: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    index, conversation = Index("recursive"), Conversation()
    if args:
        show(answer(index, " ".join(args)))
        return

    while True:
        try:
            question = input("\nYou> ").strip()
        except EOFError:
            break
        if not question:
            break
        show(answer(index, question, conversation))


if __name__ == "__main__":
    main(sys.argv[1:])
