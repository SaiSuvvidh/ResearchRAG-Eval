"""Verify cited answer sentences with a local natural-language-inference model."""

import re
import sys
import time

import numpy as np

from rag.generation.answer import CITE, NO_ANSWER
from rag.chunking.chunkers import _sentence_spans

NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
THRESH = 0.5
WINDOW_SENTENCES = 2
_model_instance = None
_entailment_index = None
SENT = re.compile(r".+?[.!?](?:\s*\[\d+(?:\s*,\s*\d+)*\])*(?=\s|$)", re.S)


def split_sentences(text: str) -> list[tuple[str, list[int]]]:
    """Split answer text into sentence text and its citation numbers."""
    output = []
    for match in SENT.finditer(text.strip()):
        sentence = match.group(0)
        cited = [
            int(number)
            for citation_group in CITE.findall(sentence)
            for number in citation_group.split(",")
        ]
        clean = re.sub(r"\s+", " ", CITE.sub("", sentence)).strip()
        clean = re.sub(r"\s+([.!?])", r"\1", clean)
        if len(clean) > 3:
            output.append((clean, cited))
    return output


def _model():
    global _model_instance, _entailment_index
    if _model_instance is None:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(NLI_MODEL, max_length=512)
        labels = model.model.config.id2label
        entailment_index = next(
            (
                int(index)
                for index, label in labels.items()
                if label.lower().startswith("entail")
            ),
            None,
        )
        if entailment_index is None:
            raise ValueError(f"No entailment label found in {NLI_MODEL} config")
        _model_instance, _entailment_index = model, entailment_index
    return _model_instance, _entailment_index


def entail_probs(pairs: list[tuple[str, str]]) -> list[float]:
    if not pairs:
        return []
    model, entailment_index = _model()
    predictions = np.asarray(model.predict(pairs, batch_size=8), dtype=float)
    if predictions.ndim != 2 or not 0 <= entailment_index < predictions.shape[1]:
        raise ValueError(
            f"Unexpected NLI prediction shape: {predictions.shape}"
        )
    if not (
        predictions.min() >= 0
        and np.allclose(predictions.sum(axis=1), 1, atol=1e-3)
    ):
        shifted = predictions - predictions.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        predictions = exponentials / exponentials.sum(axis=1, keepdims=True)
    return [float(probability) for probability in predictions[:, entailment_index]]


def _premise_windows(text: str, source_number: int) -> list[dict]:
    spans = _sentence_spans(text)
    if not spans:
        return []
    windows = []
    for start_index in range(max(1, len(spans) - WINDOW_SENTENCES + 1)):
        end_index = min(start_index + WINDOW_SENTENCES - 1, len(spans) - 1)
        start, end = spans[start_index][0], spans[end_index][1]
        premise = text[start:end].strip()
        if premise:
            leading = len(text[start:end]) - len(text[start:end].lstrip())
            actual_start = start + leading
            windows.append(
                {
                    "source_numbers": [source_number],
                    "start": actual_start,
                    "end": actual_start + len(premise),
                    "text": premise,
                    "whole_source": premise == text.strip(),
                }
            )
    whole_source = text.strip()
    if whole_source and not any(window["text"] == whole_source for window in windows):
        start = text.index(whole_source)
        windows.append(
            {
                "source_numbers": [source_number],
                "start": start,
                "end": start + len(whole_source),
                "text": whole_source,
                "whole_source": True,
            }
        )
    return windows


def verify(result: dict) -> dict:
    """Check whether each cited answer sentence is entailed by its source text."""
    started = time.perf_counter()
    sources = {source["n"]: source["text"] for source in result["sources"]}
    rows = []
    no_answer = result.get("no_answer", result["answer"] == NO_ANSWER)
    sentences = [] if no_answer else split_sentences(result["answer"])
    for sentence, cited in sentences:
        valid = [number for number in dict.fromkeys(cited) if number in sources]
        row = {
            "sentence": sentence,
            "cited": cited,
            "valid_cited": valid,
            "entail_prob": None,
            "supported": False,
            "best_evidence": None,
        }
        if valid:
            candidates = [
                window
                for number in valid
                for window in _premise_windows(sources[number], number)
            ]
            if len(valid) > 1:
                combined = "\n".join(sources[number] for number in valid)
                candidates.extend(
                    {
                        **window,
                        "source_numbers": valid,
                        "combined": True,
                    }
                    for window in _premise_windows(combined, valid[0])
                )
            if candidates:
                probabilities = entail_probs(
                    [(candidate["text"], sentence) for candidate in candidates]
                )
                best_index = int(np.argmax(probabilities))
                probability = probabilities[best_index]
                row["entail_prob"] = probability
                row["supported"] = probability >= THRESH
                row["best_evidence"] = candidates[best_index]
        rows.append(row)

    n_sentences = len(rows)
    n_cited = sum(bool(row["valid_cited"]) for row in rows)
    n_supported = sum(row["supported"] for row in rows)
    return {
        "sentences": rows,
        "n_sentences": n_sentences,
        "n_cited": n_cited,
        "n_supported": n_supported,
        "citation_rate": n_cited / n_sentences if n_sentences else None,
        "citation_accuracy": n_supported / n_cited if n_cited else None,
        "grounded_rate": n_supported / n_sentences if n_sentences else None,
        "verify_ms": (time.perf_counter() - started) * 1e3,
    }


def main(args: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from rag.generation.answer import answer
    from rag.retrieval.retrievers import Index

    question = " ".join(args) or "How does Self-RAG decide when to retrieve passages?"
    result = answer(Index("recursive"), question)
    print(f"\nQ: {question}\nA: {result['answer']}\n")
    verification = verify(result)
    for sentence in verification["sentences"]:
        if sentence["entail_prob"] is None:
            verdict = "n/a (no valid citation)"
        else:
            status = "SUPPORTED" if sentence["supported"] else "NOT SUPPORTED"
            verdict = f"{status} p={sentence['entail_prob']:.2f}"
        print(
            f"  [{verdict}] cited={sentence['valid_cited']}  "
            f"{sentence['sentence'][:110]}"
        )
    summary = {
        key: round(value, 2) if isinstance(value, float) else value
        for key, value in verification.items()
        if key != "sentences"
    }
    print(summary)


if __name__ == "__main__":
    main(sys.argv[1:])
