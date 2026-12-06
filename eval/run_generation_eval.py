"""Evaluate cited-answer quality on the reviewed gold set."""

import json
import os
import re
import sys
import time
from pathlib import Path

import mlflow
import numpy as np

from rag.generation.answer import NO_ANSWER, answer
from rag.generation.gemini import generate
from rag.retrieval.retrievers import Index
from rag.verification.nli import NLI_MODEL, THRESH, verify

GOLD_PATH = Path("eval/datasets/gold.jsonl")


def _model_slug(model: str | None, fallback: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.-]+", "-", model or fallback).strip("-")


GENERATOR_PROVIDER = os.getenv("GENERATOR_PROVIDER", "gemini").strip().lower()
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", GENERATOR_PROVIDER).strip().lower()


def _configured_model(provider: str, role: str) -> str:
    if provider == "gemini":
        variable = "GEMINI_MODEL" if role == "generator" else "JUDGE_MODEL"
    elif provider == "groq":
        variable = "GROQ_MODEL" if role == "generator" else "GROQ_JUDGE_MODEL"
    else:
        raise ValueError(f"Unsupported {role} provider: {provider}")
    model = os.getenv(variable, "").strip()
    if not model:
        raise RuntimeError(f"Set {variable} in .env")
    return model


GENERATOR_MODEL = _configured_model(GENERATOR_PROVIDER, "generator")
JUDGE_MODEL = _configured_model(JUDGE_PROVIDER, "judge")
OUTPUT_TAG = (
    f"{_model_slug(GENERATOR_PROVIDER, 'provider')}-"
    f"{_model_slug(GENERATOR_MODEL, 'generator')}__"
    f"{_model_slug(JUDGE_PROVIDER, 'provider')}-"
    f"{_model_slug(JUDGE_MODEL, 'judge')}"
)
RUNS_PATH = Path(f"results/generation_eval_{OUTPUT_TAG}_runs.jsonl")
FAILURES_PATH = Path(f"results/generation_eval_{OUTPUT_TAG}_failures.jsonl")
REPORT_PATH = Path(f"results/generation_eval_{OUTPUT_TAG}.json")
API_DELAY_SECONDS = 6.5
BOOTSTRAP_SAMPLES = 10_000
SEED = 42

JUDGE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "faithfulness": {
            "type": "INTEGER",
            "description": "How well every factual answer claim is supported by the supplied sources, from 1 to 5.",
        },
        "answer_relevance": {
            "type": "INTEGER",
            "description": "How directly and completely the answer addresses the question, from 1 to 5.",
        },
        "groundedness": {
            "type": "INTEGER",
            "description": "How well the answer avoids unsupported claims, from 1 to 5.",
        },
        "rationale": {
            "type": "STRING",
            "description": "Brief evidence-based reason for the scores.",
        },
    },
    "required": ["faithfulness", "answer_relevance", "groundedness", "rationale"],
}

JUDGE_PROMPT = """Score this research-paper QA answer using only the supplied question, answer, and retrieved sources.
Give each score as an integer from 1 (poor) to 5 (excellent). A score of 5 means the answer directly answers the question, every factual claim is supported by the sources, and no material unsupported claim is introduced. Use 1 for an answer that is irrelevant or mostly unsupported. Do not reward citations merely for being present; judge whether their source text supports the claims. Treat an exact no-answer response as faithful only when the sources do not answer the question.

QUESTION:
{question}

ANSWER:
{answer}

RETRIEVED SOURCES:
{sources}"""

METRIC_KEYS = (
    "evidence_in_context_rate",
    "citation_rate",
    "citation_accuracy",
    "grounded_rate",
    "judge_faithfulness",
    "judge_answer_relevance",
    "judge_groundedness",
    "answer_latency_ms",
    "verification_latency_ms",
)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from error
    return records


def _validate_models() -> None:
    if GENERATOR_PROVIDER == JUDGE_PROVIDER and GENERATOR_MODEL == JUDGE_MODEL:
        raise ValueError("Generator and judge must use distinct models")
    for provider in {GENERATOR_PROVIDER, JUDGE_PROVIDER}:
        key_variable = "GEMINI_API_KEY" if provider == "gemini" else "GROQ_API_KEY"
        if not os.getenv(key_variable):
            raise RuntimeError(f"Set {key_variable} in .env")


def _preflight(model: str, provider: str) -> None:
    response = generate(
        """Return a structured evaluation for this example.
Question: What color is the sky?
Answer: The supplied text says the sky is blue.
Source: The sky is blue.""",
        schema=JUDGE_SCHEMA,
        temperature=0.0,
        model=model,
        provider=provider,
    )
    for metric in ("faithfulness", "answer_relevance", "groundedness"):
        if not isinstance(response.get(metric), int) or not 1 <= response[metric] <= 5:
            raise RuntimeError(
                f"Judge model structured preflight returned invalid {metric}: "
                f"{response.get(metric)!r}"
            )
    print(f"Judge model structured-output preflight passed: {model}")


def _preflight_generator(model: str, provider: str) -> None:
    response = generate(
        "In one sentence, define retrieval-augmented generation.",
        temperature=0.0,
        model=model,
        provider=provider,
    )
    if not isinstance(response, str) or not response.strip():
        raise RuntimeError(f"Generator preflight returned empty text: {model}")
    print(f"Generator preflight passed: {model}")


def _gold_records() -> list[dict]:
    records = _read_jsonl(GOLD_PATH)
    if not records:
        raise ValueError(f"Gold set is missing or empty: {GOLD_PATH}")
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Gold set contains duplicate IDs: {GOLD_PATH}")
    return records


def _evidence_in_context(gold: dict, sources: list[dict]) -> bool:
    evidence_start, evidence_end = gold["ev"]
    evidence_length = evidence_end - evidence_start
    if evidence_length <= 0:
        raise ValueError(f"Gold record {gold['id']} has an empty evidence span")
    return any(
        source["doc_id"] == gold["doc_id"]
        and source["page"] == gold["page"]
        and min(source["end"], evidence_end) - max(source["start"], evidence_start)
        >= 0.5 * evidence_length
        for source in sources
    )


def _judge(question: str, answer_text: str, sources: list[dict]) -> dict:
    source_block = "\n\n".join(
        f"[{source['n']}] ({source['doc_id']}, page {source['page']})\n"
        f"{source['text']}"
        for source in sources
    )
    time.sleep(API_DELAY_SECONDS)
    scores = generate(
        JUDGE_PROMPT.format(
            question=question,
            answer=answer_text,
            sources=source_block,
        ),
        schema=JUDGE_SCHEMA,
        temperature=0.0,
        model=JUDGE_MODEL,
        provider=JUDGE_PROVIDER,
    )
    for metric in ("faithfulness", "answer_relevance", "groundedness"):
        if not isinstance(scores.get(metric), int) or not 1 <= scores[metric] <= 5:
            raise ValueError(f"Judge returned invalid {metric} score: {scores.get(metric)!r}")
    return scores


def _evaluate_one(gold: dict, index: Index) -> dict:
    time.sleep(API_DELAY_SECONDS)
    result = answer(
        index,
        gold["question"],
        k=5,
        rewrite=False,
        model=GENERATOR_MODEL,
        provider=GENERATOR_PROVIDER,
    )
    verification_started = time.perf_counter()
    nli_result = verify(result)
    verification_latency_ms = (time.perf_counter() - verification_started) * 1e3
    judge_result = None
    if result["answer"] != NO_ANSWER:
        judge_result = _judge(gold["question"], result["answer"], result["sources"])

    return {
        "id": gold["id"],
        "generator_provider": GENERATOR_PROVIDER,
        "generator_model": GENERATOR_MODEL,
        "judge_provider": JUDGE_PROVIDER,
        "judge_model": JUDGE_MODEL,
        "question": gold["question"],
        "doc_id": gold["doc_id"],
        "page": gold["page"],
        "evidence_span": gold["ev"],
        "answer": result["answer"],
        "query_used": result["query_used"],
        "no_answer": result["no_answer"],
        "evidence_in_context": _evidence_in_context(gold, result["sources"]),
        "sources": result["sources"],
        "citations": result["citations"],
        "invalid_citations": result["invalid_citations"],
        "nli": nli_result,
        "judge": judge_result,
        "latency_ms": {
            "answer": result["latency_ms"]["total_ms"],
            "verification": verification_latency_ms,
        },
    }


def _metric_value(record: dict, key: str) -> float | None:
    if key == "evidence_in_context_rate":
        return float(record["evidence_in_context"])
    if key in ("citation_rate", "citation_accuracy", "grounded_rate"):
        return record["nli"][key]
    if key.startswith("judge_"):
        metric = key.removeprefix("judge_")
        return (
            float(record["judge"][metric])
            if record["judge"] is not None
            else None
        )
    if key == "answer_latency_ms":
        return record["latency_ms"]["answer"]
    if key == "verification_latency_ms":
        return record["latency_ms"]["verification"]
    return None


def _bootstrap_ci(values: list[float]) -> list[float] | None:
    if not values:
        return None
    sample = np.asarray(values, dtype=float)
    generator = np.random.default_rng(SEED)
    means = sample[
        generator.integers(0, len(sample), (BOOTSTRAP_SAMPLES, len(sample)))
    ].mean(axis=1)
    return [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


def _summarize(records: list[dict]) -> dict:
    metrics = {}
    for key in METRIC_KEYS:
        values = [
            value
            for record in records
            if (value := _metric_value(record, key)) is not None
        ]
        metrics[key] = {
            "n": len(values),
            "mean": float(np.mean(values)) if values else None,
            "ci95": _bootstrap_ci(values),
        }
    return metrics


def _append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _write_report(
    gold: list[dict],
    records: list[dict],
    failures: list[dict],
    judge_model: str,
):
    completed_ids = {record["id"] for record in records}
    missing_ids = [record["id"] for record in gold if record["id"] not in completed_ids]
    metrics = _summarize(records)
    notes = []
    if len(records) != len(gold):
        notes.append(
            "Partial run only; do not treat its metrics as final estimates for the full gold set."
        )
    for metric in (
        "judge_faithfulness",
        "judge_answer_relevance",
        "judge_groundedness",
    ):
        if records and metrics[metric]["mean"] == 5.0:
            notes.append(
                f"All observed {metric.removeprefix('judge_')} scores hit the "
                "5/5 ceiling; this judge dimension is saturated and uncalibrated."
            )
    report = {
        "status": "complete" if not failures and len(records) == len(gold) else "partial",
        "n_questions": len(gold),
        "n_completed": len(records),
        "n_failed": len(failures),
        "n_remaining": len(missing_ids) - len(failures),
        "missing_ids": missing_ids,
        "generator_provider": GENERATOR_PROVIDER,
        "generator_model": GENERATOR_MODEL,
        "judge_provider": JUDGE_PROVIDER,
        "judge_model": judge_model,
        "retrieval": {
            "chunker": "recursive",
            "retriever": "hybrid",
            "reranker": True,
            "k": 5,
            "relevance_rule": "same doc and page; retrieved chunk overlaps at least 50% of evidence span",
        },
        "nli": {"model": NLI_MODEL, "threshold": THRESH},
        "metrics": metrics,
        "interpretation_notes": notes,
        "failures": failures,
        "runs_path": str(RUNS_PATH),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def _log_mlflow(report: dict) -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("generation_evaluation")
    with mlflow.start_run(
        run_name=(
            f"recursive|hybrid|rerank|{report['generator_provider']}-"
            f"{report['generator_model']}|{report['judge_provider']}-"
            f"{report['judge_model']}"
        )
    ):
        mlflow.log_params(
            {
                "chunker": "recursive",
                "retriever": "hybrid",
                "rerank": True,
                "k": 5,
                "n_questions": report["n_questions"],
                "n_completed": report["n_completed"],
                "generator_provider": report["generator_provider"],
                "generator_model": report["generator_model"],
                "judge_provider": report["judge_provider"],
                "judge_model": report["judge_model"],
                "nli_model": NLI_MODEL,
                "nli_threshold": THRESH,
            }
        )
        mlflow.log_metrics(
            {
                f"{name}_{stat}": value
                for name, result in report["metrics"].items()
                for stat, value in (("mean", result["mean"]),)
                if value is not None
            }
        )
        mlflow.log_metrics(
            {
                f"{name}_ci95_low": result["ci95"][0]
                for name, result in report["metrics"].items()
                if result["ci95"] is not None
            }
            | {
                f"{name}_ci95_high": result["ci95"][1]
                for name, result in report["metrics"].items()
                if result["ci95"] is not None
            }
        )


def main() -> None:
    _validate_models()
    judge_model = JUDGE_MODEL
    gold = _gold_records()
    existing = _read_jsonl(RUNS_PATH)
    previous_failures = _read_jsonl(FAILURES_PATH)
    completed = {
        record["id"]: record
        for record in existing
        if record.get("status", "complete") == "complete"
    }
    failures_by_id = {
        record["id"]: record
        for record in previous_failures
        if record["id"] not in completed
    }

    if "--summarize-existing" in sys.argv[1:]:
        failures = list(failures_by_id.values())
        report = _write_report(
            gold,
            [completed[record["id"]] for record in gold if record["id"] in completed],
            failures,
            judge_model,
        )
        _log_mlflow(report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    _preflight_generator(GENERATOR_MODEL, GENERATOR_PROVIDER)
    _preflight(judge_model, JUDGE_PROVIDER)

    pending = [record for record in gold if record["id"] not in completed]
    print(
        f"Gold questions: {len(gold)}; already completed: {len(completed)}; "
        f"remaining: {len(pending)}"
    )
    if pending:
        index = Index("recursive")
        for position, gold_record in enumerate(pending, 1):
            try:
                record = _evaluate_one(gold_record, index)
            except (RuntimeError, OSError, TimeoutError, ValueError) as error:
                failure = {
                    "id": gold_record["id"],
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                _append_record(FAILURES_PATH, failure)
                failures_by_id[gold_record["id"]] = failure
                print(
                    f"FAILED {gold_record['id']}: {type(error).__name__}: {error}",
                    file=sys.stderr,
                )
                if f"{GENERATOR_PROVIDER.title()} HTTP 429:" in str(error) or (
                    f"{JUDGE_PROVIDER.title()} HTTP 429:" in str(error)
                ):
                    print(
                        f"Stopping after {GENERATOR_PROVIDER}/{JUDGE_PROVIDER} "
                        "quota/rate-limit failure; rerun to resume."
                    )
                    break
                continue
            _append_record(RUNS_PATH, record)
            completed[record["id"]] = record
            failures_by_id.pop(record["id"], None)
            print(
                f"[{position}/{len(pending)}] {record['id']} "
                f"evidence_in_context={record['evidence_in_context']} "
                f"nli_grounded={record['nli']['grounded_rate']} "
                f"judge={record['judge'] is not None}"
            )

    records = [completed[record["id"]] for record in gold if record["id"] in completed]
    failures = [
        failure for failure in failures_by_id.values() if failure["id"] not in completed
    ]
    report = _write_report(gold, records, failures, judge_model)
    _log_mlflow(report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
