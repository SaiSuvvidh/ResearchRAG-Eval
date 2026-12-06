"""Evaluate chunker, retriever, and reranker combinations against the reviewed gold set."""

import json
import os
import platform
import subprocess
import sys
from itertools import product
from pathlib import Path

import mlflow
import numpy as np
import torch

from rag.chunking.chunkers import CHUNKERS, Chunk
from rag.rerank.cross_encoder import RERANK_MODEL
from rag.retrieval.pipeline import retrieve
from rag.retrieval.retrievers import EMB_MODEL, Index

GOLD, OUT = Path("eval/datasets/gold.jsonl"), Path("results")
KS, COVER, POOL, K, SEED = (1, 3, 5, 10), 0.5, 30, 10, 42
MODES = ("dense", "sparse", "hybrid")
BASELINE = "fixed|dense|norerank"


def is_rel(chunk: Chunk, gold: dict) -> bool:
    if chunk.doc_id != gold["doc_id"] or chunk.page != gold["page"]:
        return False
    gold_start, gold_end = gold["ev"]
    overlap = min(chunk.end, gold_end) - max(chunk.start, gold_start)
    return overlap >= COVER * (gold_end - gold_start)


def oracle(index: Index, gold: list[dict]) -> float:
    chunks_by_page: dict[tuple[str, int], list[Chunk]] = {}
    for chunk in index.chunks:
        chunks_by_page.setdefault((chunk.doc_id, chunk.page), []).append(chunk)
    return float(
        np.mean(
            [
                any(
                    is_rel(chunk, record)
                    for chunk in chunks_by_page.get(
                        (record["doc_id"], record["page"]), []
                    )
                )
                for record in gold
            ]
        )
    )


def boot_ci(values: list[int], n: int = 10000) -> list[float]:
    samples = np.asarray(values, dtype=float)
    if not len(samples):
        raise ValueError("Cannot bootstrap an empty sample")
    means = samples[
        np.random.default_rng(SEED).integers(0, len(samples), (n, len(samples)))
    ].mean(1)
    return [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


def paired(a: list[int], b: list[int], n: int = 10000) -> dict:
    baseline, comparison = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not len(baseline) or len(baseline) != len(comparison):
        raise ValueError("Paired comparisons require equally sized non-empty samples")
    indices = np.random.default_rng(SEED).integers(
        0, len(baseline), (n, len(baseline))
    )
    differences = (comparison[indices] - baseline[indices]).mean(1)
    return {
        "diff": float((comparison - baseline).mean()),
        "ci95": [
            float(np.percentile(differences, 2.5)),
            float(np.percentile(differences, 97.5)),
        ],
    }


def evaluate(index: Index, gold: list[dict], mode: str, rerank_enabled: bool) -> dict:
    ranks, precisions, retrieval_times, rerank_times = [], {k: [] for k in KS}, [], []
    for record in gold:
        hits, timings = retrieve(
            index,
            record["question"],
            mode,
            rerank_enabled,
            k=K,
            pool=POOL,
        )
        relevant = [is_rel(chunk, record) for chunk, _ in hits]
        ranks.append(next((i + 1 for i, is_relevant in enumerate(relevant) if is_relevant), 0))
        for cutoff in KS:
            precisions[cutoff].append(sum(relevant[:cutoff]) / cutoff)
        retrieval_times.append(timings["retrieve_ms"])
        rerank_times.append(timings["rerank_ms"])

    def hit_at(cutoff: int) -> list[int]:
        return [int(0 < rank <= cutoff) for rank in ranks]

    total_times = np.add(retrieval_times, rerank_times)
    return {
        "ranks": ranks,
        "hit5": hit_at(5),
        "recall": {
            str(cutoff): float(np.mean(hit_at(cutoff))) for cutoff in KS
        },
        "precision": {
            str(cutoff): float(np.mean(precisions[cutoff])) for cutoff in KS
        },
        "mrr": float(np.mean([1 / rank if rank else 0 for rank in ranks])),
        "latency_ms": {
            "retrieve_p50": float(np.percentile(retrieval_times, 50)),
            "retrieve_p95": float(np.percentile(retrieval_times, 95)),
            "rerank_p50": float(np.percentile(rerank_times, 50)),
            "rerank_p95": float(np.percentile(rerank_times, 95)),
            "total_p50": float(np.percentile(total_times, 50)),
            "total_p95": float(np.percentile(total_times, 95)),
        },
        "n_chunks": len(index.chunks),
        "chunk_mean_chars": float(np.mean([len(chunk.text) for chunk in index.chunks])),
    }


def environment() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu_used": torch.cuda.is_available(),
        "git_commit": commit,
        "embedding_model": EMB_MODEL,
        "reranker_model": RERANK_MODEL,
        "seed": SEED,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if not GOLD.is_file():
        raise FileNotFoundError(f"Gold set not found: {GOLD}")
    gold = [
        json.loads(line)
        for line in GOLD.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not gold:
        raise ValueError(f"Gold set is empty: {GOLD}")

    paper_count = len({record["doc_id"] for record in gold})
    print(f"Gold: {len(gold)} questions, {paper_count} papers")
    indexes = {strategy: Index(strategy) for strategy in CHUNKERS}
    ceilings = {strategy: oracle(index, gold) for strategy, index in indexes.items()}
    print(
        "Oracle ceiling (questions with >=1 chunk covering >=50% of evidence):",
        {strategy: f"{value:.0%}" for strategy, value in ceilings.items()},
    )
    retrieve(indexes["recursive"], gold[0]["question"], "hybrid", True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("retrieval_ablation")
    results = {}
    for strategy, mode, rerank_enabled in product(CHUNKERS, MODES, (False, True)):
        run_name = (
            f"{strategy}|{mode}|{'rerank' if rerank_enabled else 'norerank'}"
        )
        result = results[run_name] = evaluate(
            indexes[strategy], gold, mode, rerank_enabled
        )
        result["recall5_ci95"] = boot_ci(result["hit5"])
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "chunker": strategy,
                    "retriever": mode,
                    "rerank": rerank_enabled,
                    "pool": POOL,
                    "k": K,
                    "n_questions": len(gold),
                    "n_chunks": result["n_chunks"],
                    "chunk_mean_chars": round(result["chunk_mean_chars"]),
                    "embedding_model": EMB_MODEL,
                    "reranker_model": RERANK_MODEL if rerank_enabled else "none",
                    "relevance_cover": COVER,
                }
            )
            mlflow.log_metrics(
                {
                    **{
                        f"recall_at_{cutoff}": value
                        for cutoff, value in result["recall"].items()
                    },
                    **{
                        f"precision_at_{cutoff}": value
                        for cutoff, value in result["precision"].items()
                    },
                    "mrr": result["mrr"],
                    **{
                        f"latency_{name}": value
                        for name, value in result["latency_ms"].items()
                    },
                }
            )
        print(
            f"{run_name:28} R@1={result['recall']['1']:.2f} "
            f"R@5={result['recall']['5']:.2f} R@10={result['recall']['10']:.2f} "
            f"MRR={result['mrr']:.3f} "
            f"total_p50={result['latency_ms']['total_p50']:.0f}ms"
        )

    best = max(
        results,
        key=lambda name: (results[name]["recall"]["5"], results[name]["mrr"]),
    )
    baseline_comparisons = {
        name: paired(results[BASELINE]["hit5"], result["hit5"])
        for name, result in results.items()
        if name != BASELINE
    }
    OUT.mkdir(exist_ok=True)
    payload = {
        "env": environment(),
        "n_questions": len(gold),
        "n_papers": paper_count,
        "relevance_rule": (
            f"same doc+page, chunk covers >={COVER:.0%} of evidence span"
        ),
        "oracle_ceiling": ceilings,
        "baseline": BASELINE,
        "best_by_recall5": best,
        "recall5_vs_baseline_paired_bootstrap": baseline_comparisons,
        "configs": results,
    }
    (OUT / "retrieval_ablation.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8"
    )

    table = [
        "| Chunker | Mean chars | Retriever | Rerank | R@1 | R@3 | R@5 (95% CI) | R@10 | P@5 | MRR | p50 ms | p95 ms |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        strategy, mode, rerank_name = name.split("|")
        lower, upper = result["recall5_ci95"]
        table.append(
            f"| {strategy} | {result['chunk_mean_chars']:.0f} | {mode} "
            f"| {'on' if rerank_name == 'rerank' else 'off'} "
            f"| {result['recall']['1']:.2f} | {result['recall']['3']:.2f} "
            f"| {result['recall']['5']:.2f} ({lower:.2f}-{upper:.2f}) "
            f"| {result['recall']['10']:.2f} | {result['precision']['5']:.2f} "
            f"| {result['mrr']:.3f} | {result['latency_ms']['total_p50']:.0f} "
            f"| {result['latency_ms']['total_p95']:.0f} |"
        )
    env_info = environment()
    table.append(
        f"\nN={len(gold)} questions, {paper_count} papers. CPU: "
        f"{env_info['cpu']} ({env_info['cpu_count']} threads), "
        f"GPU used: {env_info['gpu_used']}. Mean chunk size (chars): "
        + ", ".join(
            f"{strategy}={results[f'{strategy}|dense|norerank']['chunk_mean_chars']:.0f}"
            for strategy in CHUNKERS
        )
        + ". Fixed chunks may exceed the embedding model's 512-token input limit "
        "and are truncated during embedding."
    )
    (OUT / "retrieval_ablation.md").write_text("\n".join(table), encoding="utf-8")

    strategy, mode, rerank_name = best.split("|")
    with (OUT / "failures_best_config.jsonl").open("w", encoding="utf-8") as output:
        for record, rank in zip(gold, results[best]["ranks"]):
            if rank != 1:
                hits, _ = retrieve(
                    indexes[strategy],
                    record["question"],
                    mode,
                    rerank_name == "rerank",
                    k=3,
                    pool=POOL,
                )
                output.write(
                    json.dumps(
                        {
                            "id": record["id"],
                            "question": record["question"],
                            "gold_evidence": record["evidence"],
                            "rank_of_gold": rank,
                            "top3": [
                                {
                                    "doc": chunk.doc_id,
                                    "page": chunk.page,
                                    "text": chunk.text[:300],
                                }
                                for chunk, _ in hits
                            ],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    difference = (
        baseline_comparisons[best]
        if best != BASELINE
        else {"diff": 0.0, "ci95": [0.0, 0.0]}
    )
    print(
        f"\nHEADLINE baseline {BASELINE} "
        f"R@5={results[BASELINE]['recall']['5']:.2f} -> best {best} "
        f"R@5={results[best]['recall']['5']:.2f}"
    )
    print(
        f"paired diff {difference['diff']:+.3f}, "
        f"95% CI [{difference['ci95'][0]:+.3f}, "
        f"{difference['ci95'][1]:+.3f}] "
        f"({'excludes 0' if difference['ci95'][0] > 0 or difference['ci95'][1] < 0 else 'INCLUDES 0: do not claim an improvement'})"
    )


if __name__ == "__main__":
    main()
