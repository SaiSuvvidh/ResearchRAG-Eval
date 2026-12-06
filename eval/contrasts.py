"""Compute paired, question-level contrasts from saved retrieval ablation ranks."""

import json
import sys
from pathlib import Path

import numpy as np

SEED, N, ZERO_TOL = 42, 10000, 1e-12
RESULTS = Path("results")
data = json.loads((RESULTS / "retrieval_ablation.json").read_text(encoding="utf-8"))
configs, best = data["configs"], data["best_by_recall5"]
chunkers = ("fixed", "recursive", "semantic")
retrievers = ("dense", "sparse", "hybrid")
rerankers = ("norerank", "rerank")


def cells(chs: tuple[str, ...], mos: tuple[str, ...], rrs: tuple[str, ...]) -> list[str]:
    return [f"{chunker}|{retriever}|{reranker}" for chunker in chs for retriever in mos for reranker in rrs]


def score(name: str, metric: str) -> np.ndarray:
    ranks = np.asarray(configs[name]["ranks"])
    if metric == "R@5":
        return ((ranks > 0) & (ranks <= 5)).astype(float)
    if metric == "MRR":
        return np.where(ranks > 0, 1 / np.maximum(ranks, 1), 0.0)
    raise ValueError(f"Unsupported metric: {metric}")


def contrast(a: list[str], b: list[str], metric: str) -> tuple[float, float, float]:
    per_question = np.mean([score(name, metric) for name in b], axis=0) - np.mean(
        [score(name, metric) for name in a], axis=0
    )
    if not len(per_question):
        raise ValueError("Cannot bootstrap an empty question set")
    samples = np.random.default_rng(SEED).integers(
        0, len(per_question), (N, len(per_question))
    )
    lower, upper = np.percentile(per_question[samples].mean(axis=1), [2.5, 97.5])
    lower = 0.0 if abs(lower) < ZERO_TOL else float(lower)
    upper = 0.0 if abs(upper) < ZERO_TOL else float(upper)
    return float(per_question.mean()), float(lower), float(upper)


contrasts = [
    (
        "rerank on vs off (all 9 chunker x retriever cells)",
        cells(chunkers, retrievers, ("norerank",)),
        cells(chunkers, retrievers, ("rerank",)),
    ),
    (
        "hybrid vs dense (rerank off)",
        cells(chunkers, ("dense",), ("norerank",)),
        cells(chunkers, ("hybrid",), ("norerank",)),
    ),
    (
        "hybrid vs sparse (rerank off)",
        cells(chunkers, ("sparse",), ("norerank",)),
        cells(chunkers, ("hybrid",), ("norerank",)),
    ),
    (
        "sparse vs dense (rerank off)",
        cells(chunkers, ("dense",), ("norerank",)),
        cells(chunkers, ("sparse",), ("norerank",)),
    ),
    (
        "hybrid vs dense (rerank on)",
        cells(chunkers, ("dense",), ("rerank",)),
        cells(chunkers, ("hybrid",), ("rerank",)),
    ),
    (
        "hybrid vs sparse (rerank on)",
        cells(chunkers, ("sparse",), ("rerank",)),
        cells(chunkers, ("hybrid",), ("rerank",)),
    ),
    (
        "recursive vs fixed chunks (6 cells)",
        cells(("fixed",), retrievers, rerankers),
        cells(("recursive",), retrievers, rerankers),
    ),
    (
        "semantic vs fixed chunks (6 cells)",
        cells(("fixed",), retrievers, rerankers),
        cells(("semantic",), retrievers, rerankers),
    ),
    (
        "semantic vs recursive chunks (6 cells)",
        cells(("recursive",), retrievers, rerankers),
        cells(("semantic",), retrievers, rerankers),
    ),
    (
        f"BEST ({best}) vs dense baseline (fixed|dense|norerank)",
        ["fixed|dense|norerank"],
        [best],
    ),
    (
        f"BEST ({best}) vs BM25 baseline (fixed|sparse|norerank)",
        ["fixed|sparse|norerank"],
        [best],
    ),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if data["n_questions"] <= 0:
        raise ValueError("Ablation results must contain at least one question")
    print(
        "oracle ceiling:",
        {name: f"{value:.0%}" for name, value in data["oracle_ceiling"].items()},
        "| best:",
        best,
    )
    rows = [
        "| Contrast (B vs A) | R@5 diff [95% CI] | MRR diff [95% CI] |",
        "|---|---|---|",
    ]
    output = {}
    for label, group_a, group_b in contrasts:
        output[label] = {}
        cells_out = []
        for metric in ("R@5", "MRR"):
            mean, lower, upper = contrast(group_a, group_b, metric)
            output[label][metric] = [mean, lower, upper]
            significance = " *" if lower > ZERO_TOL or upper < -ZERO_TOL else ""
            cells_out.append(f"{mean:+.3f} [{lower:+.3f}, {upper:+.3f}]{significance}")
        rows.append(f"| {label} | {cells_out[0]} | {cells_out[1]} |")
    rows.append(
        "\n`*` = 95%% CI excludes 0. N=%d questions; bootstrap over questions, seed %d. "
        "Exploratory: %d contrasts, no multiplicity correction."
        % (data["n_questions"], SEED, len(contrasts))
    )
    report = "\n".join(rows)
    print(report)
    (RESULTS / "contrasts.md").write_text(report, encoding="utf-8")
    (RESULTS / "contrasts.json").write_text(json.dumps(output, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
