| Chunker | Mean chars | Retriever | Rerank | R@1 | R@3 | R@5 (95% CI) | R@10 | P@5 | MRR | p50 ms | p95 ms |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | 1198 | dense | off | 0.45 | 0.64 | 0.67 (0.55-0.79) | 0.78 | 0.16 | 0.555 | 51 | 135 |
| fixed | 1198 | dense | on | 0.66 | 0.78 | 0.83 (0.72-0.91) | 0.84 | 0.20 | 0.725 | 2645 | 3117 |
| fixed | 1198 | sparse | off | 0.69 | 0.76 | 0.86 (0.76-0.95) | 0.90 | 0.20 | 0.743 | 15 | 23 |
| fixed | 1198 | sparse | on | 0.67 | 0.81 | 0.88 (0.79-0.95) | 0.90 | 0.22 | 0.755 | 2249 | 2981 |
| fixed | 1198 | hybrid | off | 0.50 | 0.72 | 0.78 (0.66-0.88) | 0.86 | 0.19 | 0.630 | 54 | 106 |
| fixed | 1198 | hybrid | on | 0.69 | 0.83 | 0.90 (0.81-0.97) | 0.91 | 0.22 | 0.772 | 2422 | 3069 |
| recursive | 816 | dense | off | 0.45 | 0.62 | 0.66 (0.53-0.78) | 0.78 | 0.13 | 0.547 | 47 | 93 |
| recursive | 816 | dense | on | 0.72 | 0.81 | 0.83 (0.72-0.91) | 0.83 | 0.17 | 0.768 | 1713 | 2326 |
| recursive | 816 | sparse | off | 0.62 | 0.78 | 0.84 (0.74-0.93) | 0.90 | 0.17 | 0.714 | 13 | 21 |
| recursive | 816 | sparse | on | 0.74 | 0.86 | 0.88 (0.79-0.95) | 0.91 | 0.18 | 0.801 | 1506 | 1972 |
| recursive | 816 | hybrid | off | 0.53 | 0.66 | 0.79 (0.69-0.90) | 0.88 | 0.16 | 0.632 | 64 | 91 |
| recursive | 816 | hybrid | on | 0.76 | 0.88 | 0.90 (0.81-0.97) | 0.91 | 0.18 | 0.816 | 1596 | 2251 |
| semantic | 631 | dense | off | 0.50 | 0.60 | 0.67 (0.55-0.79) | 0.72 | 0.13 | 0.570 | 42 | 97 |
| semantic | 631 | dense | on | 0.71 | 0.78 | 0.79 (0.69-0.90) | 0.79 | 0.16 | 0.746 | 1701 | 2317 |
| semantic | 631 | sparse | off | 0.62 | 0.74 | 0.79 (0.69-0.90) | 0.88 | 0.16 | 0.700 | 22 | 37 |
| semantic | 631 | sparse | on | 0.74 | 0.83 | 0.84 (0.74-0.93) | 0.86 | 0.17 | 0.791 | 1530 | 1985 |
| semantic | 631 | hybrid | off | 0.50 | 0.67 | 0.69 (0.57-0.81) | 0.79 | 0.14 | 0.589 | 59 | 108 |
| semantic | 631 | hybrid | on | 0.78 | 0.86 | 0.88 (0.79-0.95) | 0.90 | 0.18 | 0.826 | 1646 | 2224 |

N=58 questions, 16 papers. CPU: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel (12 threads), GPU used: False. These measurements are CPU-only. Fixed chunks average 1,198 characters and may exceed the embedding model's 512-token input limit; longer chunks are truncated during embedding. Chunk sizes differ by strategy (recursive: 816 chars; semantic: 631 chars), so this ablation changes chunk size as well as chunking strategy.

The selected best result (recursive | hybrid | rerank) has R@5 = 0.90 (95% bootstrap CI 0.81-0.97), compared with 0.67 for the fixed | dense | no-rerank baseline and 0.86 for fixed | sparse | no-rerank (BM25). Its paired R@5 difference is +0.224 vs dense (95% bootstrap CI +0.103 to +0.345), but only +0.034 vs BM25 (95% bootstrap CI -0.052 to +0.121). The best configuration was selected from these same 18 configurations on this 58-question set, so comparisons to the selected best are exploratory and likely optimistic; they are not evidence that recursive chunking is generally superior.

See the paired, question-level [factor contrasts](contrasts.md) for aggregate comparisons across configurations. Reranking improves mean R@5 by +0.107 (95% CI +0.056 to +0.163) across the nine chunker/retriever pairs. Without reranking, unweighted hybrid fusion trends below sparse BM25 by -0.080 (95% CI -0.167 to 0.000), but this interval touches zero, so a difference is not established by this contrast. Chunker contrasts do not establish a difference. Contrasts are exploratory and have no multiplicity correction.