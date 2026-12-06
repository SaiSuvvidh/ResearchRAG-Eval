| Contrast (B vs A) | R@5 diff [95% CI] | MRR diff [95% CI] |
|---|---|---|
| rerank on vs off (all 9 chunker x retriever cells) | +0.107 [+0.056, +0.163] * | +0.147 [+0.086, +0.210] * |
| hybrid vs dense (rerank off) | +0.086 [+0.034, +0.138] * | +0.060 [+0.019, +0.102] * |
| hybrid vs sparse (rerank off) | -0.080 [-0.167, +0.000] | -0.102 [-0.178, -0.030] * |
| sparse vs dense (rerank off) | +0.167 [+0.075, +0.264] * | +0.162 [+0.070, +0.255] * |
| hybrid vs dense (rerank on) | +0.075 [+0.029, +0.132] * | +0.059 [+0.020, +0.103] * |
| hybrid vs sparse (rerank on) | +0.023 [+0.000, +0.057] | +0.022 [-0.001, +0.057] |
| recursive vs fixed chunks (6 cells) | -0.003 [-0.060, +0.057] | +0.016 [-0.047, +0.083] |
| semantic vs fixed chunks (6 cells) | -0.040 [-0.112, +0.032] | +0.007 [-0.070, +0.079] |
| semantic vs recursive chunks (6 cells) | -0.037 [-0.101, +0.017] | -0.009 [-0.071, +0.045] |
| BEST (recursive|hybrid|rerank) vs dense baseline (fixed|dense|norerank) | +0.224 [+0.103, +0.345] * | +0.262 [+0.161, +0.368] * |
| BEST (recursive|hybrid|rerank) vs BM25 baseline (fixed|sparse|norerank) | +0.034 [-0.052, +0.121] | +0.073 [-0.022, +0.172] |

`*` = 95% CI excludes 0. N=58 questions; bootstrap over questions, seed 42. Exploratory: 11 contrasts, no multiplicity correction.