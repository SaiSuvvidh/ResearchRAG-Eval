# ResearchRAG-Eval

Research paper QA with **hybrid retrieval (BM25 + dense + RRF), cross-encoder reranking, NLI citation verification, and a full evaluation harness**.

> Not another PDF chatbot: every chunking, embedding, and retrieval choice is measured.

## Pipeline
PDF -> extraction -> chunking (fixed / recursive / semantic) -> embeddings -> FAISS + BM25 -> RRF -> cross-encoder rerank -> LLM answer with citations -> NLI citation verification

## Evaluation
| Metric | Level |
|---|---|
| Recall@K, Precision@K, MRR | retrieval |
| Faithfulness, answer relevance, groundedness | generation |
| Latency (p50 / p95) | system |

## Results
_Ablation tables coming soon._

## Quickstart
```bash
pip install -e . && pip install -r requirements.txt
streamlit run app/dashboard.py
```

## Stack
Python, PyTorch, Transformers, Sentence-Transformers, FAISS, rank-bm25, FastAPI, Streamlit
