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

## Corpus
Download the seed papers and verify PDF text extraction:
```bash
python scripts/download_papers.py
python -m rag.ingestion.pdf_loader
```

## Limitations
Chunks are page-bounded so citations retain exact PDF page numbers. Evidence that crosses a page break is therefore split between pages.
Fixed word-window chunks can exceed the embedding model's 512-token input limit and are truncated when embedded. Chunk sizes also differ by strategy; index build output reports mean character length for each strategy, so an ablation result should not be attributed to strategy alone.

## Gold evaluation set
Draft passage-grounded QA candidates with `python eval/make_gold.py`, then manually keep, drop, or edit each candidate with `python eval/review_gold.py`. The generator resumes from `eval/datasets/gold_candidates.jsonl`; review decisions are append-only and can also be resumed.

## Quickstart
```bash
pip install -e . && pip install -r requirements.txt
streamlit run app/dashboard.py
```

## Stack
Python, PyTorch, Transformers, Sentence-Transformers, FAISS, rank-bm25, FastAPI, Streamlit
