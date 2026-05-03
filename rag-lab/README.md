# RAG Lab: End-to-End Retrieval-Augmented Generation

This project is a practical learning lab for understanding RAG end-to-end and improving it with multiple strategies.

## What You Will Learn

- How ingestion, chunking, embedding, retrieval, reranking, and answer generation fit together
- Why baseline RAG fails and how to diagnose it
- How retrieval and prompt strategies improve quality
- How to evaluate RAG with objective metrics

## Project Structure

- `src/rag_lab/config.py` - configurable pipeline settings
- `src/rag_lab/chunking.py` - chunking strategies
- `src/rag_lab/embedder.py` - local embedding model interface
- `src/rag_lab/retrievers.py` - dense, hybrid, MMR, and multi-query retrieval
- `src/rag_lab/generator.py` - answer generation strategies
- `src/rag_lab/pipeline.py` - end-to-end orchestration
- `src/rag_lab/evaluation.py` - recall@k and MRR scoring
- `src/rag_lab/experiments.py` - compare strategy presets
- `src/rag_lab/cli.py` - command-line entry point
- `data/knowledge_base/` - source docs
- `data/eval_queries.json` - evaluation dataset

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Run Baseline QA

```bash
python -m rag_lab.cli ask "What is query expansion in RAG?"
```

## Run Strategy Comparison

```bash
python -m rag_lab.cli compare
```

## Evaluate Retrieval Metrics

```bash
python -m rag_lab.cli eval
```

## RAG Strategies Included

1. **Chunking improvements**: overlap and sentence-aware chunking
2. **Hybrid retrieval**: dense + lexical (BM25-like) scores
3. **MMR reranking**: balance relevance and diversity
4. **Multi-query expansion**: retrieve with alternate query forms
5. **Context compression**: keep the most useful context lines

## Suggested Learning Path

1. Run `ask` and inspect sources in output.
2. Run `eval` with baseline strategy.
3. Run `compare` and inspect metric differences.
4. Modify settings in `config.py`, rerun, and observe impact.
5. Add your own docs to `data/knowledge_base/` and new eval queries.

## Notes

- This repo is intentionally educational and local-first.
- You can later plug in an external LLM for generation while reusing the retrieval stack.
