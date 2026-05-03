from __future__ import annotations

import json
from pathlib import Path

from rag_lab.config import RAGConfig
from rag_lab.pipeline import RAGPipeline


def load_eval_queries(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("queries", [])


def recall_at_k(predicted_doc_ids: list[str], relevant_doc_ids: list[str], k: int) -> float:
    top = predicted_doc_ids[:k]
    return 1.0 if any(doc_id in top for doc_id in relevant_doc_ids) else 0.0


def reciprocal_rank(predicted_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    for idx, doc_id in enumerate(predicted_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / idx
    return 0.0


def evaluate_retrieval(config: RAGConfig) -> dict:
    pipeline = RAGPipeline(config)
    queries = load_eval_queries(config.eval_path)

    r_at_k = []
    mrr = []
    for item in queries:
        question = item["question"]
        relevant = item["relevant_doc_ids"]
        results = pipeline.retrieve(question)
        predicted = [r.chunk.doc_id for r in results]

        r_at_k.append(recall_at_k(predicted, relevant, config.top_k))
        mrr.append(reciprocal_rank(predicted, relevant))

    n = max(1, len(queries))
    return {
        "queries": len(queries),
        "recall_at_k": sum(r_at_k) / n,
        "mrr": sum(mrr) / n,
    }
