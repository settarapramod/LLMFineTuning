from rag_lab.config import BASELINE_CONFIG, OPTIMIZED_CONFIG
from rag_lab.evaluation import evaluate_retrieval


def run_comparison() -> dict:
    baseline = evaluate_retrieval(BASELINE_CONFIG)
    optimized = evaluate_retrieval(OPTIMIZED_CONFIG)

    return {
        "baseline": baseline,
        "optimized": optimized,
        "delta": {
            "recall_at_k": optimized["recall_at_k"] - baseline["recall_at_k"],
            "mrr": optimized["mrr"] - baseline["mrr"],
        },
    }
