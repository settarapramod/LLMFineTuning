from __future__ import annotations

import argparse
import json

from rag_lab.config import BASELINE_CONFIG, OPTIMIZED_CONFIG
from rag_lab.evaluation import evaluate_retrieval
from rag_lab.experiments import run_comparison
from rag_lab.pipeline import RAGPipeline


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAG Lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ask_parser = sub.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question", type=str)
    ask_parser.add_argument("--optimized", action="store_true")

    eval_parser = sub.add_parser("eval", help="Evaluate retrieval")
    eval_parser.add_argument("--optimized", action="store_true")

    sub.add_parser("compare", help="Compare baseline and optimized")
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()

    if args.command == "ask":
        config = OPTIMIZED_CONFIG if args.optimized else BASELINE_CONFIG
        pipeline = RAGPipeline(config)
        result = pipeline.ask(args.question)
        print(json.dumps(result, indent=2))
        return

    if args.command == "eval":
        config = OPTIMIZED_CONFIG if args.optimized else BASELINE_CONFIG
        metrics = evaluate_retrieval(config)
        print(json.dumps(metrics, indent=2))
        return

    if args.command == "compare":
        output = run_comparison()
        print(json.dumps(output, indent=2))
        return


if __name__ == "__main__":
    main()
