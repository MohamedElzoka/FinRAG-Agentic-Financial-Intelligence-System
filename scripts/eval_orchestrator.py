"""
Run the FinRAG orchestrator over a question set and record, for every question,
the final answer and the source chunks the pipeline retrieved.

Usage:
    python scripts/eval_orchestrator.py --questions data/eval/finrag_questions.json \
        --out data/eval/finrag_results.json
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.orchestrator import FinancialOrchestrator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="data/eval/finrag_questions.json")
    parser.add_argument("--out", default="data/eval/finrag_results.json")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    questions = json.load(open(args.questions))[args.start :]
    if args.limit:
        questions = questions[: args.limit]

    orchestrator = FinancialOrchestrator()

    results = []
    for item in questions:
        print(f"[eval] {item['id']}: {item['question'][:70]}")
        started = time.time()
        try:
            output = orchestrator.run(item["question"])
            error = None
        except Exception as exc:  # keep going, record the failure
            output = {"answer": "", "sources": [], "sub_queries": [], "contexts": []}
            error = f"{type(exc).__name__}: {exc}"
            print(f"  error: {error[:160]}")
        results.append(
            {
                **item,
                "answer": output.get("answer", ""),
                "sources": output.get("sources", []),
                "sub_queries": output.get("sub_queries", []),
                "contexts": output.get("contexts", []),
                "error": error,
                "seconds": round(time.time() - started, 1),
            }
        )
        json.dump(results, open(args.out, "w"), indent=2)
        time.sleep(1)

    print(f"[eval] wrote {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()
