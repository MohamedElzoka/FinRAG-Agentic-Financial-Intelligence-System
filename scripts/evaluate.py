import json
import logging
import argparse
from typing import List, Dict, Any

import numpy as np
from rouge_score import rouge_scorer
from bert_score import score as bert_score

from rag.retriever import FinancialRetriever
from agents.orchestrator import FinancialOrchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def evaluate_retrieval(
    retriever: FinancialRetriever,
    eval_data: List[Dict],
    top_k: int = 5,
) -> Dict[str, float]:
    recall_scores = []
    mrr_scores = []

    for item in eval_data:
        query = item["query"]
        relevant_sources = set(item["relevant_sources"])
        results = retriever.retrieve(query, top_k=top_k)
        retrieved_sources = [r["metadata"]["source"] for r in results]

        hits = [1 if src in relevant_sources else 0 for src in retrieved_sources]
        recall = sum(hits) / len(relevant_sources) if relevant_sources else 0.0
        recall_scores.append(recall)

        mrr = 0.0
        for rank, hit in enumerate(hits, 1):
            if hit:
                mrr = 1.0 / rank
                break
        mrr_scores.append(mrr)

    return {
        f"Recall@{top_k}": float(np.mean(recall_scores)),
        "MRR": float(np.mean(mrr_scores)),
    }


def evaluate_generation(
    orchestrator: FinancialOrchestrator,
    eval_data: List[Dict],
) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    rouge1_scores, rouge2_scores, rougeL_scores = [], [], []
    predictions, references = [], []

    for item in eval_data:
        query = item["query"]
        reference = item["reference_answer"]

        result = orchestrator.run(query)
        prediction = result["answer"].split("---")[0].strip()

        scores = scorer.score(reference, prediction)
        rouge1_scores.append(scores["rouge1"].fmeasure)
        rouge2_scores.append(scores["rouge2"].fmeasure)
        rougeL_scores.append(scores["rougeL"].fmeasure)

        predictions.append(prediction)
        references.append(reference)

    P, R, F1 = bert_score(predictions, references, lang="en", verbose=False)

    return {
        "ROUGE-1": float(np.mean(rouge1_scores)),
        "ROUGE-2": float(np.mean(rouge2_scores)),
        "ROUGE-L": float(np.mean(rougeL_scores)),
        "BERTScore-F1": float(F1.mean()),
    }


def run_evaluation(
    eval_path: str,
    config_path: str = "configs/rag_config.yaml",
    mode: str = "full",
):
    with open(eval_path, "r") as f:
        eval_data = json.load(f)

    results = {}

    if mode in ("retrieval", "full"):
        logger.info("Running retrieval evaluation...")
        retriever = FinancialRetriever(config_path)
        retrieval_metrics = evaluate_retrieval(retriever, eval_data)
        results["retrieval"] = retrieval_metrics
        logger.info(f"Retrieval metrics: {retrieval_metrics}")

    if mode in ("generation", "full"):
        logger.info("Running generation evaluation...")
        orchestrator = FinancialOrchestrator(config_path)
        generation_metrics = evaluate_generation(orchestrator, eval_data)
        results["generation"] = generation_metrics
        logger.info(f"Generation metrics: {generation_metrics}")

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    for category, metrics in results.items():
        print(f"\n{category.upper()}")
        for metric, value in metrics.items():
            print(f"  {metric:<20} {value:.4f}")
    print("=" * 50 + "\n")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate FinRAG system")
    parser.add_argument("--eval_data", type=str, default="data/eval/eval_set.json")
    parser.add_argument("--config", type=str, default="configs/rag_config.yaml")
    parser.add_argument("--mode", type=str, default="full", choices=["retrieval", "generation", "full"])
    args = parser.parse_args()

    run_evaluation(args.eval_data, args.config, args.mode)
