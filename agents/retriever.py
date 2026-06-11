import logging
from typing import List, Dict, Any, Optional

from rag.retriever import FinancialRetriever

logger = logging.getLogger(__name__)


class RetrieverAgent:
    def __init__(self, config_path: str = "configs/rag_config.yaml"):
        self.retriever = FinancialRetriever(config_path)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        logger.info(f"Retrieving for: {query[:80]}...")
        results = self.retriever.retrieve(query, top_k=top_k, filters=filters)
        logger.info(f"Retrieved {len(results)} relevant chunks")
        return results

    def format_context(self, contexts: List[Dict[str, Any]]) -> str:
        formatted = []
        for i, ctx in enumerate(contexts, 1):
            source = ctx["metadata"].get("source", "Unknown")
            score = ctx.get("rerank_score", ctx.get("score", 0))
            formatted.append(
                f"[Source {i}: {source} | Relevance: {score:.3f}]\n{ctx['content']}"
            )
        return "\n\n---\n\n".join(formatted)
