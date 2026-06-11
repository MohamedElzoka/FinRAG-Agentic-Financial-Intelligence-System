import logging
from typing import List, Dict, Any, Tuple

logger = logging.getLogger(__name__)


class SynthesizerAgent:
    def synthesize(
        self,
        query: str,
        reasoning_outputs: List[str],
        contexts: List[Dict[str, Any]],
    ) -> Tuple[str, List[Dict[str, Any]]]:
        combined_reasoning = "\n\n".join(reasoning_outputs)
        sources = self._extract_sources(contexts)
        response = self._format_response(query, combined_reasoning, sources)
        return response, sources

    def _format_response(
        self,
        query: str,
        reasoning: str,
        sources: List[Dict],
    ) -> str:
        source_lines = "\n".join(
            f"  [{i+1}] {s['source']} (relevance: {s['score']:.2f})"
            for i, s in enumerate(sources)
        )

        return (
            f"{reasoning.strip()}\n\n"
            f"---\n"
            f"Sources:\n{source_lines}"
        )

    def _extract_sources(self, contexts: List[Dict[str, Any]]) -> List[Dict]:
        seen = set()
        sources = []
        for ctx in contexts:
            source_name = ctx["metadata"].get("source", "Unknown")
            if source_name not in seen:
                seen.add(source_name)
                sources.append({
                    "source": source_name,
                    "file_path": ctx["metadata"].get("file_path", ""),
                    "score": ctx.get("rerank_score", ctx.get("score", 0.0)),
                })
        sources.sort(key=lambda x: x["score"], reverse=True)
        return sources
