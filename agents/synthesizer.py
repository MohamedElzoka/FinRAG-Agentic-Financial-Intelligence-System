import logging
import re
from typing import List, Dict, Any, Tuple

logger = logging.getLogger(__name__)


class SynthesizerAgent:
    def synthesize(
        self,
        query: str,
        reasoning_outputs: List[str],
        contexts: List[Dict[str, Any]],
    ) -> Tuple[str, List[Dict[str, Any]]]:
        combined_reasoning = self._merge_reasoning(reasoning_outputs)
        sources = self._extract_sources(contexts)
        response = self._format_response(query, combined_reasoning, sources)
        return response, sources

    def _merge_reasoning(self, reasoning_outputs: List[str]) -> str:
        """One answer, not one block per reasoning round.

        The validator can send a question back through the reasoner more than
        once, so reasoning_outputs often holds the same analysis several times
        over. Keep the first copy of each block and drop paragraphs that already
        appeared, so the answer reads once instead of repeating itself.
        """
        blocks = [r.strip() for r in reasoning_outputs if r and r.strip()]
        seen_blocks = set()
        kept_blocks = []
        for block in blocks:
            key = re.sub(r"\W+", " ", block.lower()).strip()[:300]
            if key in seen_blocks:
                continue
            seen_blocks.add(key)
            kept_blocks.append(block)

        seen_paragraphs = set()
        paragraphs = []
        for block in kept_blocks:
            for paragraph in block.split("\n\n"):
                text = paragraph.strip()
                if not text:
                    continue
                key = re.sub(r"\W+", " ", text.lower()).strip()[:300]
                if key in seen_paragraphs:
                    continue
                seen_paragraphs.add(key)
                paragraphs.append(text)
        return "\n\n".join(paragraphs)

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
