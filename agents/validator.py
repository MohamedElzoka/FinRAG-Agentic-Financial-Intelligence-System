import re
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

UNSUPPORTED_PHRASES = [
    "i don't know",
    "i cannot find",
    "not mentioned",
    "no information",
    "cannot determine",
    "insufficient data",
]


class ValidatorAgent:
    def __init__(self, min_grounding_score: float = 0.3):
        self.min_grounding_score = min_grounding_score

    def validate(self, reasoning: str, contexts: List[Dict[str, Any]]) -> bool:
        if not reasoning or len(reasoning.strip()) < 20:
            logger.warning("Validation failed: empty or too short reasoning")
            return False

        if any(phrase in reasoning.lower() for phrase in UNSUPPORTED_PHRASES):
            logger.warning("Validation failed: reasoning contains unsupported phrases")
            return False

        grounding_score = self._compute_grounding_score(reasoning, contexts)
        if grounding_score < self.min_grounding_score:
            logger.warning(f"Validation failed: grounding score {grounding_score:.2f} below threshold")
            return False

        logger.info(f"Validation passed with grounding score: {grounding_score:.2f}")
        return True

    def _compute_grounding_score(self, reasoning: str, contexts: List[Dict]) -> float:
        if not contexts:
            return 0.0

        reasoning_tokens = set(self._tokenize(reasoning))
        context_tokens = set()
        for ctx in contexts:
            context_tokens.update(self._tokenize(ctx["content"]))

        if not reasoning_tokens:
            return 0.0

        overlap = reasoning_tokens & context_tokens
        return len(overlap) / len(reasoning_tokens)

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        tokens = re.findall(r'\b[a-z0-9]+\b', text)
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "in", "on",
                     "at", "to", "for", "of", "and", "or", "but", "with", "this",
                     "that", "it", "as", "from", "by", "be", "has", "have", "had"}
        return [t for t in tokens if t not in stopwords and len(t) > 2]
