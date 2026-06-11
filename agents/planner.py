import re
import logging
from typing import List

logger = logging.getLogger(__name__)

DECOMPOSE_PROMPT = """You are a financial analysis expert. Your task is to decompose a complex financial query into 2-4 focused sub-queries that together answer the original question completely.

Rules:
- Each sub-query must be self-contained and specific
- Sub-queries should cover different aspects of the original question
- Keep sub-queries concise and factual
- Output only the sub-queries, one per line, no numbering or bullets

Original query: {query}

Sub-queries:"""


class QueryPlannerAgent:
    def __init__(self, llm=None):
        self.llm = llm

    def decompose(self, query: str) -> List[str]:
        if self.llm is None:
            return self._rule_based_decompose(query)

        prompt = DECOMPOSE_PROMPT.format(query=query)
        response = self.llm(prompt)
        sub_queries = [
            line.strip()
            for line in response.strip().split("\n")
            if line.strip() and len(line.strip()) > 10
        ]
        return sub_queries if sub_queries else [query]

    def _rule_based_decompose(self, query: str) -> List[str]:
        query_lower = query.lower()
        sub_queries = [query]

        financial_aspects = {
            "revenue": f"What is the revenue trend mentioned in the documents?",
            "profit": f"What are the profit margins and net income figures?",
            "risk": f"What are the key financial risks identified?",
            "growth": f"What growth metrics and forecasts are discussed?",
            "debt": f"What is the debt structure and leverage ratio?",
            "cash": f"What are the cash flow and liquidity positions?",
        }

        for keyword, aspect_query in financial_aspects.items():
            if keyword in query_lower:
                sub_queries.append(aspect_query)

        return list(dict.fromkeys(sub_queries))[:4]
