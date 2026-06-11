import pytest
from agents.planner import QueryPlannerAgent
from agents.validator import ValidatorAgent
from agents.synthesizer import SynthesizerAgent


class TestQueryPlannerAgent:
    def setup_method(self):
        self.planner = QueryPlannerAgent()

    def test_decompose_returns_list(self):
        result = self.planner.decompose("What is the revenue and profit growth?")
        assert isinstance(result, list)
        assert len(result) > 0

    def test_decompose_includes_original_query(self):
        query = "What is the revenue trend?"
        result = self.planner.decompose(query)
        assert query in result

    def test_decompose_max_four_subqueries(self):
        query = "What is the revenue, profit, risk, growth, debt and cash position?"
        result = self.planner.decompose(query)
        assert len(result) <= 4


class TestValidatorAgent:
    def setup_method(self):
        self.validator = ValidatorAgent()

    def test_validate_rejects_empty_reasoning(self):
        result = self.validator.validate("", contexts=[{"content": "some text"}])
        assert result is False

    def test_validate_rejects_unsupported_phrases(self):
        result = self.validator.validate(
            "I don't know the answer to this question.",
            contexts=[{"content": "Revenue increased by 12 percent"}],
        )
        assert result is False

    def test_validate_accepts_grounded_reasoning(self):
        contexts = [{"content": "Revenue increased by 12 percent driven by cloud services growth of 18 percent"}]
        reasoning = "Revenue increased by 12 percent driven primarily by cloud services growth of 18 percent year over year"
        result = self.validator.validate(reasoning, contexts)
        assert result is True

    def test_grounding_score_zero_for_empty_contexts(self):
        score = self.validator._compute_grounding_score("Some reasoning text", [])
        assert score == 0.0


class TestSynthesizerAgent:
    def setup_method(self):
        self.synthesizer = SynthesizerAgent()

    def test_extract_sources_deduplicates(self):
        contexts = [
            {"metadata": {"source": "report.pdf", "file_path": "/data/report.pdf"}, "score": 0.9},
            {"metadata": {"source": "report.pdf", "file_path": "/data/report.pdf"}, "score": 0.8},
            {"metadata": {"source": "filing.pdf", "file_path": "/data/filing.pdf"}, "score": 0.7},
        ]
        sources = self.synthesizer._extract_sources(contexts)
        assert len(sources) == 2

    def test_extract_sources_sorted_by_score(self):
        contexts = [
            {"metadata": {"source": "a.pdf", "file_path": ""}, "score": 0.5},
            {"metadata": {"source": "b.pdf", "file_path": ""}, "score": 0.9},
        ]
        sources = self.synthesizer._extract_sources(contexts)
        assert sources[0]["source"] == "b.pdf"

    def test_synthesize_returns_response_and_sources(self):
        contexts = [{"metadata": {"source": "doc.pdf", "file_path": ""}, "score": 0.8}]
        response, sources = self.synthesizer.synthesize(
            query="What is the revenue?",
            reasoning_outputs=["Revenue is $4.2 billion."],
            contexts=contexts,
        )
        assert "Revenue is $4.2 billion." in response
        assert len(sources) == 1
