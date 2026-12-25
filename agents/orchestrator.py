import logging
from typing import TypedDict, List, Dict, Any, Annotated
import operator

from langgraph.graph import StateGraph, END
from agents.planner import QueryPlannerAgent
from agents.retriever import RetrieverAgent
from agents.reasoner import FinancialReasonerAgent
from agents.validator import ValidatorAgent
from agents.synthesizer import SynthesizerAgent

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    query: str
    sub_queries: List[str]
    retrieved_contexts: Annotated[List[Dict], operator.add]
    reasoning_outputs: Annotated[List[str], operator.add]
    validation_passed: bool
    retry_count: int
    final_response: str
    sources: List[Dict[str, Any]]
    error: str


class FinancialOrchestrator:
    def __init__(self, config_path: str = "configs/rag_config.yaml"):
        self.planner = QueryPlannerAgent()
        self.retriever = RetrieverAgent(config_path)
        self.reasoner = FinancialReasonerAgent()
        self.validator = ValidatorAgent()
        self.synthesizer = SynthesizerAgent()
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(AgentState)

        workflow.add_node("planner", self._plan_node)
        workflow.add_node("retriever", self._retrieve_node)
        workflow.add_node("reasoner", self._reason_node)
        workflow.add_node("validator", self._validate_node)
        workflow.add_node("synthesizer", self._synthesize_node)

        workflow.set_entry_point("planner")

        workflow.add_edge("planner", "retriever")
        workflow.add_edge("retriever", "reasoner")
        workflow.add_conditional_edges(
            "validator",
            self._should_retry,
            {
                "synthesize": "synthesizer",
                "retry": "retry_counter",
            },
        )
        workflow.add_node("retry_counter", self._count_retry)
        workflow.add_edge("retry_counter", "retriever")
        workflow.add_edge("reasoner", "validator")
        workflow.add_edge("synthesizer", END)

        return workflow.compile()

    def _plan_node(self, state: AgentState) -> AgentState:
        logger.info(f"Planning query: {state['query']}")
        sub_queries = self.planner.decompose(state["query"])
        return {**state, "sub_queries": sub_queries}

    def _retrieve_node(self, state: AgentState) -> AgentState:
        logger.info(f"Retrieving context for {len(state['sub_queries'])} sub-queries")
        # A retry has to bring back something the first pass did not: the same
        # query over the same index returns the same chunks, so widen the net
        # instead of asking again.
        top_k = None
        if state.get("retry_count", 0) > 0:
            top_k = self.retriever.retriever.config["retrieval"]["top_k"] + 5
        all_contexts = []
        for sq in state["sub_queries"]:
            contexts = self.retriever.retrieve(sq, top_k=top_k)
            all_contexts.extend(contexts)
        unique_contexts = self._deduplicate_contexts(all_contexts)
        return {**state, "retrieved_contexts": unique_contexts}

    def _reason_node(self, state: AgentState) -> AgentState:
        logger.info("Reasoning over retrieved contexts")
        reasoning = self.reasoner.reason(
            query=state["query"],
            contexts=state["retrieved_contexts"],
        )
        return {**state, "reasoning_outputs": [reasoning]}

    def _validate_node(self, state: AgentState) -> AgentState:
        logger.info("Validating reasoning against source documents")
        is_valid = self.validator.validate(
            reasoning=state["reasoning_outputs"][-1],
            contexts=state["retrieved_contexts"],
        )
        return {**state, "validation_passed": is_valid}

    def _synthesize_node(self, state: AgentState) -> AgentState:
        logger.info("Synthesizing final response")
        response, sources = self.synthesizer.synthesize(
            query=state["query"],
            reasoning_outputs=state["reasoning_outputs"],
            contexts=state["retrieved_contexts"],
        )
        return {**state, "final_response": response, "sources": sources}

    def _count_retry(self, state: AgentState) -> AgentState:
        return {**state, "retry_count": state.get("retry_count", 0) + 1}

    def _should_retry(self, state: AgentState) -> str:
        """One retry at most.

        The validator's retry used to loop to the graph recursion limit, and
        each round re-ran the same retrieval, so it could not change the answer
        while it did spend another model call per round.
        """
        if state["validation_passed"] or state.get("retry_count", 0) >= 1:
            return "synthesize"
        return "retry"

    def _deduplicate_contexts(self, contexts: List[Dict]) -> List[Dict]:
        seen = set()
        unique = []
        for ctx in contexts:
            key = ctx["content"][:100]
            if key not in seen:
                seen.add(key)
                unique.append(ctx)
        return unique

    def run(self, query: str) -> Dict[str, Any]:
        initial_state = AgentState(
            query=query,
            sub_queries=[],
            retrieved_contexts=[],
            reasoning_outputs=[],
            validation_passed=False,
            retry_count=0,
            final_response="",
            sources=[],
            error="",
        )
        result = self.graph.invoke(initial_state)
        return {
            "answer": result["final_response"],
            "sources": result["sources"],
            "sub_queries": result["sub_queries"],
            # The chunks the answer was written from, so an answer can be
            # judged against its own retrieved evidence.
            "contexts": [
                {
                    "score": round(
                        float(ctx.get("rerank_score", ctx.get("score", 0.0))), 3
                    ),
                    "chunk_type": ctx["metadata"].get("chunk_type", "prose"),
                    "chunk_index": ctx["metadata"].get("chunk_index", -1),
                    "table_caption": ctx["metadata"].get("table_caption", ""),
                    "text": ctx["content"],
                }
                for ctx in result["retrieved_contexts"]
            ],
        }
