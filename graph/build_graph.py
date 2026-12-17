from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from config import RELEVANCE_THRESHOLD, MAX_RETRIES
from .state import KnowledgeOpsState
from .nodes import prepare, retrieve, grade_relevance, rewrite_query, web_research, synthesize


def relevance_router(state: KnowledgeOpsState) -> str:
    if state["relevance_score"] >= RELEVANCE_THRESHOLD:
        return "synthesize"
    if state["retry_count"] < MAX_RETRIES:
        return "rewrite"
    return "web_research"  # out of retries, hand off to the web researcher


workflow = StateGraph(KnowledgeOpsState)
workflow.add_node("prepare", prepare)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade", grade_relevance)
workflow.add_node("rewrite", rewrite_query)
workflow.add_node("web_research", web_research)
workflow.add_node("synthesize", synthesize)

workflow.add_edge(START, "prepare")
workflow.add_edge("prepare", "retrieve")
workflow.add_edge("retrieve", "grade")
workflow.add_conditional_edges(
    "grade",
    relevance_router,
    {"synthesize": "synthesize", "rewrite": "rewrite", "web_research": "web_research"},
)
workflow.add_edge("rewrite", "retrieve")  # the loop
workflow.add_edge("web_research", "synthesize")
workflow.add_edge("synthesize", END)

graph = workflow.compile(checkpointer=MemorySaver())