from typing import TypedDict, Annotated
import operator


class KnowledgeOpsState(TypedDict):
    messages: Annotated[list, operator.add]  # appends each turn
    question: str
    query: str
    retrieved_docs: list
    relevance_score: float   # used in step 3
    retry_count: int         # used in step 3
    final_answer: str