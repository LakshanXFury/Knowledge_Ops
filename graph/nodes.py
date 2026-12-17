import re
from langchain_openai import ChatOpenAI
from config import LLM_MODEL
from ingestion.vectorstore import search
from .state import KnowledgeOpsState

import asyncio
from agents import Runner
from agents_sdk.web_researcher import web_researcher_agent

llm = ChatOpenAI(model=LLM_MODEL)


def web_research(state: KnowledgeOpsState) -> dict:
    print("[web_research] knowledge base weak, asking web researcher")
    result = asyncio.run(Runner.run(web_researcher_agent, state["question"]))
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", "", result.final_output).strip()
    if text == "NOT FOUND":
        return {}  # keep the weak KB docs; synthesize will say "I don't know"
    return {"retrieved_docs": [{"text": text, "source": "web search", "page": "-"}]}

def _history(state, n=6):
    lines = []
    for m in state["messages"][:-1][-n:]:
        # drop citation lines so file names and page numbers can't leak into queries
        kept = [l for l in m.splitlines() if "source" not in l.lower()]
        lines.append(" ".join(kept))
    return "\n".join(lines)


def _format_docs(docs):
    return "\n\n".join(f"[{d['source']}, page {d['page']}]\n{d['text']}" for d in docs)


def prepare(state: KnowledgeOpsState) -> dict:
    question = state["messages"][-1]
    standalone = question
    if len(state["messages"]) > 1:
        response = llm.invoke(
            "If the latest question refers back to earlier turns (words like "
            "'those', 'it', 'that'), rewrite it as a standalone question using "
            "only the needed details from the conversation. Otherwise return it "
            "EXACTLY unchanged. Never add file names, page numbers, or topics "
            "unrelated to the question. Respond with only the question.\n\n"
            f"Conversation so far:\n{_history(state)}\n\n"
            f"Latest question: {question}"
        )
        standalone = response.content.strip()
        print(f"[standalone] {standalone}")
    return {"question": question, "query": standalone, "retry_count": 0}


def retrieve(state: KnowledgeOpsState) -> dict:
    return {"retrieved_docs": search(state["query"])}


def grade_relevance(state: KnowledgeOpsState) -> dict:
    response = llm.invoke(
        "Rate from 0 to 1 whether the context below contains ALL the information "
        "needed to fully answer the question. If the question asks for a list, "
        "score below 0.8 unless the context clearly looks complete. "
        "Respond with only a number.\n\n"
        f"Conversation so far:\n{_history(state)}\n\n"
        f"Question: {state['question']}\n\n"
        f"Context:\n{_format_docs(state['retrieved_docs'])}"
    )
    match = re.search(r"\d*\.?\d+", response.content)
    score = min(float(match.group()), 1.0) if match else 0.0
    print(f"[grade] score={score} retries={state['retry_count']}")
    return {"relevance_score": score}


def rewrite_query(state: KnowledgeOpsState) -> dict:
    response = llm.invoke(
        "The search query below failed to retrieve good results. Write a "
        "DIFFERENT query for the same question, using synonyms or related "
        "terms. It must not be identical to the failed query. Do not add "
        "file names or page numbers. Respond with only the query.\n\n"
        f"Question: {state['question']}\n"
        f"Failed query: {state['query']}"
    )
    new_query = response.content.strip()
    print(f"[rewrite] {new_query}")
    return {"query": new_query, "retry_count": state["retry_count"] + 1}


def synthesize(state: KnowledgeOpsState) -> dict:
    response = llm.invoke(
        "Answer the question using ONLY the context below. "
        "If the context doesn't contain the answer, say you don't know. "
        "Mention which source and page you used.\n\n"
        f"Conversation so far:\n{_history(state)}\n\n"
        f"Context:\n{_format_docs(state['retrieved_docs'])}\n\n"
        f"Question: {state['question']}"
    )
    return {"messages": [response.content], "final_answer": response.content}