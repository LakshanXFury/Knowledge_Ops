import config  # loads .env before anything creates an OpenAI client
from graph.build_graph import graph

thread = {"configurable": {"thread_id": "kb-session-1"}}

while True:
    question = input("You: ")
    if question.lower() in ("quit", "exit"):
        break
    result = graph.invoke({"messages": [question]}, config=thread)
    print("Bot:", result["final_answer"])
    print(f"(relevance={result['relevance_score']}, retries={result['retry_count']})")
    print("Sources:", {(d["source"], d["page"]) for d in result["retrieved_docs"]})