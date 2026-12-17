from agents import Agent, WebSearchTool
from config import LLM_MODEL

web_researcher_agent = Agent(
    name="Web Researcher",
    instructions=(
        "Answer the question using web search, in one short factual paragraph. "
        "No markdown links. If the question is about a private person or "
        "document and no reliable public information exists, reply exactly: "
        "NOT FOUND."
    ),
    tools=[WebSearchTool()],
    model=LLM_MODEL,
)