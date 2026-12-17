# 📚 Knowledge Ops Assistant

A self-correcting **RAG agent** that answers questions from your own documents, and when your documents aren't enough, retries with a better query and then falls back to live web research instead of guessing.

Built with **LangGraph**, the **OpenAI Agents SDK**, **Chroma**, and **MCP**, with a Streamlit chat UI.

<!-- Add a demo GIF here: the "latest Playwright version" question showing retries, then the web fallback -->
![Demo](docs/demo.gif)

---

## What problem does this solve?

Basic RAG ("search the documents, then answer") fails silently. If retrieval returns weak chunks, the model either hallucinates or gives a confident but incomplete answer, and the user can't tell the difference.

This project adds a control loop around retrieval so the system can **notice when its evidence is weak** and do something about it:

1. Resolve vague follow-ups ("which of those...") into standalone questions *before* searching.
2. Grade whether the retrieved chunks can actually answer the question.
3. Rewrite the query and retry if they can't.
4. Hand off to a web research agent if retries are exhausted.
5. Say "I don't know" rather than invent an answer when nothing works.

Every answer shows its sources and *how* it was produced (knowledge base, self-corrected, or web fallback).

---

## How it works

### The flow

```mermaid
flowchart TD
    A([User question]) --> B[prepare<br/>resolve follow-ups into a standalone query]
    B --> C[retrieve<br/>top-k chunks from Chroma]
    C --> D[grade<br/>LLM scores 0-1: can this answer the question?]
    D -->|score >= threshold| G[synthesize<br/>answer from context + cite sources]
    D -->|score low, retries left| E[rewrite<br/>generate a different search query]
    E --> C
    D -->|score low, retries exhausted| F[web_research<br/>OpenAI Agents SDK agent + web search]
    F --> G
    G --> H([Answer + sources])
```

### Step by step

**0. Ingestion (run once).** Documents in `data/documents/` (PDF, Markdown, text) are read, split into overlapping chunks (800 characters, 150 overlap), embedded with `text-embedding-3-small`, and stored in a persistent Chroma vector database. Re-running ingestion is safe because chunks are upserted by ID.

**1. `prepare`.** On follow-up turns, an LLM rewrites the question into a standalone one, resolving words like "those" or "it" using the conversation. If the question doesn't refer back to anything, it's passed through unchanged. Per-turn counters are reset here.

**2. `retrieve`.** The query is embedded and the closest chunks are fetched from Chroma by cosine similarity.

**3. `grade`.** An LLM rates from 0 to 1 whether the retrieved context contains *all* the information needed to answer the question.

**4. Conditional routing.** This is where the graph branches:
- **Score ≥ threshold:** go straight to `synthesize`.
- **Score low and retries remain:** go to `rewrite`, which writes a *different* query (synonyms, related terms) and loops back to `retrieve`.
- **Score low and no retries left:** go to `web_research`.

**5. `web_research`.** A LangGraph node calls an **OpenAI Agents SDK** agent equipped with `WebSearchTool`. If the web has nothing reliable, the agent returns `NOT FOUND` and the knowledge-base context is kept, so the final answer is an honest "I don't know".

**6. `synthesize`.** The answer is generated using *only* the gathered context, with the source file and page cited. The answer is appended to the conversation state.

**7. Memory.** LangGraph's `MemorySaver` checkpoints state per `thread_id`, so each conversation remembers earlier turns. Starting a new conversation in the UI creates a new thread.

### Why each tool is used

| Tool | Role | Why this one |
|------|------|--------------|
| **LangGraph** | Orchestrates the retrieve → grade → retry loop with conditional edges and memory | The workflow is a state machine with loops and branches, not a linear chain |
| **OpenAI Agents SDK** | The web researcher agent | A self-contained tool-using agent that slots in as a single node |
| **Chroma** | Local persistent vector store | Zero-infrastructure, good for a self-contained project |
| **MCP (FastMCP)** | Exposes the knowledge base as tools for any MCP client | Makes retrieval reusable outside this app (Claude Desktop, other agents) |
| **Streamlit** | Chat UI | Fast to build; shows the agent's decisions to the user |

---

## Example behaviour

| Question | Path taken | Result |
|----------|-----------|--------|
| *"What automation tools does he use?"* | Retrieve → grade (high) → answer | Answered from the document, with source and page |
| *"Which of those did he use at 'Company Name' ?"* | `prepare` expands "those" into the tool list → retrieve → answer | Correct follow-up using conversation memory |
| *"Does he know Java?"* | Retrieve → grade → answer | "Not mentioned" and lists the languages that *are* in the document |
| *"What is the latest stable version of Playwright?"* | Retrieve (low) → rewrite ×2 → web fallback | Answer sourced from web search |
| *"What is his favorite food?"* | Retrieve (low) → rewrite ×2 → web fallback → nothing found | "I don't know", with no fabricated answer |

Each answer in the UI carries a badge: ✅ from knowledge base, 🔁 self-corrected, or 🌐 web fallback, plus an expandable "How I answered" panel with the relevance score, retry count, and sources.

<!-- Add screenshots here: one per badge colour -->

---

## Project structure

```
Knowledge_Ops/
├── app.py                    # Streamlit chat UI
├── main.py                   # CLI chat loop
├── config.py                 # models, chunking, thresholds (loads .env)
├── data/documents/           # your source documents
├── chroma_db/                # generated vector store (gitignored)
├── ingestion/
│   ├── loader.py             # read and chunk documents
│   ├── vectorstore.py        # embed, store, and search with Chroma
│   └── ingest.py             # one-off indexing script
├── graph/
│   ├── state.py              # shared graph state
│   ├── nodes.py              # prepare, retrieve, grade, rewrite, web_research, synthesize
│   └── build_graph.py        # nodes, conditional edges, memory
├── agents_sdk/
│   └── web_researcher.py     # OpenAI Agents SDK web research agent
├── mcp_server/
│   └── knowledge_server.py   # MCP server exposing the knowledge base
└── tests/
    └── test_mcp.py           # MCP client smoke test
```

---

## Getting started

### Prerequisites
- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key

### Setup

```bash
git clone https://github.com/LakshanXFury/Knowledge_Ops
cd Knowledge_Ops
uv sync
```

Create a `.env` file next to `config.py`:

```
OPENAI_API_KEY=your-key-here
```

### 1. Add documents and index them

Put PDFs, `.md`, or `.txt` files in `data/documents/`, then:

```bash
uv run python -m ingestion.ingest
```

### 2. Run the chat UI

```bash
uv run python -m streamlit run app.py
```

### 3. Or use the CLI

```bash
uv run python main.py
```

### 4. Use the MCP server

Check it with the included test client:

```bash
uv run python tests/test_mcp.py
```

The server exposes two tools: `search_knowledge_base` and `list_indexed_sources`.

To use it from Claude Desktop, add this to its MCP config (use your own absolute paths):

```json
{
  "mcpServers": {
    "knowledge-base": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "mcp_server.knowledge_server"],
      "cwd": "/path/to/Knowledge_Ops"
    }
  }
}
```

---

## Configuration

All tunables live in `config.py`:

| Setting | Purpose |
|---------|---------|
| `LLM_MODEL` | Model used for grading, rewriting, and answering |
| `EMBEDDING_MODEL` | Embedding model for chunks and queries |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Chunking behaviour |
| `TOP_K` | Number of chunks retrieved per query |
| `RELEVANCE_THRESHOLD` | Minimum grade to accept retrieval without retrying |
| `MAX_RETRIES` | Query rewrites allowed before the web fallback |

---

## Known limitations and trade-offs

- **The grader can only judge what it sees.** If the relevant chunk was never retrieved, the grader can't know the answer is incomplete. Raising `TOP_K` helps on small corpora; on larger ones a reranker would be the proper fix.
- **LLM self-grading is imperfect.** Scores are a useful signal, not ground truth, and the threshold needs tuning per corpus.
- **Small demo corpus.** The retry loop is most visible with out-of-scope questions; a larger multi-document knowledge base would exercise retrieval quality more.
- **Web results are unverified.** The web fallback returns whatever search finds, so answers sourced from it should be treated with more caution than document-grounded ones.
- **MCP exposes retrieval only.** The full graph isn't exposed over MCP because its web fallback runs its own event loop; clients get raw retrieval and do their own reasoning.

## Possible improvements

- Reranking (cross-encoder) after retrieval
- Hybrid search (keyword + vector)
- Multi-document ingestion with per-document filters
- Answer-faithfulness check after synthesis
- Streaming responses in the UI
- Evaluation set with automated retrieval and answer-quality metrics

---

## Tech stack

Python · LangGraph · OpenAI Agents SDK · LangChain (OpenAI wrappers) · ChromaDB · OpenAI GPT and embeddings · Model Context Protocol (FastMCP) · Streamlit · uv
