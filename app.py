import uuid
import streamlit as st
import config  # loads .env first
from graph.build_graph import graph
from ingestion.vectorstore import get_collection

st.set_page_config(page_title="Knowledge Ops", page_icon="📚", layout="centered")

# ---------- styling ----------
st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .hero {
    padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem;
    background: linear-gradient(135deg, #1e1b4b 0%, #4338ca 55%, #6d28d9 100%);
    box-shadow: 0 8px 30px rgba(67, 56, 202, 0.35);
    border: 1px solid rgba(255,255,255,.12);
    }
    .hero, .hero * {color: #ffffff !important;}
    .hero h1 {margin: 0; font-size: 2rem;}
    .hero p {margin: .3rem 0 0 0; opacity: .9;}
    .chips {margin-top: .8rem;}
    .chip {
        display: inline-block; padding: .2rem .7rem; margin: .15rem .25rem .15rem 0;
        border-radius: 999px; font-size: .75rem; font-weight: 600;
        background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.3);
    }
    .badge {
        display: inline-block; padding: .2rem .75rem; border-radius: 999px;
        font-size: .78rem; font-weight: 600; margin-bottom: .5rem;
    }
    .badge-kb   {background: rgba(46,204,113,.15); color: #2ecc71; border: 1px solid #2ecc71;}
    .badge-retry{background: rgba(241,196,15,.15); color: #f1c40f; border: 1px solid #f1c40f;}
    .badge-web  {background: rgba(52,152,219,.15); color: #3498db; border: 1px solid #3498db;}
    [data-testid="stChatMessage"] {
        border-radius: 14px; padding: .8rem 1rem; margin-bottom: .6rem;
        border: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] {border-right: 1px solid rgba(255,255,255,.08);}
    div.stButton > button {
        border-radius: 12px; border: 1px solid rgba(106,76,255,.6);
        transition: all .15s ease;
    }
    div.stButton > button:hover {
        border-color: #00c2ff; transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(0,194,255,.25);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>📚 Knowledge Ops Assistant</h1>
        <p>Ask your documents anything. When they fall short, it self-corrects, then searches the web.</p>
        <div class="chips">
            <span class="chip">RAG · Chroma</span>
            <span class="chip">LangGraph</span>
            <span class="chip">OpenAI Agents SDK</span>
            <span class="chip">MCP</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- session ----------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []

# ---------- sidebar ----------
with st.sidebar:
    st.header("📂 Knowledge base")
    metas = get_collection().get()["metadatas"]
    kb_files = sorted({m["source"] for m in metas})
    if kb_files:
        for f in kb_files:
            st.markdown(f"- 📄 {f}")
        c1, c2 = st.columns(2)
        c1.metric("Files", len(kb_files))
        c2.metric("Chunks", len(metas))
    else:
        st.write("No documents indexed")

    st.divider()
    st.subheader("How it works")
    st.markdown(
        "1. 🔎 Retrieve matching chunks\n"
        "2. 🧪 Grade their relevance\n"
        "3. 🔁 Rewrite the query and retry\n"
        "4. 🌐 Fall back to web research\n"
        "5. 💬 Answer with sources"
    )
    st.divider()
    if st.button("🗑️ New conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()


# ---------- helpers ----------
def route_badge(retries: int, used_web: bool) -> str:
    if used_web:
        return '<span class="badge badge-web">🌐 Web fallback</span>'
    if retries > 0:
        return f'<span class="badge badge-retry">🔁 Self-corrected ({retries} retries)</span>'
    return '<span class="badge badge-kb">✅ From knowledge base</span>'


def render_details(meta: dict):
    with st.expander("🔍 How I answered"):
        c1, c2, c3 = st.columns(3)
        c1.metric("KB relevance", meta["score"])
        c2.metric("Retries", meta["retries"])
        c3.metric("Web used", "Yes" if meta["used_web"] else "No")
        st.caption("Sources: " + ", ".join(meta["sources"]))


# ---------- empty state: example questions ----------
if not st.session_state.history:
    st.markdown("#### Try one of these")
    examples = [
        "What automation tools does he use?",
        "What certifications does he have?",
        "What is the latest stable version of Playwright?",
    ]
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(ex, use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

# ---------- chat history ----------
for msg in st.session_state.history:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
        if msg.get("meta"):
            st.markdown(
                route_badge(msg["meta"]["retries"], msg["meta"]["used_web"]),
                unsafe_allow_html=True,
            )
        st.markdown(msg["content"])
        if msg.get("meta"):
            render_details(msg["meta"])

# ---------- new question ----------
question = st.chat_input("Ask about your documents") or st.session_state.pop("pending", None)

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Retrieving, grading, thinking..."):
            result = graph.invoke(
                {"messages": [question]},
                config={"configurable": {"thread_id": st.session_state.thread_id}},
            )
        docs = result["retrieved_docs"]
        meta = {
            "score": result["relevance_score"],
            "retries": result["retry_count"],
            "used_web": any(d["source"] == "web search" for d in docs),
            "sources": sorted({f"{d['source']} (page {d['page']})" for d in docs}),
        }
        st.markdown(route_badge(meta["retries"], meta["used_web"]), unsafe_allow_html=True)
        st.markdown(result["final_answer"])
        render_details(meta)

    st.session_state.history.append(
        {"role": "assistant", "content": result["final_answer"], "meta": meta}
    )