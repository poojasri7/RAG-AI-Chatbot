import os
import streamlit as st

from src.rag_pipeline import (
    load_csv_as_documents,
    chunk_documents,
    build_vector_store,
    load_vector_store,
    build_qa_chain,
    query_chain,
)

st.set_page_config(
    page_title="ML Research RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "data", "ml_papers.csv")
CHROMA_DIR = "./chroma_db"

SAMPLE_QUESTIONS = [
    "What is Retrieval-Augmented Generation and how does it work?",
    "How does LoRA reduce the number of trainable parameters?",
    "What is the Transformer architecture and why is attention important?",
    "How does RLHF improve language model behavior?",
    "Compare BERT and GPT-3 approaches to language modeling.",
    "What are diffusion models and how does Stable Diffusion use them?",
]

st.markdown("""
<style>
[data-testid="stSidebar"] { background-color: #111827; }
.source-pill {
    display: inline-block;
    background: #1e3a5f;
    border: 1px solid #2d5986;
    border-radius: 6px;
    padding: 6px 12px;
    margin: 3px 2px;
    font-size: 0.78rem;
    color: #93c5fd;
}
.source-pill .year { color: #6b7280; font-size: 0.72rem; }
.source-pill .cat { color: #34d399; font-size: 0.70rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

for k, v in {"messages": [], "chain": None, "index_ready": False, "pending_q": None}.items():
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.markdown("## 🧠 ML Research RAG")
    st.caption("Ask questions about 20+ foundational ML/AI papers")

    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    model = st.selectbox("Model", ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o"])

    st.divider()
    st.markdown("**📚 Knowledge Base**")

    use_default = st.checkbox("Use built-in ML papers dataset", value=True)
    uploaded_csv = None
    if not use_default:
        uploaded_csv = st.file_uploader("Upload custom CSV", type=["csv"])

    col1, col2 = st.columns(2)
    with col1:
        build_btn = st.button("🔨 Build Index", use_container_width=True, type="primary")
    with col2:
        load_btn = st.button("📂 Load Index", use_container_width=True)

    status = "✅ Ready" if st.session_state.index_ready else "⏳ Not built"
    st.caption(f"Index status: {status}")

    st.divider()
    st.markdown("**💡 Sample Questions**")
    for q in SAMPLE_QUESTIONS:
        label = q[:55] + "…" if len(q) > 55 else q
        if st.button(label, key=f"sq_{q[:20]}", use_container_width=True):
            st.session_state.pending_q = q

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        if st.session_state.chain:
            st.session_state.chain.memory.clear()
        st.rerun()

if build_btn:
    if not api_key:
        st.sidebar.error("API key required.")
    else:
        with st.spinner("Building index…"):
            try:
                if uploaded_csv:
                    import tempfile
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                        tmp.write(uploaded_csv.getbuffer())
                        csv_path = tmp.name
                else:
                    csv_path = DEFAULT_CSV

                docs = load_csv_as_documents(csv_path)
                chunks = chunk_documents(docs)
                vs = build_vector_store(chunks, api_key, persist_dir=CHROMA_DIR)
                st.session_state.chain = build_qa_chain(vs, api_key, model=model)
                st.session_state.index_ready = True
                st.session_state.messages = []
                st.sidebar.success(f"Index built from {len(docs)} papers!")
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Error: {e}")

if load_btn:
    if not api_key:
        st.sidebar.error("API key required.")
    elif not os.path.exists(CHROMA_DIR):
        st.sidebar.error("No saved index found. Build one first.")
    else:
        with st.spinner("Loading index…"):
            try:
                vs = load_vector_store(api_key, persist_dir=CHROMA_DIR)
                st.session_state.chain = build_qa_chain(vs, api_key, model=model)
                st.session_state.index_ready = True
                st.sidebar.success("Index loaded!")
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Error: {e}")

st.title("🧠 ML Research Assistant")
st.caption("RAG-powered chatbot over foundational ML/AI papers · LangChain · ChromaDB · OpenAI")

if not st.session_state.index_ready:
    st.info("👈 Enter your API key and click **Build Index** to get started.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 {len(msg['sources'])} source paper(s)", expanded=False):
                for s in msg["sources"]:
                    st.markdown(
                        f'<div class="source-pill">'
                        f'<strong>{s["title"]}</strong> — {s["authors"]}'
                        f'<br><span class="cat">{s["category"]}</span> '
                        f'<span class="year">{s["year"]}</span>'
                        f'<br><small>{s["snippet"][:180]}…</small>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

prompt = st.chat_input("Ask about ML papers, methods, architectures…")
if st.session_state.pending_q and not prompt:
    prompt = st.session_state.pending_q
    st.session_state.pending_q = None

if prompt:
    if not st.session_state.index_ready or st.session_state.chain is None:
        st.warning("Build the index first using the sidebar.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                result = query_chain(st.session_state.chain, prompt)

            st.markdown(result["answer"])

            if result["sources"]:
                with st.expander(f"📎 {len(result['sources'])} source paper(s)", expanded=True):
                    for s in result["sources"]:
                        st.markdown(
                            f'<div class="source-pill">'
                            f'<strong>{s["title"]}</strong> — {s["authors"]}'
                            f'<br><span class="cat">{s["category"]}</span> '
                            f'<span class="year">{s["year"]}</span>'
                            f'<br><small>{s["snippet"][:180]}…</small>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })
