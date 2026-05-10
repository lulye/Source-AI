"""Streamlit chat UI for the RAG system.

Startup sequence (so the user never waits during a query):
    1. List files in documents/
    2. If files changed since last run -> auto-ingest (GPU-preferred embedding)
    3. Preload pipeline models (CPU embedder + CPU reranker + Ollama client)
    4. Health-check Ollama
    5. Show chat UI
"""
import io
import streamlit as st

from src.config import config
from src.rag_pipeline import RAGPipeline
from src.manifest import needs_reindex
from src.document_loader import SUPPORTED_EXTENSIONS
from ingest import ingest


# ---------- Page setup ----------
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide",
)


# ---------- Cached pipeline (loads models once per session) ----------
@st.cache_resource(show_spinner=False)
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


# ---------- Helpers ----------
def _list_files():
    config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        [f for f in config.DOCUMENTS_DIR.iterdir() if f.is_file()],
        key=lambda f: f.name,
    )


def _run_ingest(label: str = "📦 Indexing documents...") -> bool:
    """Run ingest with a streaming log block. Returns True on success."""
    log_buf = io.StringIO()
    with st.status(label, expanded=True) as status:
        log_area = st.empty()

        def streaming_log(msg):
            log_buf.write(str(msg) + "\n")
            log_area.code(log_buf.getvalue(), language=None)

        try:
            n = ingest(reset=True, log=streaming_log)
            status.update(label=f"✅ Indexed {n} chunks", state="complete")
            return True
        except Exception as e:
            status.update(label=f"❌ Indexing failed: {e}", state="error")
            return False


def _render_sources(sources):
    if not sources:
        return
    with st.expander(f"📎 Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            meta = s.get("metadata", {}) or {}
            src = meta.get("source", "?")
            page = meta.get("page_number", "")
            score = s.get("rerank_score", 0.0)
            header = f"**[{i}] {src}**"
            if page not in ("", None):
                header += f"  · page {page}"
            header += f"  · rerank score: {score:.3f}"
            st.markdown(header)
            preview = s["text"]
            if len(preview) > 600:
                preview = preview[:600] + "…"
            st.text(preview)
            st.divider()


# ---------- Setup ----------
config.DATA_DIR.mkdir(parents=True, exist_ok=True)
config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------- Sidebar (always visible) ----------
with st.sidebar:
    st.header("⚙️ Setup")
    files = _list_files()
    st.write(f"**Documents folder:** `{config.DOCUMENTS_DIR}/`")
    if files:
        st.write(f"Found **{len(files)}** file(s):")
        for f in files:
            st.write(f"• {f.name}")
    else:
        st.warning("Folder is empty. Drop documents into it.")

    st.divider()
    manual_reindex = st.button(
        "🔁 Force re-index",
        use_container_width=True,
        disabled=not files,
        help="Rebuild the index even if no files changed.",
    )

    st.divider()
    st.subheader("Models (local)")
    st.code(
        f"Embedder:  {config.EMBEDDING_MODEL}\n"
        f"  ingest device:  {config.INGEST_EMBED_DEVICE}\n"
        f"  query device:   {config.QUERY_EMBED_DEVICE}\n"
        f"Reranker:  {config.RERANKER_MODEL}  (device: {config.RERANK_DEVICE})\n"
        f"LLM:       {config.LLM_MODEL}",
        language=None,
    )

    st.divider()
    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------- Main area ----------
st.title("📚 RAG Document Assistant")
st.caption(
    "Drop documents into `documents/`, and chat. "
    "On startup, models are preloaded and changed files are re-indexed automatically."
)


# 1. Need files
if not files:
    st.info("👈 Drop some files into the `documents/` folder, then refresh.")
    st.stop()


# 2. Auto-ingest if files changed (or user clicked the force button)
auto_needed = needs_reindex(
    config.DOCUMENTS_DIR, config.MANIFEST_PATH, SUPPORTED_EXTENSIONS
)
if manual_reindex or auto_needed:
    # The pipeline holds an in-memory BM25 index; clear cache so it reloads after ingest.
    load_pipeline.clear()
    ok = _run_ingest()
    if not ok:
        st.stop()
    # Rerun: the next pass will skip ingest (manifest is fresh) and proceed to model load.
    st.rerun()


# 3. Preload pipeline models (embedder + reranker + Ollama client)
with st.status("🧠 Loading models...", expanded=False) as status:
    try:
        pipeline = load_pipeline()
        status.update(label="✅ Models ready", state="complete")
    except Exception as e:
        status.update(label=f"❌ Failed to load models: {e}", state="error")
        st.stop()


# 4. LLM health check
ok, err = pipeline.llm.check()
if not ok:
    st.error(err)
    st.stop()


# 5. Chat UI
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            _render_sources(msg["sources"])

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching & reranking..."):
            stream, sources = pipeline.stream_answer(prompt)

        placeholder = st.empty()
        full = ""
        try:
            for token in stream:
                full += token
                placeholder.markdown(full + " ▌")
            placeholder.markdown(full)
        except Exception as e:
            placeholder.error(f"Generation error: {e}")
            full = f"_Error: {e}_"

        _render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": full, "sources": sources}
    )