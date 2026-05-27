import io
import streamlit as st
import pandas as pd

from src.config import config
from src.rag_pipeline import RAGPipeline
from src.manifest import needs_reindex
from src.document_loader import SUPPORTED_EXTENSIONS
from ingest import ingest

# ---------- Page setup ----------
st.set_page_config(
    page_title="RAG Evaluation System",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


def _list_files():
    config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        [f for f in config.DOCUMENTS_DIR.iterdir() if f.is_file()],
        key=lambda f: f.name,
    )


def _run_ingest(label: str = "Ingesting & Enriching Documents...") -> bool:
    log_buf = io.StringIO()
    with st.status(label, expanded=True) as status:
        log_area = st.empty()

        def streaming_log(msg):
            log_buf.write(str(msg) + "\n")
            log_area.code(log_buf.getvalue(), language=None)

        try:
            n = ingest(reset=True, log=streaming_log)
            status.update(label=f"Rich Indexing Complete: {n} Chunks Built", state="complete")
            return True
        except Exception as e:
            status.update(label=f"Ingestion Fault: {e}", state="error")
            return False


def _render_sources_list(sources, is_composite=False, key_prefix="src"):
    if not sources:
        st.info("No candidates returned in this pipeline stage.")
        return
    for i, s in enumerate(sources, 1):
        meta = s.get("metadata", {}) or {}
        src = meta.get("source", "?")
        page = meta.get("page_number", "")
        
        header = f"##### **[{i}]** `{src}`"
        if page not in ("", None):
            header += f" · page {page}"
        
        if is_composite:
            header += f"  → **[Composite Rank Score: {s.get('composite_score', 0.0):.3f}]**"
        else:
            score_val = s.get('rrf_score') or s.get('rerank_score') or s.get('score') or 0.0
            header += f"  → [Raw Hybrid RRF Score: {score_val:.3f}]"
            
        st.markdown(header)
        
        # Display custom scientific metadata extractions
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Zipf Rarity", f"{meta.get('zipf_rarity_score', 0.0):.2f}")
        c2.metric("TF-IDF Importance", f"{meta.get('tf_idf_importance', 0.0):.2f}")
        c3.metric("Info Density", f"{meta.get('information_density', 0.0):.2f}")
        c4.metric("Structure Weight", f"{meta.get('structural_importance', 0.0):.2f}")
        
        st.caption(f"**Identified Entities:** {meta.get('named_entities', 'None')} | **Keywords:** {meta.get('keywords', 'None')}")
        st.text_area("Chunk Content", s["text"], height=90, disabled=True, key=f"txt_{key_prefix}_{i}_{is_composite}")
        st.divider()


def _build_metadata_dataframe(hits, score_key="score"):
    """Helper utility to turn structured chunk lists into viewable table matrices safely."""
    rows = []
    for idx, hit in enumerate(hits, 1):
        meta = hit.get("metadata", {}) or {}
        
        # Extract explicit key or safely fall back to basic scoring metrics
        score_val = hit.get(score_key) or hit.get("score") or 0.0
            
        rows.append({
            "Rank": idx,
            "Score": round(float(score_val), 4),
            "Source File": meta.get("source", "Unknown"),
            "Page": meta.get("page_number", "-"),
            "Zipf Score": round(meta.get("zipf_rarity_score", 0.0), 2),
            "TF-IDF Impact": round(meta.get("tf_idf_importance", 0.0), 2),
            "Density": round(meta.get("information_density", 0.0), 2),
            "Structural Weight": round(meta.get("structural_importance", 0.0), 2),
            "Text Preview": hit["text"][:120] + "..." if len(hit["text"]) > 120 else hit["text"]
        })
    return pd.DataFrame(rows)


# Ensure directories exist
config.DATA_DIR.mkdir(parents=True, exist_ok=True)
config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Sidebar Configurations ----------
with st.sidebar:
    st.header("Uploaded Documents")
    files = _list_files()
    st.write(f"**Target Directory:** `{config.DOCUMENTS_DIR}/`")
    if files:
        for f in files:
            st.write(f"• {f.name}")
    else:
        st.warning("Empty files. Please add documents.")

    st.divider()
    manual_reindex = st.button("Rebuild Metadata Indices", use_container_width=True, disabled=not files)

    st.divider()
    st.subheader("Models:")
    st.code(
        f"Embedder: {config.EMBEDDING_MODEL}\n"
        f"Reranker: {config.RERANKER_MODEL}\n"
        f"LLM Node: {config.LLM_MODEL}",
        language=None,
    )

st.title("RAG Evaluation System")

if not files:
    st.info("Please populate data records inside the local folder `documents/` to start analysis.")
    st.stop()

# Auto-ingest system monitoring
if manual_reindex or needs_reindex(config.DOCUMENTS_DIR, config.MANIFEST_PATH, SUPPORTED_EXTENSIONS):
    load_pipeline.clear()
    if _run_ingest():
        st.rerun()
    st.stop()

with st.spinner("Preloading local model elements..."):
    pipeline = load_pipeline()

# Verify inference runtime availability
ok, err = pipeline.llm.check()
if not ok:
    st.error(err)
    st.stop()

# ---------- Setup Workspaces via Tab Widgets ----------
tab_chat, tab_evaluation = st.tabs(["Production Chat Model", "Retrieval Tuning Sandbox"])

# --- TAB 1: Chat Workspace ---
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Show Grounding Document Context"):
                    _render_sources_list(msg["sources"], is_composite=True, key_prefix="chat_hist")

    if prompt := st.chat_input("Submit query to test generation quality..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving pipeline nodes..."):
                stream, sources = pipeline.stream_answer(prompt)

            placeholder = st.empty()
            full = ""
            for token in stream:
                full += token
                placeholder.markdown(full + " ▌")
            placeholder.markdown(full)
            
            with st.expander("Show Grounding Document Context"):
                _render_sources_list(sources, is_composite=True, key_prefix="chat_curr")

        st.session_state.messages.append({"role": "assistant", "content": full, "sources": sources})

# --- TAB 2: Evaluation Workspace (Chunks & Metadata Focus) ---
with tab_evaluation:
    st.header("Linear Weights & Retrieval Inspection Matrix")
    st.markdown("Modify the sliders below to alter calculations. Results update instantly to reveal structural data tracking.")
    
    # Weight settings
    col_w1, col_w2, col_w3 = st.columns(3)
    w_cross = col_w1.slider("Neural Cross Encoder Weight", 0.0, 1.0, config.DEFAULT_WEIGHTS["w_cross_encoder"], 0.05)
    w_zipf = col_w2.slider("Zipf Rarity Scalar Weight", 0.0, 1.0, config.DEFAULT_WEIGHTS["w_zipf_rarity"], 0.05)
    w_tfidf = col_w3.slider("Global TF-IDF Weight", 0.0, 1.0, config.DEFAULT_WEIGHTS["w_tf_idf"], 0.05)
    
    col_w4, col_w5, col_w6 = st.columns(3)
    w_dense = col_w4.slider("Information Density Weight", 0.0, 1.0, config.DEFAULT_WEIGHTS["w_info_density"], 0.05)
    w_struct = col_w5.slider("Structural Importance Weight", 0.0, 1.0, config.DEFAULT_WEIGHTS["w_structural_importance"], 0.05)
    eval_top_k = col_w6.slider("Retrieval Candidate Pool Limit (Top K)", 1, 20, config.RERANK_TOP_K, 1)

    # Normalize weights smoothly to sum to 1.0
    total_w = w_cross + w_zipf + w_tfidf + w_dense + w_struct
    if total_w == 0:
        total_w = 1.0
        w_cross = 1.0
        
    normalized_weights = {
        "w_cross_encoder": w_cross / total_w,
        "w_zipf_rarity": w_zipf / total_w,
        "w_tf_idf": w_tfidf / total_w,
        "w_info_density": w_dense / total_w,
        "w_structural_importance": w_struct / total_w
    }

    st.divider()
    eval_query = st.text_input("Enter Evaluation Target Query", placeholder="Type a specific query phrase here to trace scoring behavior...")

    if eval_query:
        with st.spinner("Compiling algorithmic retrieval streams..."):
            # 1. BEFORE RERANKING: Safely hit your exact hybrid retriever module
            before_rerank_hits = pipeline.retriever.retrieve(
                eval_query,
                vector_top_k=config.VECTOR_TOP_K,
                bm25_top_k=config.BM25_TOP_K,
                fusion_top_k=config.FUSION_TOP_K,
                rrf_k=config.RRF_K
            )
            before_rerank_hits = before_rerank_hits[:eval_top_k]
            
            # 2. AFTER RERANKING: Fetch the final weighted pipeline outputs
            after_rerank_hits = pipeline.search(eval_query, custom_weights=normalized_weights, top_k=eval_top_k)

        # ---------- Global Metadata Spreadsheet Visualizations ----------
        st.subheader("Complete Metadata Matrix Comparison Table")
        tab_table_before, tab_table_after = st.tabs(["Raw Hybrid Retrieval Matrix (Stage 1)", "Post-Weighted Metadata Matrix (Stage 2)"])
        
        with tab_table_before:
            # Pass explicit key used by your hybrid retriever module
            st.dataframe(_build_metadata_dataframe(before_rerank_hits, score_key="rrf_score"), use_container_width=True)
            
        with tab_table_after:
            # Pass explicit key used by your composite computation layer
            st.dataframe(_build_metadata_dataframe(after_rerank_hits, score_key="composite_score"), use_container_width=True)

        st.divider()

        # ---------- Side-By-Side Visual Chunk Comparison ----------
        st.subheader("Before vs After Reranking")
        layout_left, layout_right = st.columns(2)
        
        with layout_left:
            st.markdown("### Stage 1: Before Reranking")
            st.caption("Raw hybrid candidate pool extracted directly from Vector + BM25 stores using RRF.")
            _render_sources_list(before_rerank_hits, is_composite=False, key_prefix="eval_bef")
            
        with layout_right:
            st.markdown("### Stage 2: After Reranking")
            st.caption("Ordered data clusters after scoring via your metadata weights and Cross-Encoder.")
            _render_sources_list(after_rerank_hits, is_composite=True, key_prefix="eval_aft")