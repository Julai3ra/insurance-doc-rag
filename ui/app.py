import html
import re
import streamlit as st

from src.pipeline import GroundedRAGPipeline
from src.retriever import HybridRetriever

st.set_page_config(page_title="Insurance Doc RAG", layout="wide")
st.title("Insurance Document RAG with Citations")
st.caption("Hybrid BM25 + FAISS retrieval · Pydantic chunk citations · Abstention on missing evidence")


@st.cache_resource
def load_pipeline() -> GroundedRAGPipeline:
    retriever = HybridRetriever.from_jsonl_dir("data/processed")
    return GroundedRAGPipeline(retriever, min_dense_score=0.25, min_bm25_score=0.5)


pipeline = load_pipeline()
doc_ids = sorted({c.doc_id for c in pipeline.retriever.chunks})

with st.sidebar:
    st.header("Retrieval Controls")
    doc_filter = st.selectbox("Policy Draft Filter", ["All"] + doc_ids)
    latest_only = st.checkbox("Latest effective date only (R-05)", value=True)
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=6, value=3)

query = st.text_input(
    "Ask a policy or claims question",
    placeholder="e.g., What is the annual deductible or cataract co-pay?",
)

def highlight_terms(text: str, terms_text: str) -> str:
    safe = html.escape(text)
    tokens = {t for t in re.findall(r"[A-Za-z0-9₹%]{4,}", terms_text)}
    for tok in sorted(tokens, key=len, reverse=True)[:8]:
        safe = re.sub(
            rf"({re.escape(html.escape(tok))})",
            r"<mark style='background:#fff3a8;padding:0 2px;'>\1</mark>",
            safe,
            flags=re.IGNORECASE,
        )
    return safe.replace("\n", "<br>")


if st.button("Run Query") and query.strip():
    selected_doc = None if doc_filter == "All" else doc_filter
    response = pipeline.answer(
        query=query.strip(),
        top_k=top_k,
        doc_id_filter=selected_doc,
        latest_only=latest_only,
    )

    st.subheader(f"Status: `{response.status}`")
    if response.notes:
        st.info(response.notes)

    col_ans, col_src = st.columns([1.1, 1.2])
    with col_ans:
        st.markdown("### Structured JSON Output")
        st.json(response.model_dump())

    with col_src:
        st.markdown("### Highlighted Source Snippets")
        if not response.citations:
            st.write("No supporting chunks cited (clean abstention).")
        for cit in response.citations:
            chunk = pipeline.retriever.chunk_by_id.get(cit.chunk_id)
            with st.expander(
                f"{cit.chunk_id} · {cit.doc_id} · p.{cit.page} · {cit.section_or_clause}",
                expanded=True,
            ):
                if chunk:
                    st.caption(f"type={chunk.chunk_type} · sha256={chunk.sha256_hash[:12]}…")
                    highlighted = highlight_terms(chunk.content, query)
                    st.markdown(highlighted, unsafe_allow_html=True)