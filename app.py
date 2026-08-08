"""
app.py
Streamlit front-end for SciRAG — Scientific Literature Research Assistant.

Run with:
    streamlit run app.py
"""
import os
import tempfile

import streamlit as st

from src.rag_pipeline import RAGPipeline

st.set_page_config(page_title="SciRAG — Scientific Literature Assistant", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model and generator (first run only)...")
def get_pipeline():
    return RAGPipeline()


def main():
    st.title("📄 SciRAG — Scientific Literature Research Assistant")
    st.caption("Ask questions. Retrieve evidence. Explore scientific literature.")

    pipeline = get_pipeline()

    with st.sidebar:
        st.header("📚 Document Management")
        uploaded_files = st.file_uploader(
            "Upload research papers (PDF)", type=["pdf"], accept_multiple_files=True
        )
        top_k = st.slider("Top-K retrieved passages", 1, 10, 5)
        chunk_size = st.slider("Chunk size (chars)", 300, 1500, 800, step=100)
        overlap = st.slider("Chunk overlap (chars)", 0, 400, 150, step=50)

        if st.button("📥 Process Documents", use_container_width=True) and uploaded_files:
            with st.spinner("Extracting text, chunking, and embedding..."):
                tmp_paths = []
                for f in uploaded_files:
                    tmp_path = os.path.join(tempfile.gettempdir(), f.name)
                    with open(tmp_path, "wb") as out:
                        out.write(f.read())
                    tmp_paths.append(tmp_path)
                stats = pipeline.ingest(tmp_paths, chunk_size=chunk_size, overlap=overlap)
            st.success(
                f"Indexed {stats['papers_added']} paper(s), "
                f"{stats['chunks_added']} chunk(s) added "
                f"(total in index: {stats['total_chunks']})."
            )

        st.divider()
        st.subheader("Indexed papers")
        indexed_papers = sorted({c.paper_name for c in pipeline.vector_store.chunks})
        if indexed_papers:
            for p in indexed_papers:
                st.markdown(f"- {p}")
        else:
            st.caption("No papers indexed yet.")

        st.divider()
        backend = os.environ.get("LLM_BACKEND", "local")
        st.caption(f"LLM backend: **{backend}** (set `LLM_BACKEND` env var to switch)")

        if st.button("🗑️ Clear conversation", use_container_width=True):
            pipeline.reset_history()
            st.session_state.messages = []

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📑 Sources"):
                    for s in msg["sources"]:
                        st.markdown(
                            f"**{s['paper']}** — p.{s['page']} (score: {s['score']})\n\n> {s['excerpt']}"
                        )

    if question := st.chat_input("Ask a question about your uploaded papers..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages and generating an answer..."):
                result = pipeline.ask(question, top_k=top_k)
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("📑 Sources"):
                    for s in result["sources"]:
                        st.markdown(
                            f"**{s['paper']}** — p.{s['page']} (score: {s['score']})\n\n> {s['excerpt']}"
                        )
        st.session_state.messages.append(
            {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
        )


if __name__ == "__main__":
    main()
