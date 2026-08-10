"""
app.py
Streamlit front-end for SciRAG — Scientific Literature Research Assistant.

Run with:
    streamlit run app.py
"""

import os
import sys
import tempfile
import uuid

# Some deployment containers (Streamlit Cloud included) start with a
# non-UTF-8 default locale, which makes Python's stdout/stderr default
# to ASCII. Any incidental print()/logging of PDF-extracted text (which
# commonly contains em dashes, curly quotes, etc.) then raises
# UnicodeEncodeError: 'ascii' codec can't encode character '\u2014'...
# Force UTF-8 explicitly so that class of crash can't happen.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass  # Python < 3.7 fallback not needed; Streamlit requires 3.9+

import streamlit as st

from src.rag_pipeline import RAGPipeline
from src.generator import get_generator


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="SciRAG — Scientific Literature Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "generator" not in st.session_state:
    st.session_state.generator = None

if "backend" not in st.session_state:
    st.session_state.backend = None

if "model_name" not in st.session_state:
    st.session_state.model_name = None

# NOTE: the RAG pipeline itself now lives in session_state (see below),
# NOT behind st.cache_resource. Only the expensive, stateless embedding
# model is cached and shared across sessions.


# ---------------------------------------------------------
# LOAD EMBEDDING MODEL / PIPELINE FACTORY
# ---------------------------------------------------------

@st.cache_resource(
    show_spinner="Loading embedding model..."
)
def get_shared_embedder():
    """
    Only the underlying embedding model (or any other stateless,
    expensive-to-load resource) should be cached globally. Building
    the *pipeline* itself must happen per-session below, otherwise
    every user in the app shares the same document index, chat
    history, and LLM/API key.
    """
    # RAGPipeline() is assumed to internally load its embedding
    # model. If RAGPipeline separates embedding-model construction
    # from per-session state, swap this to return just that model
    # and pass it into RAGPipeline(embedder=...) below.
    return RAGPipeline()


if "pipeline" not in st.session_state:
    # Each session gets its own pipeline instance so uploaded papers,
    # chat history, and the selected LLM backend never leak between
    # users. If RAGPipeline() is heavy to construct beyond the
    # embedding model, refactor it to accept a shared embedder here.
    st.session_state.pipeline = get_shared_embedder()

pipeline = st.session_state.pipeline


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.title("🔬 SciRAG")

st.caption(
    "Scientific Literature Research Assistant — "
    "Ask questions, retrieve evidence, and explore your papers."
)


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.header("🤖 LLM Settings")

    backend_label = st.selectbox(
        "Choose AI Backend",
        [
            "Groq (free & fast — recommended)",
            "Local Qwen",
            "OpenAI",
            "Google Gemini",
        ],
        index=0,
    )

    # -----------------------------------------------------
    # GROQ
    # -----------------------------------------------------

    if backend_label.startswith("Groq"):

        model_name = st.selectbox(
            "Groq Model",
            [
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile",
                "openai/gpt-oss-20b",
            ],
        )

        api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="Enter your Groq API key",
            help=(
                "Free, no credit card — get one at "
                "https://console.groq.com/keys. Your key is used "
                "only for the current application session."
            ),
        )

        st.info(
            "No local download and a generous free quota "
            "(thousands of requests/day) — this is the most "
            "reliable option on Streamlit Community Cloud."
        )

        backend = "groq"

    # -----------------------------------------------------
    # LOCAL QWEN
    # -----------------------------------------------------

    elif backend_label == "Local Qwen":

        model_name = st.selectbox(
            "Local Model",
            [
                "Qwen/Qwen2.5-1.5B-Instruct",
                "Qwen/Qwen2.5-3B-Instruct",
            ],
        )

        api_key = None

        st.warning(
            "Loads the full model into RAM/CPU on every session. "
            "Streamlit Community Cloud's free tier (~1GB RAM) is "
            "usually too small for this — it will often fail to "
            "load or crash the app. Prefer Groq above if you're "
            "deploying there."
        )

        backend = "local"

    # -----------------------------------------------------
    # OPENAI
    # -----------------------------------------------------

    elif backend_label == "OpenAI":

        model_name = st.selectbox(
            "OpenAI Model",
            [
                "gpt-4o-mini",
                "gpt-4o",
            ],
        )

        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="Enter your OpenAI API key",
            help="Your key is used only for the current application session.",
        )

        backend = "openai"

    # -----------------------------------------------------
    # GEMINI
    # -----------------------------------------------------

    else:

        model_name = st.selectbox(
            "Gemini Model",
            [
                "gemini-2.0-flash",
                "gemini-2.5-flash",
            ],
        )

        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Enter your Gemini API key",
            help="Your key is used only for the current application session.",
        )

        backend = "gemini"

    # -----------------------------------------------------
    # INITIALIZE LLM
    # -----------------------------------------------------

    if st.button(
        "🚀 Initialize LLM",
        use_container_width=True,
    ):

        if backend in ["openai", "gemini", "groq"] and not api_key:

            st.error(
                "Please enter your API key first."
            )

        else:

            with st.spinner(
                f"Loading {model_name}..."
            ):

                try:

                    generator = get_generator(
                        backend=backend,
                        model_name=model_name,
                        api_key=api_key,
                    )

                    st.session_state.generator = generator
                    st.session_state.backend = backend
                    st.session_state.model_name = model_name

                    pipeline.set_generator(
                        st.session_state.generator
                    )

                    st.success(
                        f"{model_name} is ready."
                    )

                except Exception as e:

                    st.error(
                        f"Could not initialize model:\n\n{e}"
                    )

    # -----------------------------------------------------
    # CURRENT MODEL STATUS
    # -----------------------------------------------------

    st.divider()

    st.subheader("📡 Current LLM")

    if st.session_state.generator is not None:

        st.success("LLM initialized")

        st.caption(
            f"Backend: **{st.session_state.backend}**"
        )

        st.caption(
            f"Model: **{st.session_state.model_name}**"
        )

    else:

        st.warning(
            "No LLM initialized."
        )

        st.caption(
            "Select a backend and click "
            "**Initialize LLM**."
        )

    # -----------------------------------------------------
    # DOCUMENT MANAGEMENT
    # -----------------------------------------------------

    st.divider()

    st.header("📚 Document Management")

    uploaded_files = st.file_uploader(
        "Upload research papers",
        type=["pdf"],
        accept_multiple_files=True,
    )

    top_k = st.slider(
        "Top-K retrieved passages",
        min_value=1,
        max_value=10,
        value=5,
    )

    chunk_size = st.slider(
        "Chunk size (characters)",
        min_value=300,
        max_value=1500,
        value=800,
        step=100,
    )

    # Cap the overlap slider's usable range to the current chunk
    # size so users can't select an overlap >= chunk_size, which
    # can break or infinite-loop naive chunking logic.
    max_overlap = min(400, chunk_size - 100)

    overlap = st.slider(
        "Chunk overlap (characters)",
        min_value=0,
        max_value=max_overlap,
        value=min(150, max_overlap),
        step=50,
    )

    # -----------------------------------------------------
    # PROCESS DOCUMENTS
    # -----------------------------------------------------

    if st.button(
        "📥 Process Documents",
        use_container_width=True,
    ):

        if not uploaded_files:

            st.warning(
                "Please upload at least one PDF."
            )

        else:

            with st.spinner(
                "Extracting text, chunking, "
                "and creating embeddings..."
            ):

                tmp_paths = []

                # Use a per-run temp subdirectory with unique
                # filenames so concurrent users / repeated uploads
                # with the same filename never collide or overwrite
                # each other, and clean up afterward.
                tmp_dir = tempfile.mkdtemp(prefix="scirag_")

                try:

                    for uploaded_file in uploaded_files:

                        unique_name = (
                            f"{uuid.uuid4().hex}_{uploaded_file.name}"
                        )

                        tmp_path = os.path.join(
                            tmp_dir,
                            unique_name,
                        )

                        with open(
                            tmp_path,
                            "wb",
                        ) as out_file:

                            out_file.write(
                                uploaded_file.getbuffer()
                            )

                        tmp_paths.append(
                            tmp_path
                        )

                    stats = pipeline.ingest(
                        tmp_paths,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )

                    st.success(
                        f"Indexed "
                        f"{stats['papers_added']} paper(s), "
                        f"{stats['chunks_added']} chunk(s)."
                    )

                    st.info(
                        f"Total chunks in index: "
                        f"{stats['total_chunks']}"
                    )

                except Exception as e:

                    st.error(
                        f"Document processing failed:\n\n{e}"
                    )

                finally:

                    for tmp_path in tmp_paths:
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass

                    try:
                        os.rmdir(tmp_dir)
                    except OSError:
                        pass

    # -----------------------------------------------------
    # INDEXED PAPERS
    # -----------------------------------------------------

    st.divider()

    st.subheader("📑 Indexed Papers")

    indexed_papers = sorted(
        {
            c.paper_name
            for c in pipeline.vector_store.chunks
        }
    )

    if indexed_papers:

        for paper in indexed_papers:

            st.markdown(
                f"📄 {paper}"
            )

    else:

        st.caption(
            "No papers indexed yet."
        )

    # -----------------------------------------------------
    # CONVERSATION CONTROLS
    # -----------------------------------------------------

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True,
    ):

        pipeline.reset_history()

        st.session_state.messages = []

        st.rerun()


# ---------------------------------------------------------
# MAIN CHAT AREA
# ---------------------------------------------------------

if not st.session_state.messages:

    st.markdown(
        """
        ### 👋 Welcome to SciRAG

        Upload scientific papers from the sidebar and ask
        questions about their content.

        **Workflow**

        `PDF → Text Extraction → Chunking → Embeddings → FAISS → LLM → Answer + Sources`
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            """
            ### 📚 Research Papers

            Upload one or more PDF papers and build
            a searchable scientific knowledge base.
            """
        )

    with col2:

        st.markdown(
            """
            ### 🔎 Evidence Retrieval

            SciRAG retrieves the most relevant passages
            from your uploaded literature.
            """
        )

    with col3:

        st.markdown(
            """
            ### 🤖 Grounded Answers

            The selected LLM generates answers using
            the retrieved scientific evidence.
            """
        )


# ---------------------------------------------------------
# DISPLAY CHAT HISTORY
# ---------------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            with st.expander(
                "📑 View Sources"
            ):

                for source in message["sources"]:

                    st.markdown(
                        f"""
                        **{source['paper']}**
                        — Page {source['page']}

                        **Retrieval score:** {source['score']}

                        > {source['excerpt']}
                        """
                    )


# ---------------------------------------------------------
# CHAT INPUT
# ---------------------------------------------------------

question = st.chat_input(
    "Ask a question about your uploaded papers..."
)


if question:

    # -----------------------------------------------------
    # CHECK LLM
    # -----------------------------------------------------

    if st.session_state.generator is None:

        st.warning(
            "Please select an LLM and click "
            "**Initialize LLM** in the sidebar first."
        )

        st.stop()

    # -----------------------------------------------------
    # USER MESSAGE
    # -----------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):

        st.markdown(
            question
        )

    # -----------------------------------------------------
    # ASSISTANT RESPONSE
    # -----------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Retrieving scientific evidence "
            "and generating answer..."
        ):

            try:

                # Make sure the pipeline is using
                # the selected generator.
                pipeline.generator = (
                    st.session_state.generator
                )

                result = pipeline.ask(
                    question,
                    top_k=top_k,
                )

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(
                    answer
                )

                # -------------------------------------------------
                # SOURCES
                # -------------------------------------------------

                if sources:

                    with st.expander(
                        "📑 Sources & Evidence"
                    ):

                        for source in sources:

                            st.markdown(
                                f"""
                                **{source['paper']}**
                                — Page {source['page']}

                                **Similarity score:** {source['score']}

                                > {source['excerpt']}
                                """
                            )

                else:

                    st.caption(
                        "No source passages were returned."
                    )

            except Exception as e:

                answer = (
                    "I encountered an error while "
                    "generating the answer."
                )

                sources = []

                st.error(
                    f"{answer}\n\n{e}"
                )

    # -----------------------------------------------------
    # SAVE ASSISTANT MESSAGE
    # -----------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "SciRAG • Scientific Literature Research Assistant "
    "• Local and API-based LLM support"
)