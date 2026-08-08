# 📄 SciRAG — Scientific Literature Research Assistant

Ask questions. Retrieve evidence. Explore scientific literature.

SciRAG is a Retrieval-Augmented Generation (RAG) application that lets you
upload scientific papers (PDF), search across them by *meaning* rather than
keywords, and ask questions that are answered using the actual passages
retrieved from your papers — with citations back to the source paper and
page number.

The default build runs entirely on **free, open-source components** — no
API key required, no cost to deploy. An optional OpenAI/Gemini backend can
be enabled later with one environment variable for higher-quality answers.

## Architecture

```text
Scientific Papers (PDF)
          ↓
    PDF Text Extraction        (PyMuPDF)
          ↓
      Text Cleaning
          ↓
   Semantic Chunking           (sentence-aware, overlapping windows)
          ↓
   Embedding Generation        (SentenceTransformers, all-MiniLM-L6-v2)
          ↓
      Vector Store             (FAISS)
          ↓
    Similarity Search
          ↓
   Relevant Passages
          ↓
        LLM                    (local flan-t5, or optional OpenAI/Gemini)
          ↓
 Answer + Source References
```

## Features

**📄 Document Management** — upload multiple PDFs, extract and index text automatically.

**🔎 Semantic Search** — retrieve passages by meaning, with a configurable top-k.

**💬 Research Q&A** — multi-turn conversation, answers grounded in retrieved content.

**📑 Citations** — every answer links back to source paper, page number, and the retrieved excerpt.

**📊 RAG Evaluation** — retrieval relevance, context relevance, answer faithfulness, and response quality, computed locally with no external API calls.

## Tech stack

| Layer            | Library                     |
|-------------------|------------------------------|
| PDF extraction     | PyMuPDF                     |
| Chunking           | custom sentence-aware splitter |
| Embeddings         | SentenceTransformers (`all-MiniLM-L6-v2`) |
| Vector search       | FAISS                        |
| Answer generation  | 🤗 transformers (`google/flan-t5-base`), optional OpenAI / Gemini |
| Web interface       | Streamlit                    |

## Repository structure

```text
SciRAG/
├── app.py                    # Streamlit app
├── requirements.txt
├── README.md
├── .gitignore
├── data/sample_papers/       # drop sample PDFs here for local testing
├── src/
│   ├── pdf_loader.py         # PDF → text (per page)
│   ├── text_processor.py     # cleaning + chunking
│   ├── embeddings.py         # SentenceTransformers wrapper
│   ├── vector_store.py       # FAISS index + persistence
│   ├── retriever.py          # top-k semantic search
│   ├── generator.py          # answer generation (local / OpenAI / Gemini)
│   └── rag_pipeline.py       # end-to-end orchestration
├── evaluation/
│   └── evaluate_rag.py       # local RAG evaluation metrics
└── notebooks/
    └── rag_experiments.ipynb # experimentation / demo notebook
```

## Setup

```bash
git clone https://github.com/<you>/SciRAG.git
cd SciRAG
python -m venv venv && source venv/bin/activate    # optional but recommended
pip install -r requirements.txt
streamlit run app.py
```

On first run, the embedding model (~80MB) and the generation model
(~250MB, `google/flan-t5-base`) download automatically from Hugging Face
and are cached locally — after that, everything runs offline with no API
key and no per-query cost.

## Usage

1. Upload one or more research paper PDFs in the sidebar.
2. Click **Process Documents** to extract, chunk, and embed them.
3. Ask a question in the chat box — SciRAG retrieves the most relevant
   passages and generates an answer grounded in them.
4. Expand **Sources** under any answer to see exactly which paper, page,
   and passage the answer was drawn from.

## Switching to a paid LLM backend (optional)

The local backend (`google/flan-t5-base`) is free but modest in reasoning
quality. To upgrade to a stronger model:

```bash
# OpenAI
export LLM_BACKEND=openai
export OPENAI_API_KEY=sk-...
pip install openai

# or Gemini
export LLM_BACKEND=gemini
export GOOGLE_API_KEY=...
pip install google-generativeai
```

No other code changes are needed — `src/generator.py` picks the backend
based on the `LLM_BACKEND` environment variable at startup.

## Evaluation

Run the local evaluation suite (no API key needed):

```bash
python -m evaluation.evaluate_rag
```

This scores each (question, answer, retrieved-context) triple on:

- **Retrieval relevance** — how semantically close retrieved chunks are to the query
- **Context relevance** — fraction of retrieved chunks above a relevance threshold
- **Answer faithfulness** — how grounded the answer is in the retrieved context (token overlap)
- **Response quality** — similarity to a reference answer, if one is supplied

For LLM-graded evaluation (more rigorous, requires an API key), swap in
[`ragas`](https://github.com/explodinggradients/ragas) using the same
`EvalCase` structure.

## Roadmap

- [ ] Swap the naive sentence-overlap chunker for LangChain's `RecursiveCharacterTextSplitter` / semantic chunkers
- [ ] Add hybrid search (BM25 + dense retrieval)
- [ ] Persist the FAISS index across sessions (`VectorStore.save` / `.load` are already implemented)
- [ ] Add re-ranking with a cross-encoder for higher retrieval precision
- [ ] Optional Gemini/OpenAI backend polish (streaming responses)

## License

MIT
