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
| Answer generation  | Groq |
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
│   ├── generator.py          # answer generation (groq)
│   └── rag_pipeline.py       # end-to-end orchestration
├── evaluation/
│   └── evaluate_rag.py       # local RAG evaluation metrics
└── notebooks/
    └── rag_experiments.ipynb # experimentation / demo notebook
```

## License

MIT
