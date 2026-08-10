```python
"""
rag_pipeline.py

End-to-end orchestration for SciRAG:

PDFs
  ↓
Text extraction
  ↓
Chunking
  ↓
Embeddings
  ↓
FAISS vector store
  ↓
Retrieval
  ↓
Selected LLM
  ↓
Grounded answer + sources
"""

from typing import Dict, List, Optional

from src.embeddings import EmbeddingModel
from src.pdf_loader import Document, load_pdfs
from src.retriever import Retriever
from src.text_processor import Chunk, process_document
from src.vector_store import VectorStore


class RAGPipeline:

    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        generator=None,
    ):
        """
        Initialize the RAG pipeline.

        The generator is optional because the Streamlit frontend
        can select and initialize the LLM dynamically.

        Parameters
        ----------
        embedding_model_name:
            SentenceTransformer embedding model.

        generator:
            Optional LLM generator instance.
        """

        # -----------------------------------------------------
        # EMBEDDING MODEL
        # -----------------------------------------------------

        self.embedding_model = EmbeddingModel(
            embedding_model_name
        )

        # -----------------------------------------------------
        # VECTOR STORE
        # -----------------------------------------------------

        self.vector_store = VectorStore(
            self.embedding_model.dimension
        )

        # -----------------------------------------------------
        # RETRIEVER
        # -----------------------------------------------------

        self.retriever = Retriever(
            self.embedding_model,
            self.vector_store
        )

        # -----------------------------------------------------
        # GENERATOR
        # -----------------------------------------------------

        # Do NOT automatically load an LLM here.
        #
        # The Streamlit frontend will set:
        #
        # pipeline.generator = selected_generator
        #
        self.generator = generator

        # -----------------------------------------------------
        # DOCUMENTS + CONVERSATION HISTORY
        # -----------------------------------------------------

        self.documents: List[Document] = []

        self.history: List[
            Dict[str, str]
        ] = []

    # =========================================================
    # DOCUMENT INGESTION
    # =========================================================

    def ingest(
        self,
        file_paths: List[str],
        chunk_size: int = 800,
        overlap: int = 150,
    ) -> Dict:
        """
        Load PDFs, clean and chunk their text,
        generate embeddings, and add them to the
        vector store.
        """

        docs = load_pdfs(file_paths)

        all_chunks: List[Chunk] = []

        for doc in docs:

            chunks = process_document(
                doc,
                chunk_size,
                overlap
            )

            all_chunks.extend(chunks)

        self.documents.extend(docs)

        # -----------------------------------------------------
        # CREATE EMBEDDINGS
        # -----------------------------------------------------

        if all_chunks:

            texts = [
                chunk.text
                for chunk in all_chunks
            ]

            embeddings = (
                self.embedding_model.embed_texts(
                    texts
                )
            )

            self.vector_store.add(
                embeddings,
                all_chunks
            )

        return {
            "papers_added": len(docs),
            "chunks_added": len(all_chunks),
            "total_chunks": len(
                self.vector_store.chunks
            ),
        }

    # =========================================================
    # CONTEXTUAL QUERY
    # =========================================================

    def _contextualize(
        self,
        question: str
    ) -> str:
        """
        Include the previous question when handling
        follow-up questions.

        Example:

        User:
        What is quantum entanglement?

        User:
        What are its applications?

        Retrieval query becomes:

        Previous question: What is quantum entanglement?
        Follow-up question: What are its applications?
        """

        if not self.history:
            return question

        last_turn = self.history[-1]

        return (
            f"Previous question: "
            f"{last_turn['question']}\n\n"
            f"Follow-up question: "
            f"{question}"
        )

    # =========================================================
    # ASK QUESTION
    # =========================================================

    def ask(
        self,
        question: str,
        top_k: int = 5
    ) -> Dict:
        """
        Retrieve relevant passages and generate
        a grounded answer.
        """

        # -----------------------------------------------------
        # CHECK DOCUMENTS
        # -----------------------------------------------------

        if self.vector_store.is_empty():

            return {
                "answer": (
                    "No documents have been indexed yet. "
                    "Please upload papers first."
                ),
                "sources": [],
            }

        # -----------------------------------------------------
        # CHECK LLM
        # -----------------------------------------------------

        if self.generator is None:

            return {
                "answer": (
                    "No language model has been initialized. "
                    "Please select an LLM from the sidebar "
                    "and click 'Initialize LLM'."
                ),
                "sources": [],
            }

        # -----------------------------------------------------
        # CONTEXTUAL RETRIEVAL
        # -----------------------------------------------------

        search_query = self._contextualize(
            question
        )

        retrieved = self.retriever.retrieve(
            search_query,
            top_k=top_k
        )

        # -----------------------------------------------------
        # GENERATE ANSWER
        # -----------------------------------------------------

        answer = self.generator.generate(
            question,
            retrieved
        )

        # -----------------------------------------------------
        # SAVE CONVERSATION
        # -----------------------------------------------------

        self.history.append(
            {
                "question": question,
                "answer": answer,
            }
        )

        # -----------------------------------------------------
        # BUILD SOURCES
        # -----------------------------------------------------

        sources = []

        for chunk, score in retrieved:

            excerpt = chunk.text[:300]

            if len(chunk.text) > 300:
                excerpt += "..."

            sources.append(
                {
                    "paper": chunk.paper_name,
                    "page": chunk.page_number,
                    "score": round(
                        float(score),
                        3
                    ),
                    "excerpt": excerpt,
                }
            )

        return {
            "answer": answer,
            "sources": sources,
        }

    # =========================================================
    # SET GENERATOR
    # =========================================================

    def set_generator(
        self,
        generator
    ) -> None:
        """
        Replace the active LLM generator.

        This allows the frontend to switch between:

        - Local Qwen
        - OpenAI
        - Gemini
        - Future models
        """

        self.generator = generator

    # =========================================================
    # RESET CONVERSATION
    # =========================================================

    def reset_history(self) -> None:
        """Clear multi-turn conversation history."""

        self.history = []
```
