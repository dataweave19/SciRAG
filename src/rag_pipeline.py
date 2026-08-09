"""
rag_pipeline.py
End-to-end orchestration: ingest PDFs, build the index, and answer questions
with source-grounded, multi-turn conversation support.
"""
from typing import Dict, List

from src.embeddings import EmbeddingModel
from src.generator import get_generator
from src.pdf_loader import Document, load_pdfs
from src.retriever import Retriever
from src.text_processor import Chunk, process_document
from src.vector_store import VectorStore


class RAGPipeline:
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        self.embedding_model = EmbeddingModel(embedding_model_name)
        self.vector_store = VectorStore(self.embedding_model.dimension)
        self.retriever = Retriever(self.embedding_model, self.vector_store)
        self.generator = get_generator()
        self.documents: List[Document] = []
        self.history: List[Dict[str, str]] = []  # [{"question": ..., "answer": ...}]

    def ingest(self, file_paths: List[str], chunk_size: int = 800, overlap: int = 150) -> Dict:
        """Load PDFs, clean + chunk them, embed the chunks, and add them to the index."""
        docs = load_pdfs(file_paths)
        all_chunks: List[Chunk] = []
        for doc in docs:
            all_chunks.extend(process_document(doc, chunk_size, overlap))
        self.documents.extend(docs)

        if all_chunks:
            texts = [c.text for c in all_chunks]
            embeddings = self.embedding_model.embed_texts(texts)
            self.vector_store.add(embeddings, all_chunks)

        return {
            "papers_added": len(docs),
            "chunks_added": len(all_chunks),
            "total_chunks": len(self.vector_store.chunks),
        }

    def _contextualize(self, question: str) -> str:
        """Fold the previous turn into the retrieval query so follow-up
        questions ('what about X instead?') still retrieve relevant chunks."""
        if not self.history:
            return question
        last_turn = self.history[-1]
        return f"Previous question: {last_turn['question']}\nFollow-up question: {question}"

    def ask(self, question: str, top_k: int = 5) -> Dict:
        if self.vector_store.is_empty():
            return {
                "answer": "No documents have been indexed yet. Please upload papers first.",
                "sources": [],
            }

        search_query = self._contextualize(question)
        retrieved = self.retriever.retrieve(search_query, top_k=top_k)
        answer = self.generator.generate(question, retrieved)

        self.history.append({"question": question, "answer": answer})

        sources = [
            {
                "paper": chunk.paper_name,
                "page": chunk.page_number,
                "score": round(score, 3),
                "excerpt": chunk.text[:300] + ("..." if len(chunk.text) > 300 else ""),
            }
            for chunk, score in retrieved
        ]
        return {"answer": answer, "sources": sources}

    def reset_history(self) -> None:
        self.history = []
