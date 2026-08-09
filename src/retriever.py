"""
retriever.py
Retrieves the most relevant chunks for a query via semantic similarity search.
"""
from typing import List, Tuple

from src.embeddings import EmbeddingModel
from src.text_processor import Chunk
from src.vector_store import VectorStore


class Retriever:
    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self, query: str, top_k: int = 5, score_threshold: float = 0.0
    ) -> List[Tuple[Chunk, float]]:
        query_embedding = self.embedding_model.embed_query(query)
        results = self.vector_store.search(query_embedding, top_k=top_k)
        return [(chunk, score) for chunk, score in results if score >= score_threshold]
