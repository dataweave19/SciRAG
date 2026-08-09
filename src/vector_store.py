"""
vector_store.py
FAISS-backed vector store with metadata persistence (so an index can be
built once and reloaded across app restarts).
"""
import os
import pickle
from dataclasses import asdict
from typing import List, Tuple

import faiss
import numpy as np

from src.text_processor import Chunk


class VectorStore:
    def __init__(self, dimension: int):
        self.dimension = dimension
        # Inner product on L2-normalized vectors == cosine similarity.
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: List[Chunk] = []

    def add(self, embeddings: np.ndarray, chunks: List[Chunk]) -> None:
        assert embeddings.shape[0] == len(chunks), "embeddings/chunks length mismatch"
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if self.index.ntotal == 0:
            return []
        query_embedding = query_embedding.reshape(1, -1)
        scores, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def save(self, folder: str) -> None:
        os.makedirs(folder, exist_ok=True)
        faiss.write_index(self.index, os.path.join(folder, "index.faiss"))
        with open(os.path.join(folder, "chunks.pkl"), "wb") as f:
            pickle.dump([asdict(c) for c in self.chunks], f)

    @classmethod
    def load(cls, folder: str, dimension: int) -> "VectorStore":
        store = cls(dimension)
        store.index = faiss.read_index(os.path.join(folder, "index.faiss"))
        with open(os.path.join(folder, "chunks.pkl"), "rb") as f:
            raw_chunks = pickle.load(f)
        store.chunks = [Chunk(**c) for c in raw_chunks]
        return store

    def is_empty(self) -> bool:
        return self.index.ntotal == 0
