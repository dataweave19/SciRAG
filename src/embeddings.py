"""
embeddings.py
Wraps a SentenceTransformers model to embed text chunks and queries.
Fully local and free — no API key required. Model weights download once
from Hugging Face on first run and are cached locally afterward.
"""
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

# all-MiniLM-L6-v2: 384-dim, ~80MB, fast on CPU, strong quality/speed tradeoff.
DEFAULT_MODEL = "all-MiniLM-L6-v2"


class EmbeddingModel:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,  # so inner product == cosine similarity
            convert_to_numpy=True,
        )
        return embeddings.astype("float32")

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]
