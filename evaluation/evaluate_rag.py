"""
evaluate_rag.py
Lightweight, fully local RAG evaluation (no external API calls, so it runs
anywhere free-tier). Computes four metrics per test case:

  1. Retrieval relevance  - avg cosine similarity between query and retrieved chunks
  2. Context relevance    - fraction of retrieved chunks above a relevance threshold
  3. Answer faithfulness  - token-overlap grounding between the answer and retrieved context
  4. Response quality     - similarity between the generated answer and a reference answer
                             (only computed if a reference answer is supplied)

These are fast, embedding-based proxies for the metrics popularized by
frameworks like RAGAS. Swap in `ragas` + an LLM judge later for more
rigorous, LLM-graded scoring once you're using a paid backend.

Run with:
    python -m evaluation.evaluate_rag
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from src.embeddings import EmbeddingModel


@dataclass
class EvalCase:
    question: str
    answer: str
    retrieved_texts: List[str]
    reference_answer: Optional[str] = None


@dataclass
class EvalResult:
    question: str
    retrieval_relevance: float
    context_relevance: float
    answer_faithfulness: float
    response_quality: Optional[float]


def _tokenize(text: str) -> set:
    return set(re.findall(r"[a-zA-Z0-9]+", text.lower()))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


class RAGEvaluator:
    def __init__(self, embedding_model: Optional[EmbeddingModel] = None, relevance_threshold: float = 0.35):
        self.embedding_model = embedding_model or EmbeddingModel()
        self.relevance_threshold = relevance_threshold

    def evaluate_case(self, case: EvalCase) -> EvalResult:
        query_emb = self.embedding_model.embed_query(case.question)

        sims: List[float] = []
        if case.retrieved_texts:
            chunk_embs = self.embedding_model.embed_texts(case.retrieved_texts)
            sims = [_cosine(query_emb, ce) for ce in chunk_embs]

        retrieval_relevance = float(np.mean(sims)) if sims else 0.0
        context_relevance = (
            float(np.mean([s >= self.relevance_threshold for s in sims])) if sims else 0.0
        )

        context_tokens: set = set()
        for t in case.retrieved_texts:
            context_tokens |= _tokenize(t)
        answer_tokens = _tokenize(case.answer)
        answer_faithfulness = (
            len(answer_tokens & context_tokens) / len(answer_tokens) if answer_tokens else 0.0
        )

        response_quality = None
        if case.reference_answer:
            ref_emb = self.embedding_model.embed_query(case.reference_answer)
            ans_emb = self.embedding_model.embed_query(case.answer)
            response_quality = _cosine(ref_emb, ans_emb)

        return EvalResult(
            question=case.question,
            retrieval_relevance=round(retrieval_relevance, 3),
            context_relevance=round(context_relevance, 3),
            answer_faithfulness=round(answer_faithfulness, 3),
            response_quality=round(response_quality, 3) if response_quality is not None else None,
        )

    def evaluate_batch(self, cases: List[EvalCase]) -> List[EvalResult]:
        return [self.evaluate_case(c) for c in cases]

    @staticmethod
    def summarize(results: List[EvalResult]) -> Dict[str, Optional[float]]:
        def avg(vals):
            vals = [v for v in vals if v is not None]
            return round(float(np.mean(vals)), 3) if vals else None

        return {
            "avg_retrieval_relevance": avg([r.retrieval_relevance for r in results]),
            "avg_context_relevance": avg([r.context_relevance for r in results]),
            "avg_answer_faithfulness": avg([r.answer_faithfulness for r in results]),
            "avg_response_quality": avg([r.response_quality for r in results]),
        }


if __name__ == "__main__":
    evaluator = RAGEvaluator()
    cases = [
        EvalCase(
            question="What method did the authors use for evaluation?",
            answer="The authors used cross-validation and reported F1 scores.",
            retrieved_texts=[
                "We evaluate our method using 5-fold cross-validation and report F1 score.",
                "The dataset was split into train and test sets.",
            ],
            reference_answer="They used 5-fold cross-validation and F1 score.",
        )
    ]
    results = evaluator.evaluate_batch(cases)
    for r in results:
        print(r)
    print("Summary:", RAGEvaluator.summarize(results))
