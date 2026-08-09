"""
generator.py
Generates grounded answers from retrieved context.

Default backend (free, no API key): a small open-source seq2seq model
(google/flan-t5-base) run locally via Hugging Face `transformers`. Model
weights download once from Hugging Face and are cached locally — after
that, generation needs no internet access and no API key.

Optional paid backends (OpenAI / Gemini) are provided as drop-in
replacements for higher-quality answers. Switch backends with the
LLM_BACKEND environment variable:

    LLM_BACKEND=local    (default) -> google/flan-t5-base, free, local
    LLM_BACKEND=openai            -> requires OPENAI_API_KEY
    LLM_BACKEND=gemini            -> requires GOOGLE_API_KEY
"""
import os
from typing import List, Tuple

from src.text_processor import Chunk

_PROMPT_TEMPLATE = """Answer the question using ONLY the context below. \
If the answer is not contained in the context, say "I could not find this in the provided papers."

Context:
{context}

Question: {question}

Answer:"""


def build_context(chunks: List[Tuple[Chunk, float]], max_chars: int = 3000) -> str:
    """Concatenate retrieved chunks into a single context block, tagged with source."""
    pieces, total = [], 0
    for chunk, _score in chunks:
        snippet = f"[{chunk.paper_name}, p.{chunk.page_number}] {chunk.text}"
        if total + len(snippet) > max_chars:
            break
        pieces.append(snippet)
        total += len(snippet)
    return "\n\n".join(pieces)


class LocalGenerator:
    def __init__(self, model_name: str = "google/flan-t5-base"):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def generate(self, question, retrieved):
        import torch

        context = build_context(retrieved)
        prompt = _PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False
            )

        return self.tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True
        ).strip()

class OpenAIGenerator:
    """Optional paid backend. Requires OPENAI_API_KEY env var and the `openai` package."""

    def __init__(self, model: str = "gpt-4o-mini"):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI()

    def generate(self, question: str, retrieved: List[Tuple[Chunk, float]]) -> str:
        context = build_context(retrieved)
        prompt = _PROMPT_TEMPLATE.format(context=context, question=question)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()


class GeminiGenerator:
    """Optional paid backend. Requires GOOGLE_API_KEY env var and the `google-generativeai` package."""

    def __init__(self, model: str = "gemini-1.5-flash"):
        import google.generativeai as genai

        genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
        self.model = genai.GenerativeModel(model)

    def generate(self, question: str, retrieved: List[Tuple[Chunk, float]]) -> str:
        context = build_context(retrieved)
        prompt = _PROMPT_TEMPLATE.format(context=context, question=question)
        resp = self.model.generate_content(prompt)
        return resp.text.strip()


def get_generator():
    """Factory: picks a backend based on the LLM_BACKEND env var (default: local, free)."""
    backend = os.environ.get("LLM_BACKEND", "local").lower()
    if backend == "local":
        model_name = os.environ.get("LOCAL_LLM_MODEL", "google/flan-t5-base")
        return LocalGenerator(model_name)
    if backend == "openai":
        return OpenAIGenerator(os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    if backend == "gemini":
        return GeminiGenerator(os.environ.get("GEMINI_MODEL", "gemini-1.5-flash"))
    raise ValueError(f"Unknown LLM_BACKEND: {backend!r}. Use 'local', 'openai', or 'gemini'.")
