"""
generator.py
Generates grounded answers from retrieved context.

Supported backends:
- local  -> Hugging Face model, free/local
- openai -> OpenAI API
- gemini -> Google Gemini API

API keys can be supplied directly by the frontend
or through environment variables.
"""

import os
import random
import time
from typing import List, Tuple

from src.text_processor import Chunk


_PROMPT_TEMPLATE = """You are SciRAG, a scientific literature research assistant.

Answer the question using ONLY the context provided below.

Rules:
1. Do not invent information.
2. If the answer is not supported by the context, say:
   "I could not find sufficient information in the provided papers."
3. Give a clear and scientifically accurate answer.
4. Use the source information included with the context.

Context:
{context}

Question:
{question}

Answer:
"""


def build_context(
    chunks: List[Tuple[Chunk, float]],
    max_chars: int = 5000
) -> str:
    """Concatenate retrieved chunks into a source-tagged context."""

    pieces = []
    total = 0

    for chunk, score in chunks:

        snippet = (
            f"[Source: {chunk.paper_name}, "
            f"Page: {chunk.page_number}]\n"
            f"{chunk.text}"
        )

        if total + len(snippet) > max_chars:
            break

        pieces.append(snippet)
        total += len(snippet)

    return "\n\n".join(pieces)


class LocalGenerator:
    """
    Local Hugging Face generator.

    Default model:
    Qwen/Qwen2.5-1.5B-Instruct
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    ):

        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer
        )

        self.model_name = model_name

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=(
                torch.float16
                if self.device == "cuda"
                else torch.float32
            )
        )

        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        question: str,
        retrieved: List[Tuple[Chunk, float]]
    ) -> str:

        import torch

        context = build_context(retrieved)

        prompt = _PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a scientific literature "
                    "research assistant. "
                    "Only use the supplied context."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=4096
        ).to(self.device)

        with torch.no_grad():

            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False
            )

        generated_ids = output_ids[
            0
        ][inputs["input_ids"].shape[1]:]

        answer = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )

        return answer.strip()


class OpenAIGenerator:
    """
    OpenAI API generator.

    Note: OpenAI's API does not offer an ongoing free tier — you
    need a funded/billing-enabled account and an API key from
    https://platform.openai.com/api-keys. "gpt-4o-mini" is the
    cheapest general-purpose model and costs fractions of a cent
    per query, which is the closest practical equivalent to "free"
    for light usage.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str = None
    ):

        from openai import OpenAI

        self.model = model

        api_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
        )

        if not api_key:
            raise ValueError(
                "OpenAI API key is required."
            )

        self.client = OpenAI(
            api_key=api_key
        )

    def generate(
        self,
        question: str,
        retrieved: List[Tuple[Chunk, float]]
    ) -> str:

        context = build_context(retrieved)

        prompt = _PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content.strip()


class GeminiGenerator:
    """
    Google Gemini API generator.

    Uses the current unified `google-genai` SDK (the old
    `google.generativeai` package is deprecated). Works with a
    free-tier Google AI Studio API key — get one at
    https://aistudio.google.com/apikey. Models such as
    "gemini-2.0-flash" and "gemini-2.5-flash-lite" have a free
    quota (limited requests per minute/day; no billing required).
    """

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        api_key: str = None
    ):

        from google import genai

        self.model_name = model

        api_key = (
            api_key
            or os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
        )

        if not api_key:
            raise ValueError(
                "Google Gemini API key is required. "
                "Get a free key at https://aistudio.google.com/apikey"
            )

        # api_key mode (no Google Cloud project needed) — this is
        # what free-tier AI Studio keys use.
        self.client = genai.Client(
            api_key=api_key
        )

    def generate(
        self,
        question: str,
        retrieved: List[Tuple[Chunk, float]]
    ) -> str:

        from google.genai import errors as genai_errors

        context = build_context(retrieved)

        prompt = _PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )

        # Free-tier Gemini keys regularly hit two transient,
        # non-fatal errors under load:
        #   - 503 UNAVAILABLE "The model is overloaded" (ServerError)
        #   - 429 RESOURCE_EXHAUSTED "quota exceeded" (ClientError)
        # Both are usually temporary capacity/rate-limit issues on
        # Google's side, not a broken key. Retry a few times with
        # exponential backoff + jitter before giving up.
        max_retries = 4
        base_wait = 2  # seconds

        last_error = None

        for attempt in range(max_retries):

            try:

                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt
                )

                return response.text.strip()

            except genai_errors.ServerError as e:

                # 503 "model overloaded" — worth retrying.
                last_error = e

            except genai_errors.ClientError as e:

                # 429 "quota exceeded" — retrying rarely helps
                # within the same request; surface immediately with
                # a clear message instead of burning retries.
                raise RuntimeError(
                    "Gemini free-tier quota was exceeded for this "
                    "request. Wait a bit before trying again, or "
                    "switch to a different model/backend.\n\n"
                    f"Original error: {e}"
                ) from e

            if attempt < max_retries - 1:

                wait_seconds = (
                    (base_wait ** attempt)
                    + random.uniform(0, 1)
                )

                time.sleep(wait_seconds)

        raise RuntimeError(
            "Gemini's servers reported the model is overloaded and "
            "did not recover after several retries. This is a "
            "temporary issue on Google's side — please try again "
            "in a minute, or switch to gemini-2.5-flash-lite / a "
            "different backend.\n\n"
            f"Original error: {last_error}"
        ) from last_error


class GroqGenerator:
    """
    Groq API generator.

    Groq's free tier is the practical fix for both problems you're
    hitting: it needs no local model download (so it works fine on
    Streamlit Community Cloud's ~1GB RAM, unlike LocalGenerator's
    Qwen models, which need several GB just to load), and its free
    quota (thousands of requests/day, no billing, no credit card)
    is far more generous than OpenAI's (no free tier at all) or
    Gemini's (1,500 req/day, prone to 503 overload errors).

    Get a free key at https://console.groq.com/keys — Groq's API is
    OpenAI-compatible, so this reuses the `openai` package already
    in requirements.txt, just pointed at Groq's endpoint.
    """

    def __init__(
        self,
        model: str = "llama-3.1-8b-instant",
        api_key: str = None
    ):

        from openai import OpenAI

        self.model = model

        api_key = (
            api_key
            or os.environ.get("GROQ_API_KEY")
        )

        if not api_key:
            raise ValueError(
                "Groq API key is required. Get a free key at "
                "https://console.groq.com/keys"
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

    def generate(
        self,
        question: str,
        retrieved: List[Tuple[Chunk, float]]
    ) -> str:

        context = build_context(retrieved)

        prompt = _PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content.strip()


def get_generator(
    backend: str = None,
    model_name: str = None,
    api_key: str = None
):
    """
    Factory for selecting the LLM backend.

    Parameters
    ----------
    backend:
        "local", "openai", "gemini", or "groq"

    model_name:
        Specific model name.

    api_key:
        API key supplied by the frontend.
    """

    backend = (
        backend
        or os.environ.get(
            "LLM_BACKEND",
            "local"
        )
    ).lower()

    # -------------------------
    # LOCAL
    # -------------------------

    if backend == "local":

        model_name = (
            model_name
            or os.environ.get(
                "LOCAL_LLM_MODEL",
                "Qwen/Qwen2.5-1.5B-Instruct"
            )
        )

        return LocalGenerator(
            model_name
        )

    # -------------------------
    # OPENAI
    # -------------------------

    if backend == "openai":

        model_name = (
            model_name
            or os.environ.get(
                "OPENAI_MODEL",
                "gpt-4o-mini"
            )
        )

        return OpenAIGenerator(
            model=model_name,
            api_key=api_key
        )

    # -------------------------
    # GEMINI
    # -------------------------

    if backend == "gemini":

        model_name = (
            model_name
            or os.environ.get(
                "GEMINI_MODEL",
                "gemini-2.0-flash"
            )
        )

        return GeminiGenerator(
            model=model_name,
            api_key=api_key
        )

    # -------------------------
    # GROQ
    # -------------------------

    if backend == "groq":

        model_name = (
            model_name
            or os.environ.get(
                "GROQ_MODEL",
                "llama-3.1-8b-instant"
            )
        )

        return GroqGenerator(
            model=model_name,
            api_key=api_key
        )

    raise ValueError(
        f"Unknown LLM backend: {backend!r}. "
        "Use 'local', 'openai', 'gemini', or 'groq'."
    )