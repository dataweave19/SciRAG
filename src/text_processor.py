"""
text_processor.py
Clean extracted PDF text and split it into overlapping, sentence-aware
chunks suitable for embedding.
"""
import re
from dataclasses import dataclass
from typing import List

from src.pdf_loader import Document


@dataclass
class Chunk:
    chunk_id: str
    paper_name: str
    page_number: int
    text: str


def clean_text(text: str) -> str:
    """Remove common PDF-extraction artifacts."""
    text = re.sub(r"-\n", "", text)        # de-hyphenate words broken across lines
    text = re.sub(r"\n+", " ", text)        # collapse newlines into spaces
    text = re.sub(r"\s{2,}", " ", text)     # collapse repeated whitespace
    text = text.replace("\x0c", " ")        # form-feed characters
    return text.strip()


def _split_sentences(text: str) -> List[str]:
    # Lightweight sentence splitter (avoids adding an NLTK/spaCy dependency).
    return re.split(r"(?<=[.!?])\s+", text)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """
    Pack sentences into ~chunk_size-character chunks, carrying `overlap`
    characters of context from the end of one chunk into the start of the
    next so semantic context isn't lost at chunk boundaries.
    """
    sentences = _split_sentences(text)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sentence in sentences:
        s_len = len(sentence)
        if current_len + s_len > chunk_size and current:
            chunk = " ".join(current).strip()
            chunks.append(chunk)
            overlap_text = chunk[-overlap:] if overlap and overlap < len(chunk) else ""
            current = [overlap_text, sentence] if overlap_text else [sentence]
            current_len = len(overlap_text) + s_len
        else:
            current.append(sentence)
            current_len += s_len

    if current:
        tail = " ".join(current).strip()
        if tail:
            chunks.append(tail)

    return [c.strip() for c in chunks if c.strip()]


def process_document(document: Document, chunk_size: int = 800, overlap: int = 150) -> List[Chunk]:
    """Clean + chunk every page of a Document, preserving page-level provenance."""
    chunks: List[Chunk] = []
    for page in document.pages:
        cleaned = clean_text(page.text)
        if not cleaned:
            continue
        for idx, piece in enumerate(chunk_text(cleaned, chunk_size, overlap)):
            chunk_id = f"{document.paper_name}_p{page.page_number}_c{idx}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    paper_name=document.paper_name,
                    page_number=page.page_number,
                    text=piece,
                )
            )
    return chunks
