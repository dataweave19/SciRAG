"""
pdf_loader.py
Extract text (with page numbers) from PDF files using PyMuPDF (fitz).
"""
import os
from dataclasses import dataclass, field
from typing import List

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24 renamed the import; fall back to legacy name
except ImportError:
    import fitz


@dataclass
class PageContent:
    paper_name: str
    page_number: int
    text: str


@dataclass
class Document:
    paper_name: str
    file_path: str
    pages: List[PageContent] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n".join(p.text for p in self.pages)

    @property
    def num_pages(self) -> int:
        return len(self.pages)


def load_pdf(file_path: str) -> Document:
    """Load a single PDF and extract text per page."""
    paper_name = os.path.splitext(os.path.basename(file_path))[0]
    doc = fitz.open(file_path)
    pages: List[PageContent] = []
    for i, page in enumerate(doc):
        text = page.get_text("text")
        if text and text.strip():
            pages.append(PageContent(paper_name=paper_name, page_number=i + 1, text=text))
    doc.close()
    return Document(paper_name=paper_name, file_path=file_path, pages=pages)


def load_pdfs(file_paths: List[str]) -> List[Document]:
    """Load multiple PDFs, skipping any that fail to parse (logged, not raised)."""
    documents = []
    for fp in file_paths:
        try:
            documents.append(load_pdf(fp))
        except Exception as exc:  # noqa: BLE001
            print(f"[pdf_loader] Failed to load {fp}: {exc}")
    return documents
