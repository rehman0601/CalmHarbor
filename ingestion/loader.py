"""Text extraction utilities for PDF, HTML, and plain text documents.

All supported formats normalize down to clean UTF-8 text so downstream
chunking and embedding logic treats every document identically.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from typing import Callable

from bs4 import BeautifulSoup, Tag
from pypdf import PdfReader

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".html", ".htm", ".txt"})

# Tags stripped from HTML pages so menus, scripts, and footers do not dilute
# semantic embeddings with boilerplate navigation text.
_HTML_NOISE_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "noscript",
    "svg",
    "nav",
    "footer",
    "header",
    "aside",
)


def _clean_text(raw_text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    joined = "\n".join(lines)
    # Collapse runs of 3+ newlines into a clean single blank line between paragraphs.
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _extract_txt(file_path: Path) -> str:
    """Read a plain text file with UTF-8 (falling back cleanly if needed)."""
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return file_path.read_text(encoding="latin-1", errors="replace")


def _extract_html(file_path: Path) -> str:
    """Extract readable body text from an HTML file, stripping page chrome."""
    raw_html = _extract_txt(file_path)
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup.find_all(list(_HTML_NOISE_TAGS)):
        if isinstance(tag, Tag):
            tag.decompose()
    return soup.get_text(separator="\n")


def _ocr_pdf(file_path: Path) -> str:
    """Optional OCR fallback for scanned image-only PDFs using pdf2image + pytesseract."""
    try:
        pdf2image = importlib.import_module("pdf2image")
        pytesseract = importlib.import_module("pytesseract")
    except ImportError as exc:
        raise ValueError(
            f"No selectable text could be extracted from '{file_path.name}'. "
            "If this is a scanned PDF, install optional OCR support (`pytesseract` and `pdf2image` + Tesseract OCR) "
            "or upload a text-selectable PDF, HTML, or TXT file."
        ) from exc

    images = pdf2image.convert_from_path(str(file_path))
    ocr_pages = [(pytesseract.image_to_string(img) or "").strip() for img in images]
    return "\n\n".join(page for page in ocr_pages if page)


def _extract_pdf(file_path: Path) -> str:
    """Extract text page-by-page from a PDF using pypdf, falling back to OCR if empty."""
    reader = PdfReader(str(file_path))
    pages: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text)
    if pages:
        return "\n\n".join(pages)
    return _ocr_pdf(file_path)


_EXTRACTORS: dict[str, Callable[[Path], str]] = {
    ".txt": _extract_txt,
    ".html": _extract_html,
    ".htm": _extract_html,
    ".pdf": _extract_pdf,
}


def is_supported_file(file_path: Path) -> bool:
    """Return True when the file extension is supported for ingestion."""
    return file_path.suffix.lower() in SUPPORTED_EXTENSIONS


def extract_text(file_path: Path) -> str:
    """Extract and normalize text from a PDF, HTML, or TXT file.

    Raises:
        FileNotFoundError: If `file_path` does not exist.
        ValueError: If the extension is unsupported or no readable text was found.
    """
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Document file not found: {file_path}")

    ext = file_path.suffix.lower()
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}' for {file_path.name}. Supported: {supported}")

    cleaned = _clean_text(extractor(file_path))
    if not cleaned:
        raise ValueError(
            f"No readable text could be extracted from '{file_path.name}'. "
            "If this is a scanned PDF, please provide a text-selectable PDF or TXT/HTML file."
        )
    return cleaned
