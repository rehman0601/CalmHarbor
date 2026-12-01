"""Overlapping, sentence-aware text chunking for RAG ingestion.

Why token estimation + sentence boundaries:
1. Embedding models have strict context windows: `all-MiniLM-L6-v2` silently
   truncates inputs past 256 WordPiece tokens. Targeting ~220 tokens (~165 words)
   keeps every chunk inside the semantic window without installing extra
   tokenizer packages just to count tokens.
2. Splitting on paragraphs and sentence boundaries first (rather than raw
   character slicing) prevents cutting advice or coping steps mid-sentence.
3. Carrying ~30 tokens of overlap between adjacent chunks preserves continuity
   when a topic spans a chunk boundary.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# Empirically, English prose averages ~1.3 WordPiece tokens per whitespace word.
APPROX_TOKENS_PER_WORD: float = 1.3


@dataclass(frozen=True)
class TextChunk:
    """A single indexed text chunk along with its sequence position."""

    index: int
    text: str
    approx_tokens: int


def estimate_tokens(text: str) -> int:
    """Approximate token count from whitespace word count."""
    words = text.split()
    if not words:
        return 0
    return math.ceil(len(words) * APPROX_TOKENS_PER_WORD)


def _split_oversized_unit(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Split a single long sentence/block by word window when it exceeds `max_words`."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    step = max(1, max_words - overlap_words)
    slices: list[str] = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + max_words])
        slices.append(piece)
        if start + max_words >= len(words):
            break
    return slices


def _split_into_units(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Break text into paragraph/sentence units that individually fit within `max_words`."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        para = " ".join(paragraph.split())
        if not para:
            continue
        if len(para.split()) <= max_words:
            units.append(para)
            continue

        # Paragraph is too large: split on sentence endings, then word-slice if needed.
        sentences = re.split(r"(?<=[.!?])\s+", para)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            units.extend(_split_oversized_unit(sentence, max_words, overlap_words))
    return units


def _take_tail_words(units: list[str], overlap_words: int) -> list[str]:
    """Collect trailing text up to `overlap_words` words to seed the next chunk."""
    if overlap_words <= 0 or not units:
        return []
    tail_words = " ".join(units).split()[-overlap_words:]
    return [" ".join(tail_words)] if tail_words else []


def chunk_text(
    text: str,
    chunk_size_tokens: int = 220,
    overlap_tokens: int = 30,
) -> list[TextChunk]:
    """Split document text into overlapping chunks sized for the embedding model.

    Args:
        text: Cleaned document text.
        chunk_size_tokens: Target maximum tokens per chunk.
        overlap_tokens: Approximate token overlap carried between consecutive chunks.

    Returns:
        Ordered list of `TextChunk` objects.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    max_words = max(20, int(chunk_size_tokens / APPROX_TOKENS_PER_WORD))
    overlap_words = max(0, min(max_words // 2, int(overlap_tokens / APPROX_TOKENS_PER_WORD)))

    units = _split_into_units(cleaned, max_words=max_words, overlap_words=overlap_words)
    chunks: list[TextChunk] = []
    current_units: list[str] = []
    current_words = 0

    for unit in units:
        unit_words = len(unit.split())

        if current_units and current_words + unit_words > max_words:
            chunk_str = " ".join(current_units).strip()
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    text=chunk_str,
                    approx_tokens=estimate_tokens(chunk_str),
                )
            )
            overlap_seed = _take_tail_words(current_units, overlap_words)
            current_units = overlap_seed
            current_words = sum(len(part.split()) for part in current_units)

            # Avoid adding the exact same unit if overlap + unit still fits poorly;
            # only flush again if overlap alone wouldn't leave room.
            if current_units and current_words + unit_words > max_words:
                current_units = []
                current_words = 0

        current_units.append(unit)
        current_words += unit_words

    if current_units:
        chunk_str = " ".join(current_units).strip()
        # Avoid emitting a tiny duplicate trailing chunk that is wholly overlap.
        if not chunks or chunk_str not in chunks[-1].text:
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    text=chunk_str,
                    approx_tokens=estimate_tokens(chunk_str),
                )
            )

    return chunks
