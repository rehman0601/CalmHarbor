"""Vector retrieval wrapper searching across ALL document categories.

Why search across all categories instead of forcing the user to pick one:
People in distress rarely classify their problem upfront before typing. Searching
across the whole collection lets the similarity score naturally identify which
situation guide best matches their message.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.config import settings
from ingestion.indexer import query_collection


@dataclass(frozen=True)
class RetrievalResult:
    """Structured output of top-K vector search and threshold filtering."""

    chunks: list[dict[str, Any]]
    passing_chunks: list[dict[str, Any]]
    best_score: float
    passed_threshold: bool
    matched_category: str | None
    sources: list[dict[str, str]]


def retrieve_context(
    query: str,
    similarity_threshold: float | None = None,
    top_k: int | None = None,
) -> RetrievalResult:
    """Embed `query`, fetch top-K chunks via hybrid search across all categories, and apply threshold.

    Why a similarity threshold:
    Top-K vector search ALWAYS returns `K` chunks even if the question is
    completely unrelated (e.g., asking for a cooking recipe). Filtering by
    `best_score >= threshold` separates verified-document answers from the
    general-AI fallback path and prevents forced hallucinations.
    """
    threshold = (
        settings.default_similarity_threshold
        if similarity_threshold is None
        else float(similarity_threshold)
    )
    k = top_k or settings.top_k_results

    chunks = query_collection(query=query, top_k=k, category=None)
    if not chunks:
        return RetrievalResult(
            chunks=[],
            passing_chunks=[],
            best_score=0.0,
            passed_threshold=False,
            matched_category=None,
            sources=[],
        )

    best_score = float(chunks[0]["score"])
    passed = best_score >= threshold
    passing_chunks = [chunk for chunk in chunks if float(chunk["score"]) >= threshold] if passed else []

    matched_category: str | None = None
    unique_sources: list[dict[str, str]] = []
    if passing_chunks:
        matched_category = str(passing_chunks[0]["category"])
        seen: set[tuple[str, str]] = set()
        for chunk in passing_chunks:
            key = (str(chunk["source"]), str(chunk["category"]))
            if key not in seen:
                seen.add(key)
                unique_sources.append({"source": key[0], "category": key[1]})

    return RetrievalResult(
        chunks=chunks,
        passing_chunks=passing_chunks,
        best_score=round(best_score, 4),
        passed_threshold=passed,
        matched_category=matched_category,
        sources=unique_sources,
    )
