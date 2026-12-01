"""Unit tests for Stage 2 ingestion, chunking, and category-tagged ChromaDB indexing."""

from __future__ import annotations

import math
from pathlib import Path

import chromadb
import pytest

from ingestion.chunker import chunk_text, estimate_tokens
from ingestion.indexer import (
    delete_document_chunks,
    get_collection,
    index_directory,
    index_document,
    query_collection,
    resolve_category_name,
)
from ingestion.loader import extract_text


class _FakeEmbeddings:
    def __init__(self, vectors: list[list[float]]) -> None:
        self._vectors = vectors

    def tolist(self) -> list[list[float]]:
        return self._vectors


class _DeterministicEmbedder:
    """Lightweight offline embedder so unit tests run without downloading HF weights."""

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> _FakeEmbeddings:
        vectors: list[list[float]] = []
        keywords = ("breakup", "grief", "exam", "lonely")
        for text in texts:
            lowered = text.lower()
            vec = [float(lowered.count(kw)) + 0.05 for kw in keywords]
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return _FakeEmbeddings(vectors)


def test_extract_text_from_txt_and_html(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("First line.\n\n\nSecond line.   ", encoding="utf-8")
    assert extract_text(txt_file) == "First line.\n\nSecond line."

    html_file = tmp_path / "guide.html"
    html_file.write_text(
        """
        <html>
          <head><style>.x{color:red}</style><script>alert(1)</script></head>
          <body>
            <nav>Menu Home Contact</nav>
            <main><h1>Coping Steps</h1><p>Take one day at a time.</p></main>
            <footer>Copyright 2026</footer>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    extracted = extract_text(html_file)
    assert "Coping Steps" in extracted
    assert "Take one day at a time." in extracted
    assert "alert(1)" not in extracted
    assert "Menu Home Contact" not in extracted
    assert "Copyright 2026" not in extracted


def test_extract_text_rejects_unsupported_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "image.png"
    bad_file.write_bytes(b"png")
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text(bad_file)


def test_chunk_text_respects_size_and_overlap() -> None:
    sentences = [f"Sentence number {i} gives practical coping advice for stress." for i in range(40)]
    document = " ".join(sentences)
    chunks = chunk_text(document, chunk_size_tokens=100, overlap_tokens=20)

    assert len(chunks) > 2
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(estimate_tokens(c.text) <= 130 for c in chunks)
    # Adjacent chunks should share overlapping words at boundaries.
    first_tail = set(chunks[0].text.split()[-6:])
    second_head = set(chunks[1].text.split()[:10])
    assert first_tail & second_head


def test_resolve_category_name_aliases() -> None:
    assert resolve_category_name("heartbreak") == "Heartbreak / relationship breakup"
    assert resolve_category_name("grief") == "Grief and loss"
    assert resolve_category_name("academic_pressure") == "Academic / exam pressure"
    assert resolve_category_name("loneliness") == "Loneliness and isolation"


def test_index_query_and_delete_roundtrip(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    (docs_dir / "heartbreak").mkdir(parents=True)
    (docs_dir / "academic_pressure").mkdir(parents=True)

    (docs_dir / "heartbreak" / "breakup.txt").write_text(
        "After a breakup, setting healthy boundaries and maintaining a sleep routine helps recovery.",
        encoding="utf-8",
    )
    (docs_dir / "academic_pressure" / "exams.txt").write_text(
        "For exam pressure, break your revision into short blocks and practice slow breathing.",
        encoding="utf-8",
    )
    # File outside a category folder should be skipped cleanly.
    (docs_dir / "loose.txt").write_text("Unassigned file", encoding="utf-8")

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = get_collection(client=client, collection_name="test_collection")
    embedder = _DeterministicEmbedder()

    summary = index_directory(root_dir=docs_dir, collection=collection, embedder=embedder)
    assert summary["total_files"] == 2
    assert len(summary["skipped_files"]) == 1

    results = query_collection(
        query="How do I cope with exam pressure?",
        top_k=4,
        collection=collection,
        embedder=embedder,
    )
    assert len(results) == 2
    assert results[0]["category"] == "Academic / exam pressure"
    assert results[0]["source"] == "exams.txt"
    assert 0.0 <= results[0]["score"] <= 1.0

    # Deleting chunks by doc_id removes only that document's chunks.
    doc_id = results[0]["doc_id"]
    delete_document_chunks(doc_id, collection=collection)
    remaining = query_collection(
        query="breakup",
        top_k=4,
        collection=collection,
        embedder=embedder,
    )
    assert len(remaining) == 1
    assert remaining[0]["source"] == "breakup.txt"

    # Explicit single-file re-index works and assigns exactly one category.
    count = index_document(
        file_path=docs_dir / "academic_pressure" / "exams.txt",
        category="Academic / exam pressure",
        doc_id="manual_exam_doc",
        collection=collection,
        embedder=embedder,
    )
    assert count == 1
    assert collection.count() == 2
