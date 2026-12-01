"""Category-tagged ChromaDB indexing and retrieval helpers.

Every chunk stored in ChromaDB carries both `category` and `source` in its
metadata so retrieval can search across ALL categories at once while returning
accurate citations and matched-category labels.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

from app.config import DEFAULT_CATEGORIES, settings
from ingestion.chunker import chunk_text
from ingestion.loader import extract_text, is_supported_file

# Folder-name aliases so local Stage 2 directories like `data/documents/heartbreak/`
# automatically map to the canonical situation category names.
CATEGORY_FOLDER_ALIASES: dict[str, str] = {
    "heartbreak": DEFAULT_CATEGORIES[0],
    "relationship_breakup": DEFAULT_CATEGORIES[0],
    "breakup": DEFAULT_CATEGORIES[0],
    "grief": DEFAULT_CATEGORIES[1],
    "grief_and_loss": DEFAULT_CATEGORIES[1],
    "bereavement": DEFAULT_CATEGORIES[1],
    "academic_pressure": DEFAULT_CATEGORIES[2],
    "exam_pressure": DEFAULT_CATEGORIES[2],
    "academic": DEFAULT_CATEGORIES[2],
    "exams": DEFAULT_CATEGORIES[2],
    "loneliness": DEFAULT_CATEGORIES[3],
    "loneliness_and_isolation": DEFAULT_CATEGORIES[3],
    "isolation": DEFAULT_CATEGORIES[3],
}


@lru_cache(maxsize=1)
def get_embedder(model_name: str | None = None) -> SentenceTransformer:
    """Load and cache the local sentence-transformers embedding model.

    Tries `local_files_only=True` first so cached runs start instantly without
    waiting on Hugging Face network checks; falls back to downloading on first run.
    """
    name = model_name or settings.embedding_model
    try:
        return SentenceTransformer(name, local_files_only=True)
    except Exception:
        return SentenceTransformer(name)


def get_chroma_client(persist_dir: Path | None = None) -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client anchored to `persist_dir`."""
    target_dir = persist_dir or settings.chroma_path
    target_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(target_dir))


def get_collection(
    client: chromadb.ClientAPI | None = None,
    collection_name: str | None = None,
) -> Collection:
    """Return (or create) the ChromaDB collection configured for cosine similarity.

    Why `hnsw:space = cosine`:
    ChromaDB defaults to squared L2 distance (`[0, inf)`), which is hard to tune
    as a percentage-like threshold in an admin UI. Cosine distance gives a
    bounded similarity score (`similarity = 1.0 - distance`, ~0.0 to 1.0), making
    threshold controls (e.g., 0.45) predictable and easy to explain.
    """
    chroma_client = client or get_chroma_client()
    name = collection_name or settings.chroma_collection_name
    return chroma_client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection(
    client: chromadb.ClientAPI | None = None,
    collection_name: str | None = None,
) -> Collection:
    """Delete and recreate the ChromaDB collection for a clean full re-index."""
    chroma_client = client or get_chroma_client()
    name = collection_name or settings.chroma_collection_name
    try:
        chroma_client.delete_collection(name=name)
    except Exception:
        # Collection does not exist yet; nothing to delete.
        pass
    return get_collection(client=chroma_client, collection_name=name)


def make_doc_id(file_path: Path, source_name: str | None = None) -> str:
    """Generate a stable string document ID when no SQLite ID is supplied."""
    label = source_name or str(file_path.resolve())
    digest = hashlib.sha1(label.encode("utf-8")).hexdigest()[:12]
    stem = "".join(ch if ch.isalnum() else "_" for ch in file_path.stem)[:40].strip("_")
    return f"{stem}_{digest}" if stem else digest


def resolve_category_name(raw_name: str) -> str:
    """Resolve folder names or case-insensitive category names to canonical labels."""
    cleaned = raw_name.strip()
    slug = cleaned.lower().replace("-", "_").replace(" ", "_")
    if slug in CATEGORY_FOLDER_ALIASES:
        return CATEGORY_FOLDER_ALIASES[slug]

    for canonical in DEFAULT_CATEGORIES:
        if cleaned.lower() == canonical.lower():
            return canonical
    return cleaned


def delete_document_chunks(doc_id: str, collection: Collection | None = None) -> None:
    """Remove all indexed chunks belonging to `doc_id` from ChromaDB."""
    target = collection or get_collection()
    target.delete(where={"doc_id": str(doc_id)})


def index_document(
    file_path: Path,
    category: str,
    source_name: str | None = None,
    doc_id: str | None = None,
    collection: Collection | None = None,
    embedder: SentenceTransformer | None = None,
) -> int:
    """Extract, chunk, embed, and store a single category-tagged document.

    Each document belongs to exactly one category; both `category` and `source`
    are stored on every chunk's metadata.
    """
    clean_category = category.strip()
    if not clean_category:
        raise ValueError("Every document must be tagged with exactly one non-empty category.")

    display_source = (source_name or file_path.name).strip()
    resolved_doc_id = str(doc_id or make_doc_id(file_path, source_name=display_source))

    text = extract_text(file_path)
    chunks = chunk_text(
        text,
        chunk_size_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    if not chunks:
        raise ValueError(f"Chunking produced 0 chunks for '{display_source}'.")

    target_collection = collection or get_collection()
    model = embedder or get_embedder()

    # Delete any prior chunks for this doc_id first so re-indexing a shorter
    # revision does not leave orphaned trailing chunks in ChromaDB.
    delete_document_chunks(resolved_doc_id, collection=target_collection)

    texts = [chunk.text for chunk in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True).tolist()
    ids = [f"{resolved_doc_id}::chunk_{chunk.index}" for chunk in chunks]
    metadatas = [
        {
            "source": display_source,
            "category": clean_category,
            "doc_id": resolved_doc_id,
            "chunk_index": chunk.index,
        }
        for chunk in chunks
    ]

    target_collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(chunks)


def index_directory(
    root_dir: Path | None = None,
    reset: bool = False,
    collection: Collection | None = None,
    embedder: SentenceTransformer | None = None,
) -> dict[str, Any]:
    """Index all supported documents organized under category subfolders.

    Expected layout: `<root_dir>/<category_folder>/<document_file>`.
    Files directly inside `<root_dir>` without a category folder are skipped
    and reported in `skipped` because every document needs exactly one category.
    """
    base_dir = root_dir or settings.documents_path
    if not base_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {base_dir}")

    target_collection = reset_collection() if reset else (collection or get_collection())
    model = embedder or get_embedder()

    indexed_files: list[dict[str, Any]] = []
    skipped_files: list[dict[str, str]] = []
    category_counts: dict[str, int] = {}

    for path in sorted(base_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue

        rel_parts = path.relative_to(base_dir).parts
        if len(rel_parts) < 2:
            skipped_files.append(
                {
                    "file": str(path.relative_to(base_dir)),
                    "reason": "Place file inside a category subfolder so it gets a category tag.",
                }
            )
            continue

        if not is_supported_file(path):
            skipped_files.append(
                {
                    "file": str(path.relative_to(base_dir)),
                    "reason": f"Unsupported extension '{path.suffix}'",
                }
            )
            continue

        category = resolve_category_name(rel_parts[0])
        rel_source = str(path.relative_to(base_dir))
        chunk_count = index_document(
            file_path=path,
            category=category,
            source_name=path.name,
            doc_id=make_doc_id(path, source_name=rel_source),
            collection=target_collection,
            embedder=model,
        )
        indexed_files.append(
            {
                "file": rel_source,
                "source": path.name,
                "category": category,
                "chunks": chunk_count,
            }
        )
        category_counts[category] = category_counts.get(category, 0) + chunk_count

    return {
        "indexed_files": indexed_files,
        "skipped_files": skipped_files,
        "total_files": len(indexed_files),
        "total_chunks": sum(item["chunks"] for item in indexed_files),
        "chunks_per_category": category_counts,
    }


_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for",
        "from", "how", "i", "if", "in", "is", "it", "me", "my", "no", "not", "of",
        "on", "or", "our", "so", "that", "the", "their", "them", "this", "to", "was",
        "we", "what", "when", "where", "which", "who", "why", "will", "with", "you", "your",
    }
)


def _tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text into meaningful lowercase terms for lexical BM25 matching."""
    return [
        tok for tok in re.findall(r"[a-z0-9']+", text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    ]


def _compute_bm25_scores(query_tokens: list[str], doc_texts: list[str]) -> list[float]:
    """Compute pure-Python Okapi BM25 scores over indexed chunk documents."""
    n_docs = len(doc_texts)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    tokenized_docs = [_tokenize_for_bm25(doc) for doc in doc_texts]
    avgdl = sum(len(d) for d in tokenized_docs) / max(1, n_docs)
    if avgdl == 0:
        return [0.0] * n_docs

    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for tokens in tokenized_docs:
        counts = Counter(tokens)
        tfs.append(counts)
        for term in counts:
            df[term] += 1

    k1 = 1.5
    b = 0.75
    unique_q = set(query_tokens)
    scores: list[float] = []
    for idx, counts in enumerate(tfs):
        dl = len(tokenized_docs[idx])
        score = 0.0
        for term in unique_q:
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            term_df = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        scores.append(score)
    return scores


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a)) or 1.0
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b)) or 1.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def query_collection(
    query: str,
    top_k: int | None = None,
    category: str | None = None,
    collection: Collection | None = None,
    embedder: SentenceTransformer | None = None,
) -> list[dict[str, Any]]:
    """Hybrid search combining ChromaDB cosine similarity with Okapi BM25 keyword matching."""
    clean_query = query.strip()
    if not clean_query:
        return []

    target_collection = collection or get_collection()
    total_chunks = target_collection.count()
    if total_chunks == 0:
        return []

    k = min(top_k or settings.top_k_results, total_chunks)
    model = embedder or get_embedder()
    query_embedding = model.encode([clean_query], normalize_embeddings=True).tolist()[0]

    # 1. Dense semantic search via ChromaDB.
    dense_limit = min(max(k * 4, 20), total_chunks)
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": dense_limit,
        "include": ["documents", "metadatas", "distances"],
    }
    if category:
        query_kwargs["where"] = {"category": category}

    raw = target_collection.query(**query_kwargs)
    dense_ids = (raw.get("ids") or [[]])[0]
    dense_distances = (raw.get("distances") or [[]])[0]
    dense_by_id: dict[str, tuple[float, float]] = {}
    for cid, dist in zip(dense_ids, dense_distances):
        d_float = float(dist)
        dense_by_id[str(cid)] = (max(0.0, min(1.0, 1.0 - d_float)), d_float)

    # 2. Lexical BM25 over chunks (for exact coping terms like "Pomodoro" or "box breathing").
    get_kwargs: dict[str, Any] = {"include": ["documents", "metadatas", "embeddings"]}
    if category:
        get_kwargs["where"] = {"category": category}
    corpus = target_collection.get(**get_kwargs)
    all_ids = [str(cid) for cid in (corpus.get("ids") or [])]
    all_docs = corpus.get("documents") or []
    all_metas = corpus.get("metadatas") or []
    all_embs = corpus.get("embeddings")

    if not all_ids:
        return []

    bm25_scores = _compute_bm25_scores(_tokenize_for_bm25(clean_query), all_docs)

    fused: list[dict[str, Any]] = []
    for idx, (cid, doc_text, meta, bm25_raw) in enumerate(zip(all_ids, all_docs, all_metas, bm25_scores)):
        if cid in dense_by_id:
            dense_score, dist_val = dense_by_id[cid]
        elif all_embs is not None and idx < len(all_embs):
            dense_score = _cosine_similarity(query_embedding, list(all_embs[idx]))
            dist_val = 1.0 - dense_score
        else:
            dense_score = 0.0
            dist_val = 1.0

        # Bounded additive keyword bonus preserves pure semantic synonym matches
        # while lifting chunks containing exact clinical/coping terminology.
        bm25_norm = bm25_raw / (bm25_raw + 3.0) if bm25_raw > 0 else 0.0
        hybrid_score = round(min(1.0, dense_score + 0.12 * bm25_norm), 4)
        fused.append(
            {
                "text": doc_text,
                "source": (meta or {}).get("source", "unknown"),
                "category": (meta or {}).get("category", "unknown"),
                "doc_id": (meta or {}).get("doc_id", ""),
                "chunk_index": (meta or {}).get("chunk_index", 0),
                "score": hybrid_score,
                "dense_score": round(dense_score, 4),
                "bm25_score": round(bm25_raw, 4),
                "distance": round(dist_val, 4),
            }
        )

    fused.sort(key=lambda item: (item["score"], item["dense_score"]), reverse=True)
    return fused[:k]


def get_collection_stats(collection: Collection | None = None) -> dict[str, Any]:
    """Return total chunk count and counts grouped by category and source."""
    target_collection = collection or get_collection()
    total = target_collection.count()
    if total == 0:
        return {"total_chunks": 0, "by_category": {}, "by_source": {}}

    payload = target_collection.get(include=["metadatas"])
    by_category: dict[str, int] = {}
    by_source: dict[str, int] = {}

    for meta in payload.get("metadatas") or []:
        if not meta:
            continue
        cat = str(meta.get("category", "unknown"))
        src = str(meta.get("source", "unknown"))
        by_category[cat] = by_category.get(cat, 0) + 1
        by_source[src] = by_source.get(src, 0) + 1

    return {
        "total_chunks": total,
        "by_category": by_category,
        "by_source": by_source,
    }
