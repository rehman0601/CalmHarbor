"""CLI script for Stage 2: document ingestion, ChromaDB indexing, and retrieval testing.

Examples:
    python -m ingestion.cli index --reset
    python -m ingestion.cli add data/documents/grief/Bereavement.pdf --category "Grief and loss"
    python -m ingestion.cli query "I cannot focus on studying for my final exams"
    python -m ingestion.cli stats
"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.config import settings
from ingestion.indexer import (
    get_collection_stats,
    index_directory,
    index_document,
    query_collection,
    resolve_category_name,
)


def _cmd_index(args: argparse.Namespace) -> None:
    target_dir = Path(args.dir) if args.dir else settings.documents_path
    summary = index_directory(root_dir=target_dir, reset=args.reset)

    print(f"\nIndexed {summary['total_files']} file(s) -> {summary['total_chunks']} chunk(s).")
    if summary["chunks_per_category"]:
        print("\nChunks by category:")
        for cat, count in sorted(summary["chunks_per_category"].items()):
            print(f"  - {cat}: {count}")

    if summary["skipped_files"]:
        print("\nSkipped files:")
        for item in summary["skipped_files"]:
            print(f"  - {item['file']}: {item['reason']}")


def _cmd_add(args: argparse.Namespace) -> None:
    file_path = Path(args.file)
    category = resolve_category_name(args.category)
    chunks = index_document(file_path=file_path, category=category)
    print(f"Indexed '{file_path.name}' under category '{category}' ({chunks} chunk(s)).")


def _cmd_query(args: argparse.Namespace) -> None:
    results = query_collection(
        query=args.question,
        top_k=args.top_k,
        category=args.category,
    )
    if not results:
        print("No chunks found in ChromaDB. Run `python -m ingestion.cli index` first.")
        return

    threshold = args.threshold
    best_score = results[0]["score"]
    passed = best_score >= threshold

    print(f"\nQuery: {args.question}")
    print(f"Best score: {best_score:.4f} | Threshold: {threshold:.2f} | Passes threshold: {passed}")
    if passed:
        print(f"Matched category (top chunk): {results[0]['category']}")
    print("-" * 80)

    for rank, item in enumerate(results, start=1):
        status = "PASS" if item["score"] >= threshold else "BELOW"
        preview = item["text"][:220].replace("\n", " ")
        if len(item["text"]) > 220:
            preview += "..."
        print(
            f"[{rank}] score={item['score']:.4f} ({status}) | "
            f"category={item['category']} | source={item['source']} (chunk #{item['chunk_index']})"
        )
        print(f"    {preview}\n")


def _cmd_stats(_args: argparse.Namespace) -> None:
    stats = get_collection_stats()
    print(f"\nChromaDB collection '{settings.chroma_collection_name}': {stats['total_chunks']} total chunk(s)")
    if stats["by_category"]:
        print("\nBy category:")
        for cat, count in sorted(stats["by_category"].items()):
            print(f"  - {cat}: {count}")
    if stats["by_source"]:
        print("\nBy source:")
        for src, count in sorted(stats["by_source"].items()):
            print(f"  - {src}: {count}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest psychology support documents into ChromaDB and test retrieval."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_index = subparsers.add_parser("index", help="Index all documents under category subfolders.")
    p_index.add_argument("--dir", type=str, default=None, help="Root documents directory.")
    p_index.add_argument("--reset", action="store_true", help="Clear existing index before indexing.")
    p_index.set_defaults(func=_cmd_index)

    p_add = subparsers.add_parser("add", help="Index a single file with an explicit category.")
    p_add.add_argument("file", type=str, help="Path to a .pdf, .html, or .txt file.")
    p_add.add_argument("--category", required=True, type=str, help="Exact category name or folder alias.")
    p_add.set_defaults(func=_cmd_add)

    p_query = subparsers.add_parser("query", help="Test semantic retrieval across ChromaDB.")
    p_query.add_argument("question", type=str, help="User question to search for.")
    p_query.add_argument("--top-k", type=int, default=settings.top_k_results)
    p_query.add_argument("--threshold", type=float, default=settings.default_similarity_threshold)
    p_query.add_argument("--category", type=str, default=None, help="Optional category filter.")
    p_query.set_defaults(func=_cmd_query)

    p_stats = subparsers.add_parser("stats", help="Show chunk counts per category and source.")
    p_stats.set_defaults(func=_cmd_stats)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
