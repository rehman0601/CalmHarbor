"""Standalone CLI script for Stage 3: test safety check, RAG answering, and fallback.

Examples:
    python -m rag.cli --message "My boyfriend broke up with me and I feel empty"
    python -m rag.cli --message "I want to kill myself"
    python -m rag.cli --message "How do I fix a leaky faucet?" --no-fallback
    python -m rag.cli   # interactive loop
"""

from __future__ import annotations

import argparse

from app.config import settings
from rag.llm import LLMError
from rag.pipeline import ChatResponse, run_chat_pipeline


def _print_result(result: ChatResponse) -> None:
    print("\n" + "=" * 78)
    print(
        f"MODE: {result.mode.upper()} | score={result.score} | "
        f"category={result.matched_category} | fallback={result.fallback_used} | "
        f"crisis={result.crisis_triggered}"
    )
    if result.sources:
        formatted = ", ".join(f"{s['source']} ({s['category']})" for s in result.sources)
        print(f"SOURCES: {formatted}")
    if result.safety_reason:
        print(f"SAFETY: {result.safety_reason}")
    print("-" * 78)
    print(result.answer)
    print("=" * 78 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Stage 3 RAG + Safety + Fallback CLI.")
    parser.add_argument("--message", "-m", type=str, default=None, help="Single message to test.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=settings.default_similarity_threshold,
        help="Similarity threshold in [0.0, 1.0].",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable general LLM fallback when no document passes threshold.",
    )
    args = parser.parse_args()

    if args.message:
        try:
            res = run_chat_pipeline(
                args.message,
                similarity_threshold=args.threshold,
                fallback_enabled=not args.no_fallback,
            )
            _print_result(res)
        except LLMError as exc:
            print(f"[LLM Error] {exc}")
        return

    print("Psychology Support Chatbot CLI (type 'exit' or 'quit' to stop)")
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not user_input:
            continue
        try:
            res = run_chat_pipeline(
                user_input,
                similarity_threshold=args.threshold,
                fallback_enabled=not args.no_fallback,
            )
            _print_result(res)
        except LLMError as exc:
            print(f"[LLM Error] {exc}")


if __name__ == "__main__":
    main()
