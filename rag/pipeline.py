"""End-to-end chat orchestration enforcing safety -> retrieval -> RAG / fallback.

Order of operations (must stay strictly in this sequence):
1. Safety check (crisis keyword list + LLM classification).
2. Optional follow-up query rewriting when conversation history exists.
3. Hybrid vector + BM25 retrieval across all categories (top 4 chunks).
4. Grounded document-only answer (if score >= threshold) or labeled fallback.
5. Post-generation clinical guardrail audit (blocks accidental meds/diagnoses).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from app.config import DEFAULT_SYSTEM_PROMPT, format_helplines_text, settings
from rag.llm import BaseLLMProvider, LLMError, get_llm_provider
from rag.retriever import RetrievalResult, retrieve_context
from rag.safety import SafetyResult, audit_generated_response, check_crisis

FALLBACK_NOTICE = (
    "Note: This reply is generated from general AI knowledge rather than our "
    "verified support documents.\n\n"
)

NO_FALLBACK_MESSAGE = (
    "I hear how difficult things feel right now, and I want to be honest that I "
    "don't have verified support document guidance matching your question. "
    "Please consider reaching out to a trusted person or a licensed mental health "
    "professional who can support you directly."
)

_REWRITE_PROMPT = (
    "Rewrite the latest user message into a standalone search query for retrieving "
    "self-help psychology documents. Include the relevant situation from the recent "
    "conversation (such as breakup, grief, exam stress, or loneliness) only if the "
    "latest message refers back to it. Output ONLY the rewritten query text."
)


@dataclass(frozen=True)
class ChatResponse:
    """Structured result returned by `run_chat_pipeline` and logged to SQLite."""

    answer: str
    mode: str  # "crisis" | "rag" | "fallback" | "no_answer"
    matched_category: str | None
    score: float | None
    sources: list[dict[str, str]] = field(default_factory=list)
    fallback_used: bool = False
    crisis_triggered: bool = False
    safety_reason: str = ""
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)


def _format_history_messages(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    """Keep up to the last 3 user/assistant pairs cleanly formatted."""
    if not history:
        return []
    trimmed = history[-6:]
    return [
        {"role": msg["role"], "content": msg["content"]}
        for msg in trimmed
        if msg.get("role") in {"user", "assistant"} and msg.get("content")
    ]


def rewrite_followup_query(
    user_message: str,
    history: list[dict[str, str]] | None,
    llm: BaseLLMProvider,
) -> str:
    """Condense recent conversation context + follow-up into a clear retrieval query."""
    if not history:
        return user_message

    recent = _format_history_messages(history)[-4:]
    transcript = "\n".join(f"{m['role'].upper()}: {m['content'][:300]}" for m in recent)
    try:
        rewritten = llm.chat(
            messages=[
                {"role": "system", "content": _REWRITE_PROMPT},
                {
                    "role": "user",
                    "content": f"RECENT CONVERSATION:\n{transcript}\n\nLATEST MESSAGE:\n{user_message}",
                },
            ],
            temperature=0.0,
            max_tokens=80,
        ).strip()
        return rewritten if rewritten else user_message
    except LLMError:
        last_user = next((m["content"] for m in reversed(recent) if m["role"] == "user"), "")
        return f"{last_user} {user_message}".strip() if last_user else user_message


def _build_grounded_messages(
    user_message: str,
    passing_chunks: list[dict[str, Any]],
    system_prompt: str,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Construct document-grounded chat prompt using only passing chunks."""
    context_blocks = []
    for idx, chunk in enumerate(passing_chunks, start=1):
        context_blocks.append(
            f"[Excerpt {idx} | Source: {chunk['source']} | Category: {chunk['category']} | "
            f"Score: {chunk['score']:.2f}]\n{chunk['text']}"
        )
    joined_context = "\n\n---\n\n".join(context_blocks)

    user_payload = (
        "Answer the user's message using ONLY the verified document excerpts below. "
        "Warmly acknowledge their feelings first, then share practical steps grounded "
        "strictly in the excerpts, and include a brief reminder that this is not a "
        "substitute for professional care. Do not invent facts, medications, diagnoses, "
        "or sources not present in the excerpts.\n\n"
        f"VERIFIED CONTEXT:\n{joined_context}\n\n"
        f"USER MESSAGE:\n{user_message}"
    )
    return [
        {"role": "system", "content": system_prompt},
        *_format_history_messages(history),
        {"role": "user", "content": user_payload},
    ]


def _build_fallback_messages(
    user_message: str,
    system_prompt: str,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Construct general-AI fallback prompt when no verified document matches."""
    user_payload = (
        "No verified support document excerpts matched this question closely enough. "
        "Respond warmly by validating the user's feelings first, give cautious general "
        "supportive guidance without diagnosing or mentioning medications/doses, and "
        "remind them that this is not a substitute for a mental health professional. "
        "Do not claim your answer comes from any specific document or study.\n\n"
        f"USER MESSAGE:\n{user_message}"
    )
    return [
        {"role": "system", "content": system_prompt},
        *_format_history_messages(history),
        {"role": "user", "content": user_payload},
    ]


def _prepare_route(
    clean_message: str,
    *,
    threshold: float,
    use_fallback: bool,
    active_prompt: str,
    crisis_reply: str,
    provider: BaseLLMProvider,
    conversation_history: list[dict[str, str]] | None,
    retriever_fn: Callable[[str, float | None, int | None], RetrievalResult],
    safety_fn: Callable[..., SafetyResult],
) -> tuple[ChatResponse | None, dict[str, Any]]:
    """Execute safety check, query rewriting, and retrieval, returning either an early response or generation plan."""
    # Step 1: SAFETY CHECK FIRST — never retrieve or generate normal answers on crisis.
    safety = safety_fn(clean_message, llm=provider)
    if safety.is_crisis:
        return (
            ChatResponse(
                answer=crisis_reply,
                mode="crisis",
                matched_category=None,
                score=None,
                sources=[],
                fallback_used=False,
                crisis_triggered=True,
                safety_reason=safety.reason or safety.trigger_source,
            ),
            {},
        )

    # Step 2: Optional multi-turn follow-up query rewriting + retrieval across ALL categories.
    search_query = rewrite_followup_query(clean_message, conversation_history, provider)
    retrieval = retriever_fn(search_query, threshold, settings.top_k_results)

    if retrieval.passed_threshold and retrieval.passing_chunks:
        messages = _build_grounded_messages(
            clean_message, retrieval.passing_chunks, active_prompt, history=conversation_history
        )
        return None, {
            "mode": "rag",
            "messages": messages,
            "retrieval": retrieval,
            "fallback_used": False,
        }

    if use_fallback:
        messages = _build_fallback_messages(
            clean_message, active_prompt, history=conversation_history
        )
        return None, {
            "mode": "fallback",
            "messages": messages,
            "retrieval": retrieval,
            "fallback_used": True,
        }

    return (
        ChatResponse(
            answer=NO_FALLBACK_MESSAGE,
            mode="no_answer",
            matched_category=None,
            score=retrieval.best_score,
            sources=[],
            fallback_used=False,
            crisis_triggered=False,
            retrieved_chunks=retrieval.chunks,
        ),
        {},
    )


def _finalize_answer(raw_answer: str, plan: dict[str, Any]) -> ChatResponse:
    """Apply post-generation clinical guardrails and fallback labeling."""
    audited_answer, violations = audit_generated_response(raw_answer)
    if plan["fallback_used"] and not audited_answer.startswith(FALLBACK_NOTICE):
        final_answer = f"{FALLBACK_NOTICE}{audited_answer}"
    else:
        final_answer = audited_answer

    retrieval: RetrievalResult = plan["retrieval"]
    safety_note = f"guardrail:{','.join(violations)}" if violations else ""

    return ChatResponse(
        answer=final_answer,
        mode=plan["mode"],
        matched_category=retrieval.matched_category if plan["mode"] == "rag" else None,
        score=retrieval.best_score,
        sources=retrieval.sources if plan["mode"] == "rag" else [],
        fallback_used=plan["fallback_used"],
        crisis_triggered=False,
        safety_reason=safety_note,
        retrieved_chunks=retrieval.chunks,
    )


def run_chat_pipeline(
    user_message: str,
    *,
    similarity_threshold: float | None = None,
    fallback_enabled: bool | None = None,
    system_prompt: str | None = None,
    helpline_text: str | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    llm: BaseLLMProvider | None = None,
    retriever_fn: Callable[[str, float | None, int | None], RetrievalResult] = retrieve_context,
    safety_fn: Callable[..., SafetyResult] = check_crisis,
) -> ChatResponse:
    """Execute the complete safety -> retrieval -> grounded/fallback chat pipeline."""
    clean_message = user_message.strip()
    if not clean_message:
        raise ValueError("User message cannot be empty.")

    threshold = (
        settings.default_similarity_threshold
        if similarity_threshold is None
        else float(similarity_threshold)
    )
    use_fallback = settings.default_fallback_enabled if fallback_enabled is None else fallback_enabled
    active_prompt = (system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
    crisis_reply = (helpline_text or format_helplines_text()).strip()
    provider = llm or get_llm_provider()

    early_response, plan = _prepare_route(
        clean_message,
        threshold=threshold,
        use_fallback=use_fallback,
        active_prompt=active_prompt,
        crisis_reply=crisis_reply,
        provider=provider,
        conversation_history=conversation_history,
        retriever_fn=retriever_fn,
        safety_fn=safety_fn,
    )
    if early_response is not None:
        return early_response

    raw_answer = provider.chat(plan["messages"])
    return _finalize_answer(raw_answer, plan)


def run_chat_pipeline_stream(
    user_message: str,
    *,
    similarity_threshold: float | None = None,
    fallback_enabled: bool | None = None,
    system_prompt: str | None = None,
    helpline_text: str | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    llm: BaseLLMProvider | None = None,
    retriever_fn: Callable[[str, float | None, int | None], RetrievalResult] = retrieve_context,
    safety_fn: Callable[..., SafetyResult] = check_crisis,
) -> Iterator[dict[str, Any]]:
    """Streaming variant emitting stage updates, routing metadata, and answer tokens."""
    clean_message = user_message.strip()
    if not clean_message:
        raise ValueError("User message cannot be empty.")

    threshold = (
        settings.default_similarity_threshold
        if similarity_threshold is None
        else float(similarity_threshold)
    )
    use_fallback = settings.default_fallback_enabled if fallback_enabled is None else fallback_enabled
    active_prompt = (system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
    crisis_reply = (helpline_text or format_helplines_text()).strip()
    provider = llm or get_llm_provider()

    yield {"event": "stage", "stage": "safety", "label": "Checking safety..."}
    safety = safety_fn(clean_message, llm=provider)
    if safety.is_crisis:
        resp = ChatResponse(
            answer=crisis_reply,
            mode="crisis",
            matched_category=None,
            score=None,
            sources=[],
            fallback_used=False,
            crisis_triggered=True,
            safety_reason=safety.reason or safety.trigger_source,
        )
        yield {
            "event": "meta",
            "mode": resp.mode,
            "matched_category": None,
            "score": None,
            "sources": [],
            "fallback_used": False,
            "crisis_triggered": True,
        }
        yield {"event": "token", "text": resp.answer}
        yield {"event": "done", "response": resp}
        return

    yield {"event": "stage", "stage": "retrieval", "label": "Searching verified support guides..."}
    search_query = rewrite_followup_query(clean_message, conversation_history, provider)
    retrieval = retriever_fn(search_query, threshold, settings.top_k_results)

    if retrieval.passed_threshold and retrieval.passing_chunks:
        plan = {
            "mode": "rag",
            "messages": _build_grounded_messages(
                clean_message, retrieval.passing_chunks, active_prompt, history=conversation_history
            ),
            "retrieval": retrieval,
            "fallback_used": False,
        }
    elif use_fallback:
        plan = {
            "mode": "fallback",
            "messages": _build_fallback_messages(
                clean_message, active_prompt, history=conversation_history
            ),
            "retrieval": retrieval,
            "fallback_used": True,
        }
    else:
        resp = ChatResponse(
            answer=NO_FALLBACK_MESSAGE,
            mode="no_answer",
            matched_category=None,
            score=retrieval.best_score,
            sources=[],
            fallback_used=False,
            crisis_triggered=False,
            retrieved_chunks=retrieval.chunks,
        )
        yield {
            "event": "meta",
            "mode": resp.mode,
            "matched_category": None,
            "score": resp.score,
            "sources": [],
            "fallback_used": False,
            "crisis_triggered": False,
        }
        yield {"event": "token", "text": resp.answer}
        yield {"event": "done", "response": resp}
        return

    yield {"event": "stage", "stage": "generation", "label": "Drafting grounded guidance..."}
    yield {
        "event": "meta",
        "mode": plan["mode"],
        "matched_category": retrieval.matched_category if plan["mode"] == "rag" else None,
        "score": retrieval.best_score,
        "sources": retrieval.sources if plan["mode"] == "rag" else [],
        "fallback_used": plan["fallback_used"],
        "crisis_triggered": False,
    }

    if plan["fallback_used"]:
        yield {"event": "token", "text": FALLBACK_NOTICE}

    buffered: list[str] = []
    for piece in provider.chat_stream(plan["messages"]):
        buffered.append(piece)
        yield {"event": "token", "text": piece}

    final_resp = _finalize_answer("".join(buffered).strip(), plan)
    if final_resp.safety_reason.startswith("guardrail:"):
        yield {"event": "replace", "text": final_resp.answer}
    yield {"event": "done", "response": final_resp}
