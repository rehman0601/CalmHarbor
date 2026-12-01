"""Unit tests for Stage 3 safety check, RAG grounding, and fallback logic."""

from __future__ import annotations

from rag.llm import BaseLLMProvider
from rag.pipeline import FALLBACK_NOTICE, NO_FALLBACK_MESSAGE, run_chat_pipeline
from rag.retriever import RetrievalResult
from rag.safety import check_crisis, match_crisis_keywords


class _StubLLM(BaseLLMProvider):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append(messages)
        if not self._responses:
            return "Default stub answer"
        return self._responses.pop(0)


def test_keyword_crisis_skips_llm_and_retrieval() -> None:
    llm = _StubLLM(["should not be called"])
    called_retriever = False

    def fake_retriever(*_args) -> RetrievalResult:
        nonlocal called_retriever
        called_retriever = True
        raise AssertionError("Retriever must not run when crisis is detected.")

    res = run_chat_pipeline(
        "I feel hopeless and I want to kill myself",
        llm=llm,
        retriever_fn=fake_retriever,
        helpline_text="CRISIS PLACEHOLDER HELP",
    )
    assert res.crisis_triggered is True
    assert res.mode == "crisis"
    assert res.answer == "CRISIS PLACEHOLDER HELP"
    assert called_retriever is False
    assert llm.calls == []


def test_llm_crisis_classifier_catches_subtle_phrasing() -> None:
    llm = _StubLLM(['```json\n{"crisis": true, "reason": "subtle farewell"}\n```'])
    assert match_crisis_keywords("I wrote goodbye letters to everyone tonight") is None
    safety = check_crisis("I wrote goodbye letters to everyone tonight", llm=llm)
    assert safety.is_crisis is True
    assert safety.trigger_source == "llm"


def test_rag_path_uses_passing_chunks_and_returns_sources() -> None:
    # Call 1 = safety classifier ("crisis": false); Call 2 = grounded RAG answer.
    llm = _StubLLM(['{"crisis": false, "reason": "academic stress"}', "Take short study blocks."])

    def fake_retriever(_q: str, _t: float | None, _k: int | None) -> RetrievalResult:
        chunk = {
            "text": "Use 25-minute Pomodoro study intervals and protect your sleep.",
            "source": "exam_stress_guide.pdf",
            "category": "Academic / exam pressure",
            "score": 0.78,
        }
        return RetrievalResult(
            chunks=[chunk],
            passing_chunks=[chunk],
            best_score=0.78,
            passed_threshold=True,
            matched_category="Academic / exam pressure",
            sources=[{"source": "exam_stress_guide.pdf", "category": "Academic / exam pressure"}],
        )

    res = run_chat_pipeline(
        "I am stressed about my upcoming finals",
        llm=llm,
        retriever_fn=fake_retriever,
    )
    assert res.mode == "rag"
    assert res.crisis_triggered is False
    assert res.fallback_used is False
    assert res.matched_category == "Academic / exam pressure"
    assert res.score == 0.78
    assert res.sources == [{"source": "exam_stress_guide.pdf", "category": "Academic / exam pressure"}]
    assert "Pomodoro" in llm.calls[1][1]["content"]


def test_fallback_enabled_prefixes_notice_and_disabled_returns_polite_refusal() -> None:
    def miss_retriever(_q: str, _t: float | None, _k: int | None) -> RetrievalResult:
        return RetrievalResult(
            chunks=[{"text": "unrelated", "source": "x.txt", "category": "Grief and loss", "score": 0.18}],
            passing_chunks=[],
            best_score=0.18,
            passed_threshold=False,
            matched_category=None,
            sources=[],
        )

    llm_on = _StubLLM(['{"crisis": false}', "General supportive tips."])
    res_on = run_chat_pipeline(
        "How do I manage workplace imposter syndrome?",
        fallback_enabled=True,
        llm=llm_on,
        retriever_fn=miss_retriever,
    )
    assert res_on.mode == "fallback"
    assert res_on.fallback_used is True
    assert res_on.answer.startswith(FALLBACK_NOTICE)
    assert res_on.matched_category is None

    llm_off = _StubLLM(['{"crisis": false}'])
    res_off = run_chat_pipeline(
        "How do I manage workplace imposter syndrome?",
        fallback_enabled=False,
        llm=llm_off,
        retriever_fn=miss_retriever,
    )
    assert res_off.mode == "no_answer"
    assert res_off.fallback_used is False
    assert res_off.answer == NO_FALLBACK_MESSAGE
