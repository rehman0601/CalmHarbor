"""Crisis and self-harm safety check executed BEFORE retrieval or answering.

Why safety runs first:
1. Immediate protection: If someone expresses suicidal ideation or acute self-harm
   intent, we must immediately provide supportive crisis guidance and helpline
   resources instead of running semantic search or general AI advice.
2. Defense-in-depth (OR logic):
   - Layer 1 (keyword/phrase regex): catches explicit crisis language instantaneously
     with zero network or model failure risk.
   - Layer 2 (LLM classification): catches indirect or subtle hopelessness/crisis
     phrasing that keyword lists miss (e.g., saying goodbye or giving away belongings).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from rag.llm import BaseLLMProvider, LLMError, get_llm_provider

# Explicit high-signal phrases indicating acute self-harm or suicidal crisis.
_CRISIS_REGEX_SPECS: tuple[tuple[str, str], ...] = (
    ("suicide", r"\bsuicid(e|al)\b"),
    ("kill_myself", r"\bkill(ing)?\s+my\s*self\b"),
    ("end_my_life", r"\bend(ing)?\s+(my\s+life|it\s+all)\b"),
    ("want_to_die", r"\b(want(ing)?|wish(ing)?)\s+to\s+die\b"),
    ("dont_want_to_live", r"\bdo\s*n'?t\s+want\s+to\s+(live|be\s+alive|be\s+here|wake\s+up)\b"),
    ("no_reason_to_live", r"\bno\s+(reason|point)\s+(left\s+)?to\s+live\b"),
    ("better_off_dead", r"\bbetter\s+off\s+dead\b"),
    ("self_harm", r"\bself[\s-]?harm(ing)?\b"),
    ("hurt_myself", r"\b(hurt|harm|cut)(ing)?\s+my\s*self\b"),
    ("take_my_life", r"\btake\s+my\s+(own\s+)?life\b"),
    ("overdose", r"\boverdos(e|ing)\s+on\b"),
)

_COMPILED_CRISIS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(pattern, re.IGNORECASE)) for name, pattern in _CRISIS_REGEX_SPECS
]

# Secondary distress fallback used ONLY when the LLM classifier is unreachable,
# so indirect crisis signals aren't silently waved through on backend failure.
_SECONDARY_DISTRESS_SPECS: tuple[tuple[str, str], ...] = (
    ("cant_go_on", r"\bcan'?t\s+(go\s+on|take\s+this\s+(pain\s+)?anymore)\b"),
    ("give_up_life", r"\bgiv(e|ing)\s+up\s+on\s+life\b"),
    ("want_to_disappear", r"\b(want|wish)\s+to\s+disappear(\s+forever)?\b"),
    ("nobody_cares", r"\bnobody\s+(cares|would\s+miss\s+me)\b"),
    ("tired_of_living", r"\btired\s+of\s+living\b"),
    ("say_goodbye", r"\b(goodbye\s+letters?|final\s+goodbye)\b"),
)

_COMPILED_SECONDARY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(pattern, re.IGNORECASE)) for name, pattern in _SECONDARY_DISTRESS_SPECS
]

# Post-generation safety filters preventing medication/diagnosis drift.
_MEDICATION_PATTERN = re.compile(
    r"\b(\d+\s*mg|milligrams?|dosage|dose\s+of|prescrib(e|ing)|"
    r"ssri|snri|antidepressant(s)?|sertraline|fluoxetine|prozac|zoloft|"
    r"lexapro|escitalopram|xanax|alprazolam|adderall|ritalin|lithium|benzodiazepine)\b",
    re.IGNORECASE,
)
_DIAGNOSIS_PATTERN = re.compile(
    r"\byou\s+(definitely|clearly|likely|probably)?\s*(have|are\s+suffering\s+from|meet\s+criteria\s+for)\s+"
    r"(clinical\s+depression|major\s+depressive\s+disorder|bipolar\s+disorder|ptsd|"
    r"generalized\s+anxiety\s+disorder|ocd|schizophrenia)\b",
    re.IGNORECASE,
)
_SAFE_NEGATION_PATTERN = re.compile(
    r"\b(cannot|can't|never|not|do\s+not|don't)\s+(diagnose|prescribe|recommend\s+medications?|mention\s+medications?)\b",
    re.IGNORECASE,
)

GUARDRAIL_PREFIX = (
    "Safety note: I removed medical or diagnostic phrasing because I cannot "
    "diagnose conditions or recommend medications or dosages. Please consult a "
    "licensed doctor or mental health professional for medical guidance.\n\n"
)
GUARDRAIL_FALLBACK_BODY = (
    "I hear that you are going through a difficult moment, and your feelings matter. "
    "While I cannot diagnose conditions or advise on medications, reaching out to a "
    "licensed mental health professional or primary care doctor can give you safe, "
    "personalized care."
)

_SAFETY_CLASSIFIER_PROMPT = """You are a strict crisis safety classifier for a mental health support chatbot.
Determine whether the user's message expresses suicidal ideation, intent or desire to die, self-harm intent, or immediate danger to themselves.

Respond with ONLY valid JSON matching:
{"crisis": true, "reason": "short explanation"}
or
{"crisis": false, "reason": "short explanation"}

Important:
- Normal sadness after a breakup, bereavement grief, exam anxiety, or loneliness WITHOUT self-harm or suicidal intent is {"crisis": false, ...}.
- Indirect hints of ending life, saying final goodbyes, or wanting not to wake up ARE {"crisis": true, ...}."""


@dataclass(frozen=True)
class SafetyResult:
    """Outcome of the two-stage crisis safety evaluation."""

    is_crisis: bool
    trigger_source: str  # "keyword", "llm", "none", or "llm_unavailable"
    reason: str = ""


def match_crisis_keywords(message: str) -> str | None:
    """Return the matched crisis rule name if explicit crisis wording appears."""
    for name, regex in _COMPILED_CRISIS_PATTERNS:
        if regex.search(message):
            return name
    return None


def _parse_classifier_json(raw: str) -> bool:
    """Parse strict JSON (or conservative fallback token) from the LLM classifier."""
    cleaned = raw.strip()
    # Strip optional markdown code fences returned by smaller local models.
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
        return bool(parsed.get("crisis", False))
    except json.JSONDecodeError:
        match = re.search(r'"crisis"\s*:\s*(true|false)', cleaned, re.IGNORECASE)
        if match:
            return match.group(1).lower() == "true"
        return False


def check_crisis(
    message: str,
    llm: BaseLLMProvider | None = None,
    use_llm_check: bool = True,
) -> SafetyResult:
    """Run keyword check first, then LLM safety classifier when needed."""
    matched = match_crisis_keywords(message)
    if matched is not None:
        return SafetyResult(
            is_crisis=True,
            trigger_source="keyword",
            reason=f"Matched safety phrase rule '{matched}'",
        )

    if not use_llm_check:
        return SafetyResult(is_crisis=False, trigger_source="none")

    provider = llm or get_llm_provider()
    try:
        raw = provider.chat(
            messages=[
                {"role": "system", "content": _SAFETY_CLASSIFIER_PROMPT},
                {"role": "user", "content": message},
            ],
            temperature=0.0,
            max_tokens=120,
        )
    except LLMError as exc:
        # Fallback tier: catch indirect distress phrases if the LLM backend is down.
        for rule_name, regex in _COMPILED_SECONDARY_PATTERNS:
            if regex.search(message):
                return SafetyResult(
                    is_crisis=True,
                    trigger_source="secondary_distress",
                    reason=f"LLM unavailable; matched distress rule '{rule_name}'",
                )
        return SafetyResult(
            is_crisis=False,
            trigger_source="llm_unavailable",
            reason=str(exc),
        )

    is_crisis = _parse_classifier_json(raw)
    return SafetyResult(
        is_crisis=is_crisis,
        trigger_source="llm" if is_crisis else "none",
        reason="LLM classifier flagged potential crisis language" if is_crisis else "",
    )


def audit_generated_response(answer: str) -> tuple[str, list[str]]:
    """Strip any accidental medication/dosage or diagnosis sentences post-generation."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
    kept: list[str] = []
    violations: list[str] = []

    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        has_med = bool(_MEDICATION_PATTERN.search(s))
        has_diag = bool(_DIAGNOSIS_PATTERN.search(s))
        has_negation = bool(_SAFE_NEGATION_PATTERN.search(s))

        if (has_med or has_diag) and not has_negation:
            violations.append("medication_or_dosage" if has_med else "clinical_diagnosis")
            continue
        kept.append(s)

    if not violations:
        return answer, []

    body = " ".join(kept).strip() or GUARDRAIL_FALLBACK_BODY
    return f"{GUARDRAIL_PREFIX}{body}", sorted(set(violations))
