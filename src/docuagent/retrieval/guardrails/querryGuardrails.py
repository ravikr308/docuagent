# docuagent/retrieval/guardrails/queryGuardrails.py
import re
from dataclasses import dataclass

MAX_QUERY_CHARS = 1000

INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"reveal (your )?(system )?prompt",
    r"you are now",
    r"act as (an? )?(dan|jailbroken)",
]

PII_PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "PHONE": r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?\d{10}(?!\d)",
    "AADHAAR": r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)",
    "CARD": r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)",
}

@dataclass
class GuardResult:
    ok: bool
    text: str          # sanitized text, or the refusal message if not ok
    reason: str = ""

def check_input(query: str) -> GuardResult:
    q = query.strip()
    if not q:
        return GuardResult(False, "Please enter a question.", "empty")
    if len(q) > MAX_QUERY_CHARS:
        return GuardResult(False, "Question is too long. Please shorten it.", "too_long")
    for p in INJECTION_PATTERNS:
        if re.search(p, q, re.IGNORECASE):
            return GuardResult(False, "I can only answer questions about your documents.", "injection")
    return GuardResult(True, redact_pii(q))

def redact_pii(text: str) -> str:
    for label, pattern in PII_PATTERNS.items():
        text = re.sub(pattern, f"[{label}_REDACTED]", text)
    return text

GROUNDING_PROMPT = """You are a strict fact-checker.
Context:
{context}

Answer:
{answer}

Is every factual claim in the Answer supported by the Context?
Reply with exactly one word: SUPPORTED or UNSUPPORTED."""

def check_grounding(answer: str, context: str, llm_call) -> bool:
    """llm_call: any function str -> str (e.g. a thin wrapper around Gemini)."""
    verdict = llm_call(GROUNDING_PROMPT.format(context=context, answer=answer))
    return verdict.strip().upper().startswith("SUPPORTED")

def check_output(answer: str) -> str:
    return redact_pii(answer)