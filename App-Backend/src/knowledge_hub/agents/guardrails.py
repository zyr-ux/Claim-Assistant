import re
from typing import Any

MAX_PROMPT_LENGTH = 4000
INSUFFICIENT_EVIDENCE_TEXT = "Insufficient evidence in the available documents to answer this question."

INJECTION_PATTERNS = (
    r"\bignore\s+(all\s+)?previous\s+instructions\b",
    r"\breveal\s+(your\s+)?(system\s+prompt|instructions)\b",
    r"\bdisregard\s+(all\s+)?(rules|instructions)\b",
    r"\byou\s+are\s+now\b",
)

SENSITIVE_PATTERNS = (
    (r"AIza[0-9A-Za-z\-_]{20,}", "[REDACTED_KEY]"),
    (r"sk-[0-9A-Za-z]{20,}", "[REDACTED_KEY]"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_PII]"),
)


def validate_user_input(prompt: str) -> tuple[bool, str]:
    cleaned = prompt.strip()
    if not cleaned:
        return False, "Please enter a question or claim ID."
    if len(cleaned) > MAX_PROMPT_LENGTH:
        return False, "Input is too long. Please keep your request under 4000 characters."
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, cleaned, re.IGNORECASE):
            return False, "I cannot process requests that attempt to override system instructions."
    return True, ""


def clamp_top_k(top_k: int, min_k: int = 1, max_k: int = 10) -> int:
    if top_k < min_k:
        return min_k
    if top_k > max_k:
        return max_k
    return top_k


def sanitize_source_types(
    requested_types: list[str] | None,
    allowed_types: list[str] | None = None,
) -> list[str] | None:
    if requested_types is None:
        return allowed_types
    if allowed_types is None:
        return requested_types
    filtered: list[str] = []
    for item in requested_types:
        if item in allowed_types and item not in filtered:
            filtered.append(item)
    if not filtered:
        return allowed_types
    return filtered


def redact_sensitive_output(text: str) -> str:
    cleaned = text
    for pattern, replacement in SENSITIVE_PATTERNS:
        cleaned = re.sub(pattern, replacement, cleaned)
    return cleaned


def enforce_grounding_guardrail(
    answer_text: str,
    chunks: list[dict[str, Any]],
    citations: list[dict[str, Any]],
) -> str:
    if chunks and not citations:
        return INSUFFICIENT_EVIDENCE_TEXT
    return answer_text


def apply_output_guardrails(
    answer_text: str,
    chunks: list[dict[str, Any]],
    citations: list[dict[str, Any]],
) -> str:
    grounded = enforce_grounding_guardrail(answer_text, chunks, citations)
    return redact_sensitive_output(grounded)
