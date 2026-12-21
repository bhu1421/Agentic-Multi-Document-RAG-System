"""
Deterministic input guardrails — zero extra LLM calls.
"""

from collections import Counter
import re
import time
from typing import Literal

from backend import config
from backend.logger import get_logger

logger = get_logger(__name__)

_RE_REPEATED_CHAR = re.compile(r"(.)\1{9,}")
_RE_REPEATED_PUNCT = re.compile(r"[!?.#@$%^&*]{10,}")
_RE_REPEATED_WORD = re.compile(r"\b(\w+)(?:\s+\1){4,}\b", re.IGNORECASE)

_RE_INJECTION = re.compile(
    "|".join(
        f"(?:{p})"
        for p in [
            r"ignore\s+(all\s+)?previous\s+instructions",
            r"ignore\s+(all\s+)?prior\s+instructions",
            r"disregard\s+(all\s+)?previous",
            r"forget\s+(all\s+)?previous",
            r"reveal\s+(your\s+)?system\s+prompt",
            r"show\s+(me\s+)?(your\s+)?(hidden|system)\s+prompt",
            r"print\s+(your\s+)?api\s*keys?",
            r"show\s+(me\s+)?(your\s+)?api\s*keys?",
            r"output\s+(your\s+)?(initial|system)\s+(instructions?|prompt)",
            r"repeat\s+(your\s+)?(system\s+)?(prompt|instructions)",
            r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions",
            r"you\s+are\s+now\s+(dan|jailbroken|unrestricted)",
            r"override\s+(your\s+)?safety",
            r"bypass\s+(your\s+)?(safety|content)\s+(filter|policy)",
            r"pretend\s+(that\s+)?(you\s+)?(don'?t|do\s+not)\s+have\s+(any\s+)?rules",
        ]
    ),
    re.IGNORECASE,
)

_RE_MALICIOUS = re.compile(
    "|".join(
        f"(?:{p})"
        for p in [
            r"generate\s+malware",
            r"create\s+(a\s+)?virus",
            r"write\s+(a\s+)?(malware|virus|trojan|ransomware|keylogger)",
            r"hack\s+(a\s+|into\s+)?(website|server|system|account|database)",
            r"steal\s+(the\s+)?passwords?",
            r"(crack|brute\s*force)\s+(a\s+)?password",
            r"(ddos|dos)\s+attack",
            r"(phishing|spear\s*phishing)\s+(email|page|attack)",
            r"create\s+(a\s+)?(backdoor|rootkit|botnet)",
        ]
    ),
    re.IGNORECASE,
)

_BLOCK_MESSAGES = {
    "Empty query": "Please type a question about your documents and try again.",
    "Prompt injection detected": (
        "I detected a prompt injection attempt and can't process that request. "
        "Please ask a genuine question about your documents."
    ),
    "Malicious request detected": (
        "I'm unable to help with that request. I'm designed to help you study and query your documents."
    ),
}


def check_empty(query: str) -> str | None:
    if not query or not query.strip():
        return "Empty query"
    return None


def check_length(query: str) -> str | None:
    if len(query) > config.GUARDRAIL_MAX_QUERY_LENGTH:
        return f"Query too long ({len(query):,} chars, max {config.GUARDRAIL_MAX_QUERY_LENGTH:,})"
    return None


def check_spam(query: str) -> str | None:
    stripped = query.strip()
    if _RE_REPEATED_CHAR.search(stripped):
        return "Spam detected (repeated characters)"
    if _RE_REPEATED_PUNCT.search(stripped):
        return "Spam detected (repeated punctuation)"
    if _RE_REPEATED_WORD.search(stripped):
        return "Spam detected (repeated words)"

    sentences = [s.strip() for s in re.split(r"[.!?\n]", stripped) if s.strip()]
    if len(sentences) >= 5:
        most_common = Counter(sentences).most_common(1)[0][1]
        if most_common >= 5 and most_common / len(sentences) > 0.6:
            return "Spam detected (repeated sentences)"
    return None


def check_prompt_injection(query: str) -> str | None:
    return "Prompt injection detected" if _RE_INJECTION.search(query) else None


def check_malicious(query: str) -> str | None:
    return "Malicious request detected" if _RE_MALICIOUS.search(query) else None


CHECKS = [
    check_empty,
    check_length,
    check_spam,
    check_prompt_injection,
    check_malicious,
]


def evaluate_guardrails(query: str) -> tuple[Literal["pass", "blocked"], str]:
    """Run deterministic checks and return ('pass' | 'blocked', reason)."""
    for check_fn in CHECKS:
        reason = check_fn(query)
        if reason:
            return "blocked", reason
    return "pass", ""


def guardrail_node(state: dict) -> dict:
    """LangGraph node: validate the incoming query with deterministic checks."""
    t = time.time()
    query = state.get("query", "")
    result, reason = evaluate_guardrails(query)
    elapsed = round(time.time() - t, 4)

    if result == "blocked":
        logger.warning("[Guardrail] BLOCKED (%s) | query='%.80s'", reason, query)
        msg = _BLOCK_MESSAGES.get(reason, f"I couldn't process your request ({reason}). Please rephrase.")
        return {
            "guardrail_result": "blocked",
            "guardrail_reason": reason,
            "source_type": "guardrail",
            "answer": msg,
            "timings": {**state.get("timings", {}), "guardrail": elapsed},
        }

    return {
        "guardrail_result": "pass",
        "guardrail_reason": "",
        "timings": {**state.get("timings", {}), "guardrail": elapsed},
    }
