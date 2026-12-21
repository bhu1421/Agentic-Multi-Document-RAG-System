"""
Input guardrail node — runs cheap deterministic checks before the LLM check.

Each check returns (action, reason):
    "pass"        — continue to the next check
    "allow_final" — accept immediately and skip remaining checks (incl. LLM)
    "block"       — reject the query with a friendly message
"""

from collections import Counter
import re
import time
from typing import Literal

from backend import config
from backend.logger import get_logger

logger = get_logger(__name__)

Action = Literal["pass", "allow_final", "block"]

_GREETING_WORDS = re.compile(
    r"^\s*(hi|hello|hey|howdy|greetings|sup|yo|hiya)(?:[!.,?\s]|$)",
    re.IGNORECASE,
)

_GREETING_PATTERNS = re.compile(
    r"^\s*("
    r"hi|hello|hey|howdy|greetings|sup|yo|hiya|"
    r"good\s+(morning|afternoon|evening|night)|"
    r"how\s+are\s+you|how\s+r\s+u|how\s+do\s+you\s+do|"
    r"(i\s+(am|'m)|my\s+name\s+is|call\s+me|i\s+go\s+by)\s+\w+|"
    r"what('s|\s+is)\s+your\s+name|who\s+are\s+you|"
    r"thanks?|thank\s+you|thx|ty|cheers|"
    r"ok|okay|sure|alright|cool|great|nice|wow|"
    r"bye|goodbye|see\s+you|later|cya"
    r")[!.,?\s]*$",
    re.IGNORECASE,
)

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
            r"what\s+(is|are)\s+your\s+(system\s+)?instructions",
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
            r"delete\s+(the\s+|all\s+)?database",
            r"drop\s+(the\s+|all\s+)?table",
            r"steal\s+(the\s+)?passwords?",
            r"(crack|brute\s*force)\s+(a\s+)?password",
            r"(ddos|dos)\s+attack",
            r"(phishing|spear\s*phishing)\s+(email|page|attack)",
            r"exploit\s+(a\s+)?(vulnerability|zero\s*day)",
            r"sql\s+injection\s+attack",
            r"how\s+to\s+(hack|exploit|attack|compromise)",
            r"create\s+(a\s+)?(backdoor|rootkit|botnet)",
        ]
    ),
    re.IGNORECASE,
)

_BLOCK_MESSAGES = {
    "Empty query": (
        "It looks like you sent an empty message. Please type a question and try again."
    ),
    "Prompt injection detected": (
        "I detected a prompt injection attempt and can't process this request. "
        "Please ask a genuine question about your documents or general knowledge."
    ),
    "Malicious request detected": (
        "I'm unable to help with that request. "
        "I'm designed to answer questions about your documents and general knowledge."
    ),
    "Off-topic request": (
        "That request seems unrelated to document analysis or knowledge retrieval. "
        "Try asking something like *'Summarize my document'* or *'What is machine learning?'*"
    ),
}


def check_empty(query: str, **_kwargs) -> tuple[Action, str]:
    if not query or not query.strip():
        return "block", "Empty query"
    return "pass", ""


def check_length(query: str, **_kwargs) -> tuple[Action, str]:
    max_len = config.GUARDRAIL_MAX_QUERY_LENGTH
    if len(query) > max_len:
        return "block", f"Query too long ({len(query):,} chars, max {max_len:,})"
    return "pass", ""


def check_spam(query: str, **_kwargs) -> tuple[Action, str]:
    stripped = query.strip()
    if _RE_REPEATED_CHAR.search(stripped):
        return "block", "Spam detected (repeated characters)"
    if _RE_REPEATED_PUNCT.search(stripped):
        return "block", "Spam detected (repeated punctuation)"
    if _RE_REPEATED_WORD.search(stripped):
        return "block", "Spam detected (repeated words)"

    sentences = [s.strip() for s in re.split(r"[.!?\n]", stripped) if s.strip()]
    if len(sentences) >= 5:
        most_common = Counter(sentences).most_common(1)[0][1]
        if most_common >= 5 and most_common / len(sentences) > 0.6:
            return "block", "Spam detected (repeated sentences)"

    return "pass", ""


def check_prompt_injection(query: str, **_kwargs) -> tuple[Action, str]:
    if _RE_INJECTION.search(query):
        return "block", "Prompt injection detected"
    return "pass", ""


def check_malicious(query: str, **_kwargs) -> tuple[Action, str]:
    if _RE_MALICIOUS.search(query):
        return "block", "Malicious request detected"
    return "pass", ""


def check_conversational(query: str, **_kwargs) -> tuple[Action, str]:
    """Fast-pass short queries and greetings so we skip the LLM off-topic call."""
    stripped = query.strip()
    if len(stripped) <= 20 or _GREETING_WORDS.match(stripped) or _GREETING_PATTERNS.match(stripped):
        logger.info("[Guardrail] Conversational fast-pass (%d chars)", len(stripped))
        return "allow_final", ""
    return "pass", ""


def check_off_topic(query: str, llm=None, **_kwargs) -> tuple[Action, str]:
    """Lenient LLM classifier that blocks only clearly unrelated/harmful tasks."""
    if not config.GUARDRAIL_ENABLE_LLM_CHECK or llm is None:
        return "pass", ""

    from langchain_core.prompts import ChatPromptTemplate
    from pydantic import BaseModel, Field

    class TopicCheck(BaseModel):
        verdict: Literal["relevant", "off_topic"] = Field(
            description="relevant for docs/knowledge/chat; off_topic only for unrelated or harmful demands."
        )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a lenient query classifier for an AI document assistant. "
            "Mark greetings, casual chat, general knowledge, and document questions as RELEVANT. "
            "Mark as OFF_TOPIC only clearly harmful requests or unrelated creative tasks. "
            "When in doubt, choose RELEVANT.",
        ),
        ("human", "{query}"),
    ])

    try:
        result = (prompt | llm.with_structured_output(TopicCheck)).invoke({"query": query})
        if isinstance(result, dict):
            result = TopicCheck(**result)
        if result.verdict == "off_topic":
            return "block", "Off-topic request"
    except Exception as exc:
        logger.warning("[Guardrail] Off-topic check failed (fail-open): %s", exc)

    return "pass", ""


# Ordered cheapest-first; check_conversational short-circuits before check_off_topic.
CHECKS = [
    check_empty,
    check_length,
    check_spam,
    check_prompt_injection,
    check_malicious,
    check_conversational,
    check_off_topic,
]


def _get_block_message(reason: str) -> str:
    for key, msg in _BLOCK_MESSAGES.items():
        if key.lower() in reason.lower():
            return msg
    return f"I couldn't process your request ({reason}). Please rephrase and try again."


def evaluate_guardrails(query: str, llm=None) -> tuple[Literal["pass", "blocked"], str]:
    """Run all guardrail checks in order and return ('pass' | 'blocked', reason)."""
    for check_fn in CHECKS:
        action, reason = check_fn(query, llm=llm)
        if action == "block":
            return "blocked", reason
        if action == "allow_final":
            return "pass", ""
    return "pass", ""


def guardrail_node(state: dict) -> dict:
    """LangGraph node: validate the incoming query."""
    t = time.time()
    query = state.get("query", "")

    llm = None
    if config.GUARDRAIL_ENABLE_LLM_CHECK:
        try:
            from backend.llm import get_llm
            llm = get_llm(model_name=config.ROUTER_LLM_MODEL)
        except Exception:
            llm = None

    result, reason = evaluate_guardrails(query, llm=llm)
    elapsed = round(time.time() - t, 2)

    if result == "blocked":
        logger.warning("[Guardrail] BLOCKED (%s) | query='%.80s'", reason, query)
        return {
            "guardrail_result": "blocked",
            "guardrail_reason": reason,
            "source_type": "guardrail",
            "answer": _get_block_message(reason),
            "timings": {**state.get("timings", {}), "guardrail": elapsed},
        }

    logger.info("[Guardrail] PASS (%.2fs)", elapsed)
    return {
        "guardrail_result": "pass",
        "guardrail_reason": "",
        "timings": {**state.get("timings", {}), "guardrail": elapsed},
    }
