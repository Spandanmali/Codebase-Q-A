"""Deterministic routing for greetings, overview requests, and repository questions."""

from __future__ import annotations

import re
from typing import Literal

from config import load_settings

QuestionRoute = Literal["greeting", "overview", "off_topic", "repo_question"]

_GREETING_PATTERNS = (
    re.compile(r"(?:hi|hello|hey)(?: there| everyone| all)?"),
    re.compile(r"good (?:morning|afternoon|evening)(?: there| everyone| all)?"),
    re.compile(r"(?:thanks|thank you)(?: (?:a lot|so much|very much))?"),
    re.compile(r"(?:bye|goodbye)(?: (?:for now|everyone|all))?"),
    re.compile(r"how are you(?: doing| today)?"),
    re.compile(r"(?:hi|hello|hey)(?: there)? how are you(?: doing)?"),
    re.compile(r"good (?:morning|afternoon|evening) how are you(?: doing)?"),
)
_OVERVIEW_PATTERNS = (
    re.compile(r"\b(?:summarize|summary of|overview)\b"),
    re.compile(
        r"\bwhat is\b.{0,100}\b(?:project|repo|repository|app|application)\b"
    ),
    re.compile(
        r"\bwhat does\b.{0,60}\b(?:project|repo|repository|app|application)\b.{0,30}\bdo\b"
    ),
    re.compile(r"\bwhat can it do\b"),
    re.compile(
        r"\b(?:explain|describe)\b.{0,60}\b(?:this|the|our|my)\s+"
        r"(?:repo|repository|project|app|application)\b"
    ),
    re.compile(
        r"\btell me about\b.{0,60}\b(?:this|the|our|my)\s+"
        r"(?:repo|repository|project|app|application)\b"
    ),
)
_CODE_LIKE_TOKEN = re.compile(
    r"`[^`\n]+`"
    r"|(?<!\w)[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+(?!\w)"
    r"|(?<!\w)[A-Za-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*(?!\w)"
    r"|(?<![\w./\\-])[\w.-]+\.[A-Za-z0-9][\w-]*"
)
_REPOSITORY_REFERENCE_PATTERNS = (
    re.compile(r"\bthis\b", re.IGNORECASE),
    re.compile(r"\bthat\s+one\b", re.IGNORECASE),
    re.compile(
        r"\b(?:its|it|repo|repository|project|app|application|code|codebase|"
        r"file|files|function|class|module|readme|we|our)\b",
        re.IGNORECASE,
    ),
)
_CHIT_CHAT_PATTERNS = (
    re.compile(r"\b(?:weather|forecast)\b", re.IGNORECASE),
    re.compile(r"\bjoke\b", re.IGNORECASE),
    re.compile(r"\brecipe\b", re.IGNORECASE),
    re.compile(
        r"\b(?:football|cricket|sports?)\b.{0,40}\bscore(?:s)?\b"
        r"|\bscore(?:s)?\b.{0,40}\b(?:football|cricket|sports?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bstock\s+price\b", re.IGNORECASE),
    re.compile(r"\bhoroscope\b", re.IGNORECASE),
    re.compile(
        r"\b(?:recommend(?:ation)?s?\b.{0,60}\b(?:movies?|films?|songs?|books?)\b"
        r"|(?:movies?|films?|songs?|books?)\b.{0,60}\brecommend(?:ation)?s?\b)",
        re.IGNORECASE,
    ),
    re.compile(r"\bpoem\b", re.IGNORECASE),
    re.compile(r"\btranslate\b", re.IGNORECASE),
    re.compile(r"\bcapital\s+of\b", re.IGNORECASE),
    re.compile(r"\bpresident\b", re.IGNORECASE),
    re.compile(r"\bprime\s+minister\b", re.IGNORECASE),
    re.compile(r"\bhow\s+are\s+you\b", re.IGNORECASE),
    re.compile(r"\bwhat(?:\s+is|'s)\s+love\b", re.IGNORECASE),
    re.compile(r"\btell\s+me\s+about\s+cats\b", re.IGNORECASE),
)


def _repository_name_reference_patterns(
    repository_name: str | None,
) -> tuple[re.Pattern[str], ...]:
    if not repository_name:
        return ()

    name = re.split(r"[/\\]", repository_name)[-1]
    name = re.sub(r"\.git$", "", name, flags=re.IGNORECASE)
    spaced_name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    spaced_name = re.sub(r"[^a-zA-Z0-9]+", " ", spaced_name).strip()
    compact_name = re.sub(r"[^a-zA-Z0-9]+", "", name)
    return tuple(
        re.compile(rf"\b{re.escape(variant)}\b", re.IGNORECASE)
        for variant in {name, spaced_name, compact_name}
        if variant
    )


def _has_repository_reference(
    question: str, repository_name: str | None
) -> bool:
    patterns = (
        *_REPOSITORY_REFERENCE_PATTERNS,
        *_repository_name_reference_patterns(repository_name),
    )
    return any(pattern.search(question) for pattern in patterns)


def _repository_overview_patterns(repository_name: str | None) -> tuple[re.Pattern[str], ...]:
    if not repository_name:
        return ()

    name = re.split(r"[/\\]", repository_name)[-1]
    name = re.sub(r"\.git$", "", name, flags=re.IGNORECASE)
    spaced_name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    spaced_name = re.sub(r"[^a-zA-Z0-9]+", " ", spaced_name).strip()
    compact_name = re.sub(r"[^a-zA-Z0-9]+", "", name)
    name_variants = {name, spaced_name, compact_name}
    prefixes = (
        r"what is",
        r"what's",
        r"tell me about",
        r"explain",
        r"what does",
    )
    patterns = []
    for prefix in prefixes:
        for variant in name_variants:
            if not variant:
                continue
            suffix = r"\s+do" if prefix == "what does" else ""
            patterns.append(
                re.compile(
                    rf"^\s*{prefix}\s+{re.escape(variant)}{suffix}\s*\??\s*$",
                    re.IGNORECASE,
                )
            )
    return tuple(patterns)


def classify_question(
    question: str,
    best_distance: float | None,
    off_topic_distance: float | None = None,
    *,
    repository_name: str | None = None,
) -> QuestionRoute:
    """Classify a question, using cosine distance only for non-code off-topic checks."""
    normalized = re.sub(r"[^\w]+", " ", question.casefold()).strip()
    words = normalized.split()
    if len(words) <= 6 and any(
        pattern.fullmatch(normalized) for pattern in _GREETING_PATTERNS
    ):
        return "greeting"

    if any(
        pattern.fullmatch(question)
        for pattern in _repository_overview_patterns(repository_name)
    ):
        return "overview"

    overview_text = re.sub(r"[^\w]+", " ", question.casefold()).strip()
    if any(pattern.search(overview_text) for pattern in _OVERVIEW_PATTERNS):
        return "overview"

    if off_topic_distance is None:
        off_topic_distance = load_settings().off_topic_distance
    has_code_like_token = _CODE_LIKE_TOKEN.search(question) is not None
    has_repository_reference = _has_repository_reference(question, repository_name)
    if not has_code_like_token and not has_repository_reference and (
        any(pattern.search(question) for pattern in _CHIT_CHAT_PATTERNS)
        or (best_distance is not None and best_distance > off_topic_distance)
    ):
        return "off_topic"
    return "repo_question"
