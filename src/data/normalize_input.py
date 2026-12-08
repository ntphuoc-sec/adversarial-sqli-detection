"""Normalize existing text for offline detection and retain its dataset label."""

from dataclasses import dataclass
import re
from typing import Optional
from urllib.parse import unquote


_INVALID_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")
_KEYWORDS = {
    "and", "case", "else", "end", "from", "group", "having", "in", "is", "join",
    "not", "null", "on", "or", "select", "then", "union", "when", "where",
}
_SQLITE_TOKEN = re.compile(
    r"(?P<quoted>'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`|\[[^\]]*\])"
    r"|(?P<comment>--[^\n]*|/\*[\s\S]*?\*/)"
    r"|(?P<unclosed>['\"`\[]|/\*)"
    r"|(?P<word>[\w$]+)"
    r"|(?P<space>[ \t\r\n\f]+)"
    r"|(?P<other>[\s\S])"
)


@dataclass(frozen=True)
class NormalizationStep:
    action: str
    status: str


@dataclass(frozen=True)
class NormalizedSample:
    payload: str
    label: int
    normalized_payload: str
    steps: tuple[NormalizationStep, ...]


def _decode_url(payload: str) -> Optional[str]:
    if _INVALID_ESCAPE.search(payload):
        return None
    try:
        return unquote(payload, errors="strict")
    except UnicodeError:
        return None


def normalize_for_detection(
    payload: str, label: int, *, url_encoded: bool = False, sqlite_text: bool = False,
) -> NormalizedSample:
    """Use explicit URL/SQLite context supplied by the caller; keep source data intact."""
    names = ("url_decode", "remove_comments", "normalize_case", "normalize_whitespace")
    steps = []
    current = payload

    def apply(action: str, candidate: Optional[str]) -> None:
        nonlocal current
        if candidate is None:
            steps.append(NormalizationStep(action, "skipped"))
            return
        steps.append(NormalizationStep(action, "changed" if candidate != current else "unchanged"))
        current = candidate

    decoded = _decode_url(payload) if url_encoded else None
    apply(names[0], decoded)
    if not sqlite_text or (url_encoded and decoded is None):
        steps.extend(NormalizationStep(name, "skipped") for name in names[1:])
        return NormalizedSample(payload, label, current, tuple(steps))

    tokens = [(match.lastgroup, match.group()) for match in _SQLITE_TOKEN.finditer(current)]
    if any(kind == "unclosed" for kind, _ in tokens):
        steps.extend(NormalizationStep(name, "skipped") for name in names[1:])
        return NormalizedSample(payload, label, current, tuple(steps))

    tokens = [("space", " ") if kind == "comment" else (kind, text) for kind, text in tokens]
    apply(names[1], "".join(text for _, text in tokens))
    tokens = [
        (kind, text.lower() if kind == "word" and text.lower() in _KEYWORDS else text)
        for kind, text in tokens
    ]
    apply(names[2], "".join(text for _, text in tokens))
    parts = []
    pending_space = False
    for kind, text in tokens:
        if kind == "space":
            pending_space = bool(parts)
        else:
            if pending_space:
                parts.append(" ")
            parts.append(text)
            pending_space = False
    apply(names[3], "".join(parts))
    return NormalizedSample(payload, label, current, tuple(steps))
