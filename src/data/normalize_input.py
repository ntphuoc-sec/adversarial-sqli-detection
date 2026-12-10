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
# Regex giữ private. Module khác muốn dùng tokenizer thì gọi `tokenize_sqlite`
# hoặc `is_sqlite_keyword` ở dưới, không import _SQLITE_TOKEN / _KEYWORDS.
_SQLITE_TOKEN = re.compile(
    r"(?P<quoted>'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`|\[[^\]]*\])"
    r"|(?P<comment>--[^\n]*|/\*[\s\S]*?\*/)"
    r"|(?P<unclosed>['\"`\[]|/\*)"
    r"|(?P<word>[\w$]+)"
    r"|(?P<space>[ \t\r\n\f]+)"
    r"|(?P<other>[\s\S])"
)
NORMALIZATION_ACTIONS = ("url_decode", "remove_comments", "normalize_case", "normalize_whitespace")


def tokenize_sqlite(text: str) -> list[tuple[str, str]]:
    """Public tokenizer for SQLite-flavoured input.

    Trả về list (kind, text), kind ∈ {quoted, comment, unclosed, word, space, other}.
    Dùng hàm này thay vì copy regex để khi tokenizer mở rộng (thêm kiểu quote,
    thêm kiểu comment...) thì mọi consumer hưởng cùng thay đổi.
    """
    return [(match.lastgroup, match.group()) for match in _SQLITE_TOKEN.finditer(text)]


def is_sqlite_keyword(word: str) -> bool:
    """Public predicate. Danh sách keyword vẫn nằm trong module này."""
    return word.lower() in _KEYWORDS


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


def _collapse_spaces(tokens: list[tuple[str, str]]) -> str:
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
    return "".join(parts)


def normalize_action(
    payload: str, action: str, *, url_encoded: bool = False, sqlite_text: bool = False,
) -> tuple[str, NormalizationStep]:
    """Apply one normalization to text with explicitly known context."""
    if action not in NORMALIZATION_ACTIONS:
        raise ValueError(f"Unknown normalization action: {action}")

    candidate = None
    if action == "url_decode":
        if url_encoded:
            candidate = _decode_url(payload)
    elif sqlite_text:
        tokens = tokenize_sqlite(payload)
        if all(kind != "unclosed" for kind, _ in tokens):
            if action == "remove_comments":
                candidate = "".join(" " if kind == "comment" else text for kind, text in tokens)
            elif action == "normalize_case":
                candidate = "".join(
                    text.lower() if kind == "word" and is_sqlite_keyword(text) else text
                    for kind, text in tokens
                )
            else:
                candidate = _collapse_spaces(tokens)

    if candidate is None:
        return payload, NormalizationStep(action, "skipped")
    status = "changed" if candidate != payload else "unchanged"
    return candidate, NormalizationStep(action, status)


def normalize_for_detection(
    payload: str, label: int, *, url_encoded: bool = False, sqlite_text: bool = False,
) -> NormalizedSample:
    """Use explicit URL/SQLite context supplied by the caller; keep source data intact."""
    current, decode_step = normalize_action(payload, "url_decode", url_encoded=url_encoded)
    steps = [decode_step]
    can_normalize_sqlite = sqlite_text and (not url_encoded or decode_step.status != "skipped")
    for action in NORMALIZATION_ACTIONS[1:]:
        current, step = normalize_action(current, action, sqlite_text=can_normalize_sqlite)
        steps.append(step)
    return NormalizedSample(payload, label, current, tuple(steps))