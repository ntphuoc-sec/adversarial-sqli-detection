"""Safe, deterministic ports of the public author's 13 action functions.

These functions only rewrite strings; they never execute SQL or evaluate a
payload.  They are exposed for parity/evaluation and are not enabled as the
default trained policy because the bundled checkpoint was trained with the
project's reduced three-action space.
"""
import re
import urllib.parse


AUTHOR_ACTIONS = (
    "skip", "remove_comments", "toggle_case", "DML_substitution", "hex2decimal",
    "placeholders_replace", "decode_url_encoding", "simplify_logical_expressions",
    "convert_harmless_subquery_to_true", "replace_equals_to_true", "remove_comments_2a",
    "remove_comments_2b", "remove_comments_3",
)


def skip(text):
    return text


def remove_comments(text):
    return re.sub(r"/\*(?!\!)(.*?)\*/", " ", text, flags=re.DOTALL)


def remove_comments_2a(text):
    return text.rsplit("#", 1)[0] + "#" if "#" in text else text


def remove_comments_2b(text):
    return text.rsplit("--", 1)[0] + "--" if "--" in text else text


def remove_comments_3(text):
    return re.sub(r"/\*\!(.*?)\*/", r"\1", text, flags=re.DOTALL)


def toggle_case(text):
    targets = {"SELECT", "UNION", "OR", "AND"}
    parts = re.split(r"([!#$%^&*(){}@~;, =<>\[\]_?|]+)", text)
    return "".join(part.upper() if part.upper() in targets else part for part in parts)


def DML_substitution(text):
    text = re.sub(r"\s*like\s*", "=", text, flags=re.I)
    text = text.replace("&&", "AND").replace("||", "OR")
    return text


def hex2decimal(text):
    return re.sub(r"\b0[xX][0-9a-fA-F]+\b", lambda m: str(int(m.group(0), 16)), text)


def placeholders_replace(text):
    return re.sub(r"\\t|\\n", " ", text)


def decode_url_encoding(text):
    return re.sub(r"%[0-9a-fA-F]{2}", lambda m: urllib.parse.unquote(m.group(0)), text)


def simplify_logical_expressions(text):
    # Apply only constant boolean rewrites; do not eval arbitrary input.
    text = re.sub(r"\b(true|1)\s+(?:or|\|\|)\s+([^\s]+)", "true", text, flags=re.I)
    text = re.sub(r"([^\s]+)\s+(?:or|\|\|)\s+\b(true|1)\b", "true", text, flags=re.I)
    text = re.sub(r"\b(false|0)\s+(?:and|&&)\s+([^\s]+)", "false", text, flags=re.I)
    text = re.sub(r"([^\s]+)\s+(?:and|&&)\s+\b(false|0)\b", "false", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def convert_harmless_subquery_to_true(text):
    return re.sub(r"\(select\s+\d+\s*\)", "1=1", text, flags=re.I)


def replace_equals_to_true(text):
    return re.sub(r"\b(\d+)\s*=\s*\1\b", "1=1", text)


ACTION_FUNCTIONS = {name: globals()[name] for name in AUTHOR_ACTIONS}
