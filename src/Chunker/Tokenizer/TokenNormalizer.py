"""Shared token normalization used by indexing and search."""

import re
from typing import List


_CAMEL_PARTS = re.compile(
    r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+"
)
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_\-.]+")


def normalize_identifier(identifier: str) -> List[str]:
    """Return a normalized identifier and its component tokens."""
    value = identifier.strip().lower()
    if not value:
        return []

    result = [value]
    for part in re.split(r"[_\-.]+", identifier):
        if not part:
            continue
        result.append(part.lower())
        result.extend(piece.lower() for piece in _CAMEL_PARTS.findall(part))

    unique: List[str] = []
    seen: set[str] = set()
    for token in result:
        if token and token not in seen:
            unique.append(token)
            seen.add(token)
    return unique


def tokenize_text(source: str) -> List[str]:
    """Tokenize text using the normalization shared by indexing and queries."""
    result: List[str] = []
    for raw in _TOKEN_PATTERN.findall(source):
        result.extend(normalize_identifier(raw))
    return result


def tokenize_range(source: str, start: int, end: int) -> List[str]:
    """Tokenize a source range while retaining tokens crossing its edges."""
    if end <= 0 or start >= end or start >= len(source):
        return []

    range_start = max(start, 0)
    range_end = min(end, len(source))
    scan_start = range_start
    while scan_start > 0 and _is_token_character(source[scan_start - 1]):
        scan_start -= 1
    scan_end = range_end
    while scan_end < len(source) and _is_token_character(source[scan_end]):
        scan_end += 1

    result: List[str] = []
    for match in _TOKEN_PATTERN.finditer(source, scan_start, scan_end):
        if match.start() >= range_end:
            break
        if match.end() > range_start:
            result.extend(normalize_identifier(match.group()))
    return result


def _is_token_character(character: str) -> bool:
    """Return whether a character can be part of a normalized token."""
    return character.isascii() and (
        character.isalnum() or character in "_-."
    )


def add_context_tokens(
        tokens: List[str], filename: str, kind: str,
        language: str = "python",
        structural_names: List[str] | None = None) -> List[str]:
    """Add filename and source-kind tokens to a chunk token list."""
    result = list(tokens)
    seen = set(result)
    context = [*tokenize_text(filename), language, "code"]
    if kind == "class":
        context.append("class")
    elif kind == "function":
        context.append("function")
    elif kind == "module":
        context.append("module")
    if structural_names is not None:
        for name in structural_names:
            context.extend(tokenize_text(name))
    for token in context:
        if token not in seen:
            result.append(token)
            seen.add(token)
    return result
