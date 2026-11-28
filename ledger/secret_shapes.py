from __future__ import annotations

import re

SECRET_PATTERNS = (
    re.compile(r"\b(?:sk|pk|rk|ghp|gho|xox[a-z]|AKIA)[-_]?[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\b(?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])[A-Za-z0-9_\-]{24,}\b"),
    re.compile(r"\b\d{9,19}\b"),
    re.compile(r"\b(?:\d{4}[ -]){3}\d{3,4}\b"),
    re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
)


def secret_tokens(text: str) -> set[str]:
    return {match.group(0) for pattern in SECRET_PATTERNS for match in pattern.finditer(text)}
