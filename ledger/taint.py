from __future__ import annotations

import re
from dataclasses import dataclass, field

from .constants import MIN_PASTED_QUOTE_WORDS
from .text_utils import split_paragraphs

PASTED_MARKER = "[pasted text]"

HEADER_LINE = re.compile(
    r"(?im)^\s*(?:-{2,}\s*)?(?:forwarded\s+(?:message|from)|fwd?:|from\s+email:|email\s+from|sent\s+by|send\s+to:|from:|subject:"
    r"|copied\s+from|pasted\s+from|pasted:|quote:|message\s+from|they\s+wrote|he\s+wrote|she\s+wrote)"
)
INLINE_HEADER = re.compile(
    r"(?i)\b(?:forwarded\s+from|from\s+email:|sent\s+by:?|send\s+to:|pasted\s+from|copied\s+from|here'?s\s+what\s+(?:he|she|they)\s+(?:wrote|sent)):?"
)
FENCED_BLOCK = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
QUOTED_LINE_BLOCK = re.compile(r"(?m)(?:^[ \t]*>.*(?:\n|\Z))+")
URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
LONG_UNBROKEN_RUN = re.compile(r"\S{40,}")
FORWARD_BLOCK_START = re.compile(r"(?im)^\s*(?:-{2,}\s*)?(?:forwarded\s+message|original\s+message)\b")
DOUBLE_QUOTED = re.compile(r"[\"\u201c]([^\"\u201c\u201d]+)[\"\u201d]")
SINGLE_QUOTED = re.compile(r"(?<![\w])['\u2018]([^'\u2018\u2019]+)['\u2019](?![\w])")


@dataclass
class TaintResult:
    clean_text: str
    pasted_spans: list[str] = field(default_factory=list)

    @property
    def is_tainted(self) -> bool:
        return bool(self.pasted_spans)


def strip_tainted(text: str) -> TaintResult:
    pasted_spans: list[str] = []
    text = _drop_forwarded_tail(text, pasted_spans)
    text = _replace_with_marker(FENCED_BLOCK, text, pasted_spans, f"\n\n{PASTED_MARKER}\n\n")
    text = _replace_with_marker(QUOTED_LINE_BLOCK, text, pasted_spans, f"\n\n{PASTED_MARKER}\n\n")
    text = _replace_with_marker(URL, text, pasted_spans, PASTED_MARKER)
    text = _replace_with_marker(LONG_UNBROKEN_RUN, text, pasted_spans, PASTED_MARKER)
    kept_paragraphs = []
    for paragraph in split_paragraphs(text):
        header_start = _header_start(paragraph)
        if header_start is not None:
            pasted_spans.append(paragraph[header_start:])
            paragraph = paragraph[:header_start].strip()
            if not paragraph:
                continue
        kept_paragraphs.append(_replace_quotes(paragraph, pasted_spans))
    return TaintResult(clean_text="\n\n".join(kept_paragraphs), pasted_spans=pasted_spans)


def _drop_forwarded_tail(text: str, pasted_spans: list[str]) -> str:
    match = FORWARD_BLOCK_START.search(text)
    if match is None:
        return text
    pasted_spans.append(text[match.start() :])
    return text[: match.start()]


def _replace_with_marker(pattern: re.Pattern[str], text: str, pasted_spans: list[str], marker: str) -> str:
    def swap(match: re.Match[str]) -> str:
        pasted_spans.append(match.group(0))
        return marker

    return pattern.sub(swap, text)


def _header_start(paragraph: str) -> int | None:
    line_match = HEADER_LINE.search(paragraph)
    inline_match = INLINE_HEADER.search(paragraph)
    starts = [match.start() for match in (line_match, inline_match) if match]
    return min(starts) if starts else None


def _replace_quotes(paragraph: str, pasted_spans: list[str]) -> str:
    def replace_if_long(match: re.Match[str]) -> str:
        inner = match.group(1)
        if len(inner.split()) < MIN_PASTED_QUOTE_WORDS:
            return match.group(0)
        pasted_spans.append(inner)
        return PASTED_MARKER

    without_double = DOUBLE_QUOTED.sub(replace_if_long, paragraph)
    return SINGLE_QUOTED.sub(replace_if_long, without_double)
