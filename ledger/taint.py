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
