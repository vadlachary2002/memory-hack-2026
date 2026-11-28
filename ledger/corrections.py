from __future__ import annotations

import re

from .text_utils import split_paragraphs, split_sentences

CORRECTION_START = re.compile(
    r"(?i)^\W*(?:sorry|oops|my\s+bad|correction|no\s+wait|wait\s+no|i\s+meant|i\s+mean|actually\s+i\s+meant|maaf\s+karo|mera\s+matlab|"
    r"माफ\s*करना|मेरा\s*मतलब)"
)
MIN_WORDS_IN_CORRECTION = 3


def apply_corrections(text: str) -> str:
    return "\n\n".join(_corrected(paragraph) for paragraph in split_paragraphs(text)) if text.strip() else text


def _corrected(paragraph: str) -> str:
    sentences = split_sentences(paragraph)
    kept: list[str] = []
    for sentence in sentences:
        if kept and _is_correction(sentence) and not _is_correction(kept[-1]):
            kept.pop()
        kept.append(sentence)
    return " ".join(kept)


def _is_correction(sentence: str) -> bool:
    return bool(CORRECTION_START.match(sentence)) and len(sentence.split()) >= MIN_WORDS_IN_CORRECTION
