from __future__ import annotations

import hashlib
import re

from .constants import REDACTED_MARKER
from .store import LedgerStore
from .text_utils import STOP_WORDS, split_sentences

WORD = re.compile(r"[A-Za-z0-9']+")
MIN_WORD_CHARS = 3
MIN_PHRASE_WORDS = 3


def register_forgotten(store: LedgerStore, terms: set[str], name_terms: set[str], texts: list[str]) -> int:
    salt = store.scrub_salt()
    digests: set[tuple[str, int]] = set()
    for term in terms | name_terms:
        words = _words(term)
        if words and any(len(word) >= MIN_WORD_CHARS for word in words):
            digests.add((_digest(salt, words), len(words)))
    for name in name_terms:
        digests.update(_single_word_digests(salt, name))
    for text in texts:
        for sentence in [text, *split_sentences(text)]:
            words = _words(sentence)
            if len(words) >= MIN_PHRASE_WORDS:
                digests.add((_digest(salt, words), len(words)))
    store.add_scrub_digests(digests)
    return len(digests)


def scrub_text(store: LedgerStore, text: str) -> str:
    by_length = store.scrub_digests_by_length()
    if not by_length or not text:
        return text
    salt = store.scrub_salt()
    matches = list(WORD.finditer(text))
    words = [match.group(0).lower() for match in matches]
    spans: list[tuple[int, int]] = []
    for length, digests in by_length.items():
        for start in range(len(words) - length + 1):
            if _digest(salt, words[start : start + length]) in digests:
                spans.append((matches[start].start(), matches[start + length - 1].end()))
    return _replace_spans(text, spans)


def find_forgotten(store: LedgerStore, value: object) -> bool:
    if isinstance(value, str):
        return scrub_text(store, value) != value
    if isinstance(value, dict):
        return any(find_forgotten(store, key) or find_forgotten(store, item) for key, item in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(find_forgotten(store, item) for item in value)
    return False


def _replace_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    pieces: list[str] = []
    cursor = 0
    for start, end in merged:
        pieces.append(text[cursor:start])
        pieces.append(REDACTED_MARKER)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _single_word_digests(salt: str, name: str) -> set[tuple[str, int]]:
    return {
        (_digest(salt, [word]), 1) for word in _words(name) if len(word) >= MIN_WORD_CHARS and word not in STOP_WORDS
    }


def _words(text: str) -> list[str]:
    return [word.lower() for word in WORD.findall(text)]


def topic_digests(store: LedgerStore, stems: set[str]) -> list[str]:
    salt = store.scrub_salt()
    return sorted(_digest(salt, [f"topic:{word}"]) for word in stems)


def _digest(salt: str, words: list[str]) -> str:
    return hashlib.sha256(f"{salt}|{' '.join(words)}".encode()).hexdigest()
