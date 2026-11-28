from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass

from .constants import USER_ENTITY_ID
from .store import LedgerStore
from .text_utils import content_tokens, split_paragraphs, split_sentences, stem

NAME = r"[A-Z]\w*"
NAME_LIST = rf"{NAME}(?:(?:\s*,\s*|\s+and\s+){NAME})*"
PRIVATE_PHRASES = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bkeep\b[^.!?\n]{0,60}?\b(?:between\s+(?:us|you\s+and\s+me)|private|confidential|secret|to\s+yourself|under\s+wraps)\b",
        r"\bbetween\s+(?:you\s+and\s+me|us)\b",
        r"\boff\s+the\s+record\b",
        r"\b(?:don'?t|do\s+not)\s+(?:tell|mention|share|say)\b[^.!?\n]{0,40}?\b(?:anyone|anybody|a\s+soul|no\s*one|nobody)\b",
        r"\b(?:this|that|it)\s+(?:is|stays|has\s+to\s+stay|must\s+stay)\s+(?:strictly\s+)?(?:confidential|private|a\s+secret)\b",
    )
)
AUDIENCE = re.compile(
    rf"(?i:\bbetween\s+(?:us|you\s+and\s+me)\s+and|\bonly\s+(?:share\s+(?:it\s+|this\s+|that\s+)?with|tell|let)|\bexcept(?:\s+for)?)\s+(?P<names>{NAME_LIST})"
)
LIFT_TO_WHO = re.compile(
    rf"(?i:\byou\s+(?:can|may)\s+(?:now\s+)?(?:tell|share\s+(?:it\s+|this\s+|that\s+)?with|let))\s+(?P<who>(?i:anyone|anybody|everyone)|{NAME_LIST})"
)
LIFT_GENERAL = re.compile(
    r"\b(?:no\s+longer\s+(?:a\s+)?(?:secret|private|confidential)|not\s+(?:a\s+)?(?:secret|private|confidential)\s+any\s?more"
    r"|(?:it'?s|that'?s)\s+(?:fine|ok|okay)\s+to\s+(?:share|tell|mention)"
    r"|no\s+need\s+to\s+keep\b[^.!?\n]{0,30}(?:between\s+us|private|secret|confidential))",
    re.IGNORECASE,
)
EVERYONE_WORDS = frozenset({"anyone", "anybody", "everyone"})
FILLER_WORDS = frozenset(
    """keep tell share mention between private confidential secret yourself wraps record anyone anybody everyone nobody soul please
    quiet strictly completely hold actually anymore longer fine okay need anyway thing stuff say let""".split()
)
FILLER_STEMS = frozenset(stem(word) for word in FILLER_WORDS)
SELF_ADDRESSES = frozenset({"me", "myself", "self", "user"})
MAX_TOPIC_TOKENS_FOR_DROP = 2
MIN_SHARED_TOKENS = 2
NAME_SPLIT = re.compile(r"[^a-z0-9]+")
CAPITALISED_WORD = re.compile(r"[A-Za-z][\w'-]*")


def name_tokens(text: str) -> set[str]:
    return {token for token in NAME_SPLIT.split(text.lower()) if token}


def fact_tokens(text: str) -> set[str]:
    return {stem(token) for token in content_tokens(text) if "'" not in token}


@dataclass(frozen=True)
class Marker:
    is_lift: bool
    audience: tuple[str, ...]
    topic: frozenset[str]
    preceding_tokens: frozenset[str]
    drops_sentence: bool


@dataclass(frozen=True)
class Scan:
    clean_text: str
    markers: tuple[Marker, ...]


@dataclass(frozen=True)
class PrivateFact:
    tokens: frozenset[str]
    proper: frozenset[str]
    share_with: frozenset[str]

    @classmethod
    def build(cls, object_text: str, share_with: Iterable[str]) -> PrivateFact:
        tokens = fact_tokens(object_text)
        words = CAPITALISED_WORD.findall(object_text)
        first_is_sentence_start = len(words) > 1
        proper = {
            stem(word.lower())
            for index, word in enumerate(words)
            if word[0].isupper() and not (index == 0 and first_is_sentence_start)
        } & tokens
        shared: set[str] = set()
        for name in share_with:
            shared |= name_tokens(name)
        return cls(frozenset(tokens), frozenset(proper), frozenset(shared))

    def appears_in(self, text_tokens: set[str]) -> bool:
        if self.proper & text_tokens:
            return True
        needed = min(MIN_SHARED_TOKENS, len(self.tokens))
        return needed > 0 and len(self.tokens & text_tokens) >= needed


def private_facts(store: LedgerStore) -> list[PrivateFact]:
    return [
        PrivateFact.build(row["object_text"], json.loads(row["share_with_json"]))
        for row in store.live_facts()
        if row["confidential"]
    ]


def user_name_tokens(store: LedgerStore) -> frozenset[str]:
    entity = store.get_entity(USER_ENTITY_ID)
    names = [entity["canonical_name"], *json.loads(entity["aliases_json"])] if entity else []
    tokens: set[str] = set(SELF_ADDRESSES)
    for name in names:
        tokens |= name_tokens(name)
    return frozenset(tokens)


def is_hidden_from(fact: sqlite3.Row, audience: set[str] | frozenset[str]) -> bool:
    if not fact["confidential"]:
        return False
    shared: set[str] = set()
    for name in json.loads(fact["share_with_json"]):
        shared |= name_tokens(name)
    return not (shared & audience)


class ConfidentialityEngine:
    def __init__(self, store: LedgerStore | None) -> None:
        self.store = store

    def scan(self, text: str) -> Scan:
        sentences = [sentence for paragraph in split_paragraphs(text) for sentence in split_sentences(paragraph)]
        markers: list[Marker] = []
        clean_text = text
        for index, sentence in enumerate(sentences):
            marker = _marker_for(sentence, sentences[index - 1] if index else "")
            if marker is None:
                continue
            markers.append(marker)
            if marker.drops_sentence:
                clean_text = re.sub(re.escape(sentence) + r"\s*", "", clean_text, count=1)
        return Scan(clean_text.strip() if markers else text, tuple(markers))

    def apply(self, scanned: Scan, turn_id: int) -> None:
        for marker in scanned.markers:
            for fact in self._scoped_facts(marker, turn_id):
                self._update(fact, marker)

    def _scoped_facts(self, marker: Marker, turn_id: int) -> list[sqlite3.Row]:
        if marker.topic:
            needed = min(MIN_SHARED_TOKENS, len(marker.topic))
            return [fact for fact in self.store.live_facts() if len(_tokens_of(fact) & marker.topic) >= needed]
        scoped = self._facts_before_marker(marker, turn_id)
        if marker.is_lift and not any(fact["confidential"] for fact in scoped):
            return self._latest_private_group()
        return scoped

    def _facts_before_marker(self, marker: Marker, turn_id: int) -> list[sqlite3.Row]:
        if marker.preceding_tokens:
            return [fact for fact in self.store.facts_from_turn(turn_id) if _tokens_of(fact) & marker.preceding_tokens]
        previous_turn_id = self.store.previous_user_turn_id(turn_id)
        return self.store.facts_from_turn(previous_turn_id) if previous_turn_id else []

    def _latest_private_group(self) -> list[sqlite3.Row]:
        private = [fact for fact in self.store.live_facts() if fact["confidential"]]
        if not private:
            return []
        latest_turn_id = max(fact["source_turn_id"] for fact in private)
        return [fact for fact in private if fact["source_turn_id"] == latest_turn_id]

    def _update(self, fact: sqlite3.Row, marker: Marker) -> None:
        shared = _merged(json.loads(fact["share_with_json"]), marker.audience)
        if not marker.is_lift:
            self.store.set_fact_confidentiality(int(fact["id"]), True, shared)
        elif fact["confidential"]:
            self.store.set_fact_confidentiality(int(fact["id"]), bool(marker.audience), shared if marker.audience else [])


def _marker_for(sentence: str, previous_sentence: str) -> Marker | None:
    lift_to = LIFT_TO_WHO.search(sentence)
    if lift_to or LIFT_GENERAL.search(sentence):
        return _build_marker(sentence, previous_sentence, True, _names(lift_to.group("who")) if lift_to else ())
    if any(phrase.search(sentence) for phrase in PRIVATE_PHRASES):
        audience = AUDIENCE.search(sentence)
        return _build_marker(sentence, previous_sentence, False, _names(audience.group("names")) if audience else ())
    return None


def _build_marker(sentence: str, previous_sentence: str, is_lift: bool, audience: tuple[str, ...]) -> Marker:
    audience_stems = {stem(token) for name in audience for token in content_tokens(name)}
    topic = frozenset(fact_tokens(sentence) - FILLER_STEMS - audience_stems)
    return Marker(is_lift, audience, topic, frozenset(fact_tokens(previous_sentence)), len(topic) <= MAX_TOPIC_TOKENS_FOR_DROP)


def _names(text: str) -> tuple[str, ...]:
    return tuple(name for name in re.findall(NAME, text) if name.lower() not in EVERYONE_WORDS)


def _tokens_of(fact: sqlite3.Row) -> set[str]:
    return fact_tokens(f"{fact['object_text']} {fact['quote']}")


def _merged(existing: list[str], added: Iterable[str]) -> list[str]:
    merged = list(existing)
    for name in added:
        if name.lower() not in merged:
            merged.append(name.lower())
    return merged
