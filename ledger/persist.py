from __future__ import annotations

import re
import sqlite3

from .constants import (
    MIN_SUPERSEDE_TOKEN_OVERLAP,
    SINGLE_VALUED_PREDICATES,
    USER_ENTITY_ID,
    AttrKind,
    EntityType,
    Predicate,
)
from .extractor import CandidateFact
from .store import LedgerStore
from .text_utils import content_tokens, day_words, stem

ATTR_KEY_SEPARATOR = ":"
DEFAULT_ATTR_KIND = "attr"
TOPIC_SUPERSEDED_KINDS = frozenset({AttrKind.APPOINTMENT, AttrKind.DEADLINE, AttrKind.ROUTINE})
CLOSABLE_BY_CANCELLATION = frozenset({AttrKind.APPOINTMENT, AttrKind.DEADLINE})
CANCELLATION_MIN_OVERLAP = 2
GENERIC_TOPIC_WORDS = frozenset(
    "calendar starts ends called moved booked cancelled canceled rescheduled scheduled shifted appointment fyi team ticket reminder".split()
)
HAS_DIGIT = re.compile(r"\d")
INCREMENT = re.compile(
    r"(?i)\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:more|extra|additional)\b|\b(?:another|one\s+more|an\s+additional|also\s+had)\b"
)
CAPITALISED_WORD_AFTER_SPACE =re.compile(r"(?<=\s)[A-Z][A-Za-z'’]+")


def encode_attr_key(kind: AttrKind | None, key: str | None) -> str | None:
    if kind is None and not key:
        return None
    return f"{kind.value if kind else DEFAULT_ATTR_KIND}{ATTR_KEY_SEPARATOR}{key or ''}"


def decode_attr_key(attr_key: str | None) -> tuple[str, str]:
    if not attr_key:
        return "", ""
    kind, _, key = attr_key.partition(ATTR_KEY_SEPARATOR)
    return kind, key


def _without_proper_nouns(text: str) -> str:
    return CAPITALISED_WORD_AFTER_SPACE.sub(" ", text)


def cancellation_matches(cancellation_text: str, plan_text: str) -> bool:
    """A cancellation names a plan when they share a topic word and, together with shared days, two clues."""
    overlap = len(topic_tokens(cancellation_text) & topic_tokens(plan_text))
    shared_days = day_words(cancellation_text) & day_words(plan_text)
    return overlap >= 1 and overlap + len(shared_days) >= CANCELLATION_MIN_OVERLAP


def topic_tokens(text: str) -> set[str]:
    return {stem(token) for token in content_tokens(text) if not HAS_DIGIT.search(token) and token not in GENERIC_TOPIC_WORDS}


class FactWriter:
    def __init__(self, store: LedgerStore) -> None:
        self.store = store

    def write(self, candidates: list[CandidateFact], turn_id: int, session_id: int) -> list[int]:
        written_ids: list[int] = []
        for candidate in candidates:
            fact_id = self._write_one(candidate, turn_id, session_id)
            if fact_id is not None:
                written_ids.append(fact_id)
        return written_ids

    def _write_one(self, candidate: CandidateFact, turn_id: int, session_id: int) -> int | None:
        subject_id = self._subject_id(candidate)
        object_entity_id = self._object_entity_id(candidate)
        if candidate.closes_attr_key:
            self._close_by_attr_key(candidate.closes_attr_key, session_id)
        if candidate.ends_fact:
            self._close_ended_relationship(subject_id, candidate, object_entity_id, session_id)
            return None
        attr_key = encode_attr_key(candidate.attr_kind, candidate.attr_key)
        if self._is_duplicate(subject_id, candidate, object_entity_id, attr_key):
            return None
        self._supersede(subject_id, candidate, attr_key, session_id)
        return self.store.insert_fact(
            subject_entity_id=subject_id,
            predicate=candidate.predicate.value,
            attr_key=attr_key,
            object_text=candidate.object_text,
            object_entity_id=object_entity_id,
            quote=candidate.quote,
            source_turn_id=turn_id,
            session_id=session_id,
            domains=[domain.value for domain in candidate.domains],
            tier=candidate.tier,
        )

    def _subject_id(self, candidate: CandidateFact) -> int:
        if not candidate.subject_name:
            return USER_ENTITY_ID
        return self.store.upsert_entity(candidate.subject_name, EntityType.PERSON, alias=candidate.subject_alias)

    def _object_entity_id(self, candidate: CandidateFact) -> int | None:
        if not candidate.object_entity_name:
            return None
        return self.store.upsert_entity(candidate.object_entity_name, EntityType.PERSON, role=candidate.role)

    def _is_duplicate(self, subject_id: int, candidate: CandidateFact, object_entity_id: int | None, attr_key: str | None) -> bool:
        for fact in self.store.live_facts_for_subject(subject_id, candidate.predicate.value):
            same_object = fact["object_text"].strip().lower() == candidate.object_text.strip().lower()
            if same_object and (fact["attr_key"] or None) == attr_key and fact["object_entity_id"] == object_entity_id:
                return True
        return False

    def _supersede(self, subject_id: int, candidate: CandidateFact, attr_key: str | None, session_id: int) -> None:
        if candidate.predicate is Predicate.ATTRIBUTE and INCREMENT.search(candidate.quote):
            return
        if candidate.predicate in SINGLE_VALUED_PREDICATES:
            for fact in self.store.live_facts_for_subject(subject_id, candidate.predicate.value):
                self.store.close_fact(int(fact["id"]), session_id)
            return
        if candidate.predicate is not Predicate.ATTRIBUTE:
            return
        is_subject_scoped = candidate.attr_kind is AttrKind.ROUTINE
        existing_facts = self.store.live_facts_for_subject(subject_id, Predicate.ATTRIBUTE.value) if is_subject_scoped else self._live_attribute_facts()
        for fact in existing_facts:
            if self._should_supersede(fact, candidate, attr_key, subject_id):
                self.store.close_fact(int(fact["id"]), session_id)

    def _live_attribute_facts(self) -> list[sqlite3.Row]:
        return [fact for fact in self.store.live_facts() if fact["predicate"] == Predicate.ATTRIBUTE.value]

    def _should_supersede(self, old_fact: sqlite3.Row, candidate: CandidateFact, new_attr_key: str | None, subject_id: int) -> bool:
        old_kind_name, old_key = decode_attr_key(old_fact["attr_key"])
        old_kind = AttrKind(old_kind_name) if old_kind_name in AttrKind._value2member_map_ else None
        if new_attr_key and old_fact["attr_key"] == new_attr_key and old_fact["subject_entity_id"] == subject_id and old_key:
            return True
        overlap = len(topic_tokens(candidate.object_text) & topic_tokens(old_fact["object_text"] + " " + old_key))
        if candidate.attr_kind is AttrKind.CANCELLATION:
            return old_kind in CLOSABLE_BY_CANCELLATION and cancellation_matches(
                f"{candidate.object_text} {candidate.quote}", f"{old_fact['object_text']} {old_fact['quote']} {old_key}"
            )
        if candidate.attr_kind in TOPIC_SUPERSEDED_KINDS and old_kind is candidate.attr_kind:
            shared_common_words = topic_tokens(_without_proper_nouns(candidate.object_text)) & topic_tokens(
                f"{_without_proper_nouns(old_fact['object_text'])} {old_key}"
            )
            return len(shared_common_words) >= MIN_SUPERSEDE_TOKEN_OVERLAP
        return False

    def _close_by_attr_key(self, attr_key_suffix: str, session_id: int) -> None:
        for fact in self.store.live_facts():
            _, key = decode_attr_key(fact["attr_key"])
            if key == attr_key_suffix:
                self.store.close_fact(int(fact["id"]), session_id)

    def _close_ended_relationship(
        self, subject_id: int, candidate: CandidateFact, object_entity_id: int | None, session_id: int
    ) -> None:
        for fact in self.store.live_facts_for_subject(subject_id):
            is_same_relationship = fact["predicate"] == candidate.predicate.value and fact["object_entity_id"] == object_entity_id
            if is_same_relationship:
                self.store.close_fact(int(fact["id"]), session_id)
